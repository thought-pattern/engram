"""Idempotent mutation receipt contracts and bounded process-memory ledger."""

from copy import deepcopy
from heapq import heapify as heapq_heapify, heappop as heapq_heappop, heappush as heapq_heappush
from math import isfinite as math_isfinite
from threading import RLock as threading_RLock

from engram.constants_mutations import (
    ARTIFACT_GENERATION_CHANGE_FIELDS,
    DEFAULT_RECEIPT_RETENTION,
    DEFAULT_TOMBSTONE_RETENTION,
    MAX_AFFECTED_GENERATIONS,
    MAX_RECEIPT_STATEMENT_ID_BYTES,
    MAX_RECEIPTS,
    MAX_REQUEST_ID_BYTES,
    MAX_RESULT_BYTES,
    MAX_RESULT_DEPTH,
    MAX_RESULT_ITEMS,
    MAX_RESULT_KEY_BYTES,
    MAX_RESULT_STRING_BYTES,
    MAX_TOMBSTONES,
    MUTATION_PAYLOAD_SIGNATURE_DOMAIN,
    MUTATION_RECEIPT_FIELDS,
    RECEIPT_LOOKUP_FIELDS,
    RECEIPT_TOMBSTONE_FIELDS,
    MutationOperation,
    MutationResultCode,
    ReceiptCompletionState,
    ReceiptLookupOutcome,
)
from engram.constants_resolution import MAX_RESOURCE_COUNTER
from engram.errors import ConflictError, InvalidRequestError, ResourceExhaustedError, ResourceNotFoundError
from engram.feedback_values import canonical_signature
from engram.resolution_sizing import encoded_size
from engram.validation import Characters, require_text, require_utc_timestamp


def positive_int(value: object, name: str, maximum: int = MAX_RESOURCE_COUNTER) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > maximum:
        raise InvalidRequestError(f"{name} must be a positive bounded integer")
    return value


def nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidRequestError(f"{name} must be a nonnegative integer")
    return value


def exact_mapping(value: object, name: str, keys: set[str]) -> dict:
    if not isinstance(value, dict):
        raise InvalidRequestError(f"{name} must be an object")
    actual = set(value)
    if actual != keys:
        raise InvalidRequestError(f"{name} has invalid fields: missing={sorted(keys - actual)}, extra={sorted(actual - keys)}")
    return value


def freeze_json(
    value: object,
    name: str,
    depth: int,
    count: list[int],
    *,
    characters: Characters = Characters.TEXT,
) -> object:
    if depth > MAX_RESULT_DEPTH:
        raise InvalidRequestError(f"{name} exceeds the depth limit of {MAX_RESULT_DEPTH}")
    count[0] += 1
    if count[0] > MAX_RESULT_ITEMS:
        raise InvalidRequestError(f"{name} exceeds the item limit of {MAX_RESULT_ITEMS}")
    if isinstance(value, (bool, int, str)):
        if isinstance(value, str):
            text = require_text(
                value,
                name,
                MAX_RESULT_STRING_BYTES,
                allow_empty=True,
                characters=characters,
            )
            return text
        return value
    if isinstance(value, float):
        if not math_isfinite(value):
            raise InvalidRequestError(f"{name} contains a non-finite number")
        return value
    if isinstance(value, dict):
        pairs = []
        for key, item in value.items():
            normalized_key = require_text(key, f"{name} key", MAX_RESULT_KEY_BYTES, allow_empty=False)
            pairs.append((normalized_key, item))
        result = {
            key: freeze_json(
                item,
                f"{name}.{key}",
                depth + 1,
                count,
                characters=characters,
            )
            for key, item in sorted(pairs, key=lambda pair: pair[0])
        }
        return result
    if isinstance(value, (list, tuple)):
        result = tuple(
            freeze_json(
                item,
                f"{name}[{position}]",
                depth + 1,
                count,
                characters=characters,
            )
            for position, item in enumerate(value)
        )
        return result
    raise InvalidRequestError(f"{name} contains an unsupported JSON value")


def thaw_json(value: object) -> object:
    if isinstance(value, dict):
        result = {key: thaw_json(item) for key, item in value.items()}
        return result
    if isinstance(value, tuple):
        result = [thaw_json(item) for item in value]
        return result
    return value


def strict_json_equal(left: object, right: object) -> bool:
    """Compare validated receipt structures without equating booleans and numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        equal = isinstance(left, bool) and isinstance(right, bool) and left is right
        return equal
    if isinstance(left, int) and isinstance(right, float) or isinstance(left, float) and isinstance(right, int):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        equal = set(left) == set(right) and all(strict_json_equal(left.get(key, ()), right.get(key, ())) for key in left)
        return equal
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        equal = len(left) == len(right) and all(
            strict_json_equal(left_item, right_item) for left_item, right_item in zip(left, right, strict=True)
        )
        return equal
    equal = type(left) is type(right) and left == right
    return equal


def freeze_result(value: object) -> dict:
    if not isinstance(value, dict):
        raise InvalidRequestError("mutation result must be an object")
    frozen = freeze_json(value, "mutation result", 0, [0])
    if not isinstance(frozen, dict):
        raise InvalidRequestError("mutation result must be an object")
    if encoded_size(frozen) > MAX_RESULT_BYTES:
        raise InvalidRequestError(f"mutation result exceeds the UTF-8 limit of {MAX_RESULT_BYTES} bytes")
    return frozen


def canonical_payload_signature(payload: object) -> str:
    """Return the stable signature for one concrete canonical mutation payload: the domain-separated SHA-256 of its
    canonical binary encoding, the same for any mapping order and for a tuple and its list."""

    if not isinstance(payload, dict):
        raise InvalidRequestError("mutation payload must be an object")
    signature = canonical_signature(MUTATION_PAYLOAD_SIGNATURE_DOMAIN, payload)
    return signature


def internal_signature(value: object) -> str:
    text = require_text(value, "mutation payload_signature", 71, allow_empty=False)
    if len(text) != 71 or not text.startswith("sha256:") or any(character not in "0123456789abcdef" for character in text[7:]):
        raise InvalidRequestError("mutation payload_signature must be a lowercase SHA-256 signature")
    return text


def artifact_generation_change(
    statement_id: str,
    before_generation: int,
    after_generation: int,
) -> dict:
    """Build one validated artifact generation-change dictionary."""
    normalized_statement_id = require_text(
        statement_id,
        "affected statement_id",
        MAX_RECEIPT_STATEMENT_ID_BYTES,
        allow_empty=False,
    )
    before = nonnegative_int(before_generation, "affected before_generation")
    after = nonnegative_int(after_generation, "affected after_generation")
    if before == 0 and after == 0:
        raise InvalidRequestError("an affected generation must exist before or after")
    result: dict = {
        "statement_id": normalized_statement_id,
        "before_generation": before,
        "after_generation": after,
    }
    return result


def validate_artifact_generation_change(value: object) -> dict:
    """Validate and copy one artifact generation-change dictionary."""
    data = exact_mapping(value, "ArtifactGenerationChange", ARTIFACT_GENERATION_CHANGE_FIELDS)
    statement_id = data.get("statement_id", "")
    before_generation = data.get("before_generation", 0)
    after_generation = data.get("after_generation", 0)
    if not isinstance(statement_id, str):
        raise InvalidRequestError("affected statement_id must be a string")
    if not isinstance(before_generation, int) or not isinstance(after_generation, int):
        raise InvalidRequestError("affected generations must be integers")
    result = artifact_generation_change(statement_id, before_generation, after_generation)
    return result


def artifact_generation_change_to_dict(value: object) -> dict:
    """Return one validated serializable generation-change dictionary."""
    validated = validate_artifact_generation_change(value)
    result = dict(validated)
    return result


def artifact_generation_change_from_dict(value: object) -> dict:
    """Decode one generation change from its exact dictionary form."""
    result = validate_artifact_generation_change(value)
    return result


def artifact_generation_change_key(value: dict) -> tuple[str, int, int]:
    key = (value.get("statement_id", ""), value.get("before_generation", 0), value.get("after_generation", 0))
    return key


def normalize_artifact_generation_changes(value: object) -> tuple[dict, ...]:
    """Validate, deduplicate-check, and deterministically order generation changes."""
    if not isinstance(value, tuple):
        raise InvalidRequestError("affected_generations must be a tuple of ArtifactGenerationChange values")
    if len(value) > MAX_AFFECTED_GENERATIONS:
        raise InvalidRequestError(f"affected_generations exceed the limit of {MAX_AFFECTED_GENERATIONS}")
    validated = tuple(validate_artifact_generation_change(change) for change in value)
    keys = tuple(artifact_generation_change_key(change) for change in validated)
    if len(set(keys)) != len(keys):
        raise InvalidRequestError("affected_generations must be unique")
    ordered = tuple(sorted(validated, key=artifact_generation_change_key))
    return ordered


def mutation_receipt(
    sequence: int,
    request_id: str,
    operation: MutationOperation,
    payload_signature: str,
    result_code: MutationResultCode,
    affected_generations: tuple[dict, ...],
    result: dict,
    completion_state: ReceiptCompletionState,
    created_at: str,
) -> dict:
    """Build one validated mutation-receipt dictionary."""
    normalized_sequence = positive_int(sequence, "mutation receipt sequence")
    normalized_request_id = require_text(request_id, "mutation request_id", MAX_REQUEST_ID_BYTES, allow_empty=False)
    if not isinstance(operation, MutationOperation):
        raise InvalidRequestError("mutation operation must be a MutationOperation")
    normalized_signature = internal_signature(payload_signature)
    if not isinstance(result_code, MutationResultCode):
        raise InvalidRequestError("mutation result_code must be a MutationResultCode")
    ordered_generations = normalize_artifact_generation_changes(affected_generations)
    frozen_result = freeze_result(result)
    if not isinstance(completion_state, ReceiptCompletionState):
        raise InvalidRequestError("receipt completion_state must be a ReceiptCompletionState")
    normalized_created_at = require_utc_timestamp(created_at, "mutation receipt created_at")
    if completion_state == ReceiptCompletionState.PREPARED and (
        ordered_generations or frozen_result or result_code != MutationResultCode.REJECTED_CAPACITY
    ):
        raise InvalidRequestError("a PREPARED receipt must carry empty effects and the concrete placeholder result code")
    receipt: dict = {
        "sequence": normalized_sequence,
        "request_id": normalized_request_id,
        "operation": operation,
        "payload_signature": normalized_signature,
        "result_code": result_code,
        "affected_generations": ordered_generations,
        "result": frozen_result,
        "completion_state": completion_state,
        "created_at": normalized_created_at,
    }
    return receipt


def validate_mutation_receipt(value: object) -> dict:
    """Validate and copy one internal mutation-receipt dictionary."""
    data = exact_mapping(value, "MutationReceipt", MUTATION_RECEIPT_FIELDS)
    sequence = data.get("sequence", 0)
    request_id = data.get("request_id", "")
    operation = data.get("operation", MutationOperation.COMMIT_RESPONSE)
    payload_signature = data.get("payload_signature", "")
    result_code = data.get("result_code", MutationResultCode.REJECTED_CAPACITY)
    affected_generations = data.get("affected_generations", ())
    result = data.get("result", {})
    completion_state = data.get("completion_state", ReceiptCompletionState.PREPARED)
    created_at = data.get("created_at", "")
    if not isinstance(sequence, int) or not isinstance(request_id, str):
        raise InvalidRequestError("mutation receipt fields are malformed")
    if not isinstance(operation, MutationOperation) or not isinstance(payload_signature, str):
        raise InvalidRequestError("mutation receipt fields are malformed")
    if not isinstance(result_code, MutationResultCode) or not isinstance(affected_generations, tuple):
        raise InvalidRequestError("mutation receipt fields are malformed")
    if not isinstance(result, dict) or not isinstance(completion_state, ReceiptCompletionState):
        raise InvalidRequestError("mutation receipt fields are malformed")
    if not isinstance(created_at, str):
        raise InvalidRequestError("mutation receipt fields are malformed")
    receipt = mutation_receipt(
        sequence=sequence,
        request_id=request_id,
        operation=operation,
        payload_signature=payload_signature,
        result_code=result_code,
        affected_generations=affected_generations,
        result=result,
        completion_state=completion_state,
        created_at=created_at,
    )
    return receipt


def mutation_receipt_to_dict(value: object) -> dict:
    """Return the exact external dictionary for one mutation receipt."""
    receipt = validate_mutation_receipt(value)
    result = trusted_mutation_receipt_to_dict(receipt)
    return result


def trusted_mutation_receipt_to_dict(receipt: dict) -> dict:
    """Serialize a ledger-owned receipt without redundant semantic validation."""
    affected = [artifact_generation_change_to_dict(change) for change in receipt.get("affected_generations", ())]
    result_value = thaw_json(receipt.get("result", {}))
    result = {
        "sequence": receipt.get("sequence", 0),
        "request_id": receipt.get("request_id", ""),
        "operation": receipt.get("operation", MutationOperation.COMMIT_RESPONSE).value,
        "payload_signature": receipt.get("payload_signature", ""),
        "result_code": receipt.get("result_code", MutationResultCode.REJECTED_CAPACITY).value,
        "affected_generations": affected,
        "result": result_value,
        "completion_state": receipt.get("completion_state", ReceiptCompletionState.PREPARED).value,
        "created_at": receipt.get("created_at", ""),
    }
    return result


def mutation_receipt_from_dict(value: object) -> dict:
    """Decode one mutation receipt from its exact persistent dictionary."""
    data = exact_mapping(value, "MutationReceipt", MUTATION_RECEIPT_FIELDS)
    # exact_mapping has refused any missing field, so every default below is unreachable.
    try:
        operation = MutationOperation(data.get("operation", ""))
        result_code = MutationResultCode(data.get("result_code", ""))
        completion_state = ReceiptCompletionState(data.get("completion_state", ""))
    except (TypeError, ValueError) as err:
        raise InvalidRequestError("mutation receipt contains an unsupported enum value") from err
    affected = data.get("affected_generations", [])
    if not isinstance(affected, list):
        raise InvalidRequestError("mutation receipt affected_generations must be an array")
    result = data.get("result", {})
    if not isinstance(result, dict):
        raise InvalidRequestError("mutation receipt result must be an object")
    receipt = mutation_receipt(
        sequence=positive_int(data.get("sequence", 0), "mutation receipt sequence"),
        request_id=require_text(data.get("request_id", ""), "mutation request_id", MAX_REQUEST_ID_BYTES, allow_empty=False),
        operation=operation,
        payload_signature=internal_signature(data.get("payload_signature", "")),
        result_code=result_code,
        affected_generations=tuple(artifact_generation_change_from_dict(change) for change in affected),
        result=result,
        completion_state=completion_state,
        created_at=require_utc_timestamp(data.get("created_at", ""), "mutation receipt created_at"),
    )
    return receipt


def receipt_tombstone(
    sequence: int,
    request_id: str,
    operation: MutationOperation,
    payload_signature: str,
) -> dict:
    """Build one validated receipt-tombstone dictionary."""
    normalized_sequence = positive_int(sequence, "receipt tombstone sequence")
    normalized_request_id = require_text(request_id, "mutation request_id", MAX_REQUEST_ID_BYTES, allow_empty=False)
    if not isinstance(operation, MutationOperation):
        raise InvalidRequestError("mutation operation must be a MutationOperation")
    normalized_signature = internal_signature(payload_signature)
    result: dict = {
        "sequence": normalized_sequence,
        "request_id": normalized_request_id,
        "operation": operation,
        "payload_signature": normalized_signature,
    }
    return result


def validate_receipt_tombstone(value: object) -> dict:
    """Validate and copy one receipt-tombstone dictionary."""
    data = exact_mapping(value, "ReceiptTombstone", RECEIPT_TOMBSTONE_FIELDS)
    sequence = data.get("sequence", 0)
    request_id = data.get("request_id", "")
    operation = data.get("operation", MutationOperation.COMMIT_RESPONSE)
    payload_signature = data.get("payload_signature", "")
    if not isinstance(sequence, int) or not isinstance(request_id, str):
        raise InvalidRequestError("receipt tombstone fields are malformed")
    if not isinstance(operation, MutationOperation) or not isinstance(payload_signature, str):
        raise InvalidRequestError("receipt tombstone fields are malformed")
    result = receipt_tombstone(sequence, request_id, operation, payload_signature)
    return result


def receipt_tombstone_to_dict(value: object) -> dict:
    """Return the exact serializable form of one receipt tombstone."""
    validated = validate_receipt_tombstone(value)
    result = {
        "sequence": validated.get("sequence", 0),
        "request_id": validated.get("request_id", ""),
        "operation": validated.get("operation", MutationOperation.COMMIT_RESPONSE).value,
        "payload_signature": validated.get("payload_signature", ""),
    }
    return result


def receipt_tombstone_from_dict(value: object) -> dict:
    """Decode one receipt tombstone from its exact wire dictionary."""
    data = exact_mapping(value, "ReceiptTombstone", RECEIPT_TOMBSTONE_FIELDS)
    try:
        operation = MutationOperation(data.get("operation", ""))
    except (TypeError, ValueError) as err:
        raise InvalidRequestError("receipt tombstone contains an unsupported operation") from err
    result = receipt_tombstone(
        sequence=positive_int(data.get("sequence", 0), "receipt tombstone sequence"),
        request_id=require_text(data.get("request_id", ""), "mutation request_id", MAX_REQUEST_ID_BYTES, allow_empty=False),
        operation=operation,
        payload_signature=internal_signature(data.get("payload_signature", "")),
    )
    return result


def receipt_lookup(
    outcome: ReceiptLookupOutcome,
    request_id: str,
    receipt: dict,
    receipt_available: bool,
) -> dict:
    """Validate one concrete receipt-lookup dictionary.

    A replay or in-progress lookup carries an isolated validated copy of the
    native receipt; every other outcome carries {}.
    """
    if not isinstance(outcome, ReceiptLookupOutcome):
        raise InvalidRequestError("receipt lookup outcome must be a ReceiptLookupOutcome")
    normalized_request_id = require_text(request_id, "mutation request_id", MAX_REQUEST_ID_BYTES, allow_empty=False)
    if not isinstance(receipt, dict):
        raise InvalidRequestError("receipt lookup receipt must be an object")
    if not isinstance(receipt_available, bool):
        raise InvalidRequestError("receipt_available must be a boolean")
    if receipt_available != bool(receipt):
        raise InvalidRequestError("receipt availability must agree with the carried receipt")
    carries_receipt = outcome in {ReceiptLookupOutcome.REPLAY, ReceiptLookupOutcome.IN_PROGRESS}
    if carries_receipt and not receipt_available:
        raise InvalidRequestError("replay or in-progress lookup must carry a receipt")
    if not carries_receipt and receipt_available:
        raise InvalidRequestError("new, expired, or conflict lookup must not carry a receipt")
    carried_receipt = validate_mutation_receipt(receipt) if receipt_available else {}
    result: dict = {
        "outcome": outcome,
        "request_id": normalized_request_id,
        "receipt": carried_receipt,
        "receipt_available": receipt_available,
    }
    return result


def validate_receipt_lookup(value: object) -> dict:
    """Validate and copy one receipt-lookup dictionary."""
    data = exact_mapping(value, "ReceiptLookup", RECEIPT_LOOKUP_FIELDS)
    outcome = data.get("outcome", ReceiptLookupOutcome.NEW)
    request_id = data.get("request_id", "")
    receipt = data.get("receipt", {})
    receipt_available = data.get("receipt_available", False)
    if not isinstance(outcome, ReceiptLookupOutcome):
        raise InvalidRequestError("receipt lookup outcome must be a ReceiptLookupOutcome")
    if not isinstance(request_id, str) or not isinstance(receipt, dict) or not isinstance(receipt_available, bool):
        raise InvalidRequestError("receipt lookup fields are malformed")
    result = receipt_lookup(outcome, request_id, receipt, receipt_available)
    return result


def receipt_lookup_receipt(value: object) -> dict:
    """Return the available receipt carried by one validated lookup as an isolated copy."""
    lookup = validate_receipt_lookup(value)
    if not lookup.get("receipt_available", False):
        outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
        raise ResourceNotFoundError(f"mutation receipt is not available for lookup outcome: {outcome.value}")
    receipt = lookup.get("receipt", {})
    return receipt


class MutationReceiptLedger:
    """Thread-safe bounded live receipt and tombstone owner."""

    def __init__(
        self,
        max_receipts: int = DEFAULT_RECEIPT_RETENTION,
        max_tombstones: int = DEFAULT_TOMBSTONE_RETENTION,
        receipts: object = (),
        tombstones: object = (),
        next_sequence: int = 1,
        state: object = (),
    ) -> None:
        if state != ():
            individual_fields = (
                max_receipts != DEFAULT_RECEIPT_RETENTION
                or max_tombstones != DEFAULT_TOMBSTONE_RETENTION
                or receipts
                or tombstones
                or next_sequence != 1
            )
            if individual_fields:
                raise InvalidRequestError("ledger state cannot be combined with individual ledger fields")
            validated_state = validate_mutation_receipt_ledger_state(state)
            max_receipts = validated_state.get("max_receipts", 0)
            max_tombstones = validated_state.get("max_tombstones", 0)
            receipts = validated_state.get("receipts", ())
            tombstones = validated_state.get("tombstones", ())
            next_sequence = validated_state.get("next_sequence", 0)
        self.max_receipts = positive_int(max_receipts, "max_receipts", MAX_RECEIPTS)
        self.max_tombstones = positive_int(max_tombstones, "max_tombstones", MAX_TOMBSTONES)
        self.internal_next_sequence = positive_int(next_sequence, "next receipt sequence", MAX_RESOURCE_COUNTER + 1)
        if not isinstance(receipts, tuple):
            raise InvalidRequestError("receipts must be a tuple of MutationReceipt values")
        if not isinstance(tombstones, tuple):
            raise InvalidRequestError("tombstones must be a tuple of ReceiptTombstone values")
        # Count before validating, so an oversized state is refused without decoding its entries.
        if len(receipts) > self.max_receipts or len(tombstones) > self.max_tombstones:
            raise InvalidRequestError("receipt ledger state exceeds its configured retention bounds")
        validated_receipts = tuple(validate_mutation_receipt(receipt) for receipt in receipts)
        validated_tombstones = tuple(validate_receipt_tombstone(tombstone) for tombstone in tombstones)
        all_sequences = [receipt.get("sequence", 0) for receipt in validated_receipts] + [
            tombstone.get("sequence", 0) for tombstone in validated_tombstones
        ]
        if len(set(all_sequences)) != len(all_sequences):
            raise InvalidRequestError("receipt ledger sequences must be unique")
        request_ids = [receipt.get("request_id", "") for receipt in validated_receipts] + [
            tombstone.get("request_id", "") for tombstone in validated_tombstones
        ]
        if len(set(request_ids)) != len(request_ids):
            raise InvalidRequestError("receipt ledger request IDs must be unique")
        if all_sequences and self.internal_next_sequence <= max(all_sequences):
            raise InvalidRequestError("next receipt sequence must exceed every retained sequence")
        self.internal_lock = threading_RLock()
        # Dict order is sequence order, so the oldest entry is always first.
        self.internal_receipts = {
            receipt.get("request_id", ""): receipt
            for receipt in sorted(validated_receipts, key=lambda item: item.get("sequence", 0))
        }
        self.internal_tombstones = {
            tombstone.get("request_id", ""): tombstone
            for tombstone in sorted(validated_tombstones, key=lambda item: item.get("sequence", 0))
        }
        self.internal_tombstone_heap = [
            (tombstone.get("sequence", 0), request_id) for request_id, tombstone in self.internal_tombstones.items()
        ]
        heapq_heapify(self.internal_tombstone_heap)
        self.internal_prepared_count = sum(
            1
            for item in self.internal_receipts.values()
            if item.get("completion_state", ReceiptCompletionState.PREPARED) == ReceiptCompletionState.PREPARED
        )
        # Advances on every change, so a clone taken earlier can tell it is stale.
        self.internal_revision = 0

    @property
    def next_sequence(self) -> int:
        with self.internal_lock:
            sequence = self.internal_next_sequence
            return sequence

    @property
    def revision(self) -> int:
        with self.internal_lock:
            result = self.internal_revision
            return result

    def clone(self) -> "MutationReceiptLedger":
        """Return an independent copy without revalidating its already validated entries."""
        with self.internal_lock:
            result = MutationReceiptLedger.__new__(MutationReceiptLedger)
            result.max_receipts = self.max_receipts
            result.max_tombstones = self.max_tombstones
            result.internal_next_sequence = self.internal_next_sequence
            result.internal_lock = threading_RLock()
            result.internal_receipts = dict(self.internal_receipts)
            result.internal_tombstones = dict(self.internal_tombstones)
            result.internal_tombstone_heap = list(self.internal_tombstone_heap)
            result.internal_prepared_count = self.internal_prepared_count
            result.internal_revision = self.internal_revision
            return result

    def adopt(self, other: "MutationReceiptLedger") -> None:
        """Publish another in-process ledger's state without changing owner identity."""
        if not isinstance(other, MutationReceiptLedger):
            raise InvalidRequestError("adopted ledger must be a MutationReceiptLedger")
        replacement = other.clone()
        with self.internal_lock:
            self.max_receipts = replacement.max_receipts
            self.max_tombstones = replacement.max_tombstones
            self.internal_next_sequence = replacement.internal_next_sequence
            self.internal_receipts = replacement.internal_receipts
            self.internal_tombstones = replacement.internal_tombstones
            self.internal_tombstone_heap = replacement.internal_tombstone_heap
            self.internal_prepared_count = replacement.internal_prepared_count
            self.internal_revision = replacement.internal_revision

    def get_receipt(self, request_id: str) -> dict:
        """Return an isolated copy of a retained receipt by request_id, or {} when not retained."""
        normalized_id = require_text(request_id, "mutation request_id", MAX_REQUEST_ID_BYTES, allow_empty=False)
        with self.internal_lock:
            receipt = self.internal_receipts.get(normalized_id, {})
            result = deepcopy(receipt) if receipt else {}
            return result

    def lookup(self, request_id: str, operation: MutationOperation, payload_signature: str) -> dict:
        """Classify a request against the retained receipts and tombstones.

        Returns a ReceiptLookup: REPLAY or IN_PROGRESS carries an isolated copy
        of the retained receipt; CONFLICT means the request ID is bound to a
        different operation or payload; EXPIRED means its receipt was pruned;
        NEW means the ID is unknown. The ledger does not change.
        """
        normalized_id = require_text(request_id, "mutation request_id", MAX_REQUEST_ID_BYTES, allow_empty=False)
        if not isinstance(operation, MutationOperation):
            raise InvalidRequestError("mutation operation must be a MutationOperation")
        normalized_signature = internal_signature(payload_signature)
        with self.internal_lock:
            if normalized_id in self.internal_receipts:
                # Retained receipts and tombstones are validated with every field present.
                receipt = self.internal_receipts.get(normalized_id, {})
                same_operation = receipt.get("operation", MutationOperation.COMMIT_RESPONSE) == operation
                if not same_operation or receipt.get("payload_signature", "") != normalized_signature:
                    result = receipt_lookup(ReceiptLookupOutcome.CONFLICT, normalized_id, {}, False)
                    return result
                outcome = (
                    ReceiptLookupOutcome.REPLAY
                    if receipt.get("completion_state", ReceiptCompletionState.PREPARED) == ReceiptCompletionState.COMPLETED
                    else ReceiptLookupOutcome.IN_PROGRESS
                )
                # The lookup validates and carries an isolated native copy of the retained receipt.
                result = receipt_lookup(outcome, normalized_id, receipt, True)
                return result
            if normalized_id in self.internal_tombstones:
                tombstone = self.internal_tombstones.get(normalized_id, {})
                same_operation = tombstone.get("operation", MutationOperation.COMMIT_RESPONSE) == operation
                outcome = (
                    ReceiptLookupOutcome.EXPIRED
                    if same_operation and tombstone.get("payload_signature", "") == normalized_signature
                    else ReceiptLookupOutcome.CONFLICT
                )
                result = receipt_lookup(outcome, normalized_id, {}, False)
                return result
            result = receipt_lookup(ReceiptLookupOutcome.NEW, normalized_id, {}, False)
            return result

    def record(self, receipt: dict) -> dict:
        """Retain a validated receipt and return an isolated copy of the retained one.

        A replay of an identical completed receipt returns the retained copy
        unchanged, and a prepared receipt may advance to COMPLETED at the same
        sequence. A new receipt must carry the next sequence; storing it prunes
        the oldest receipts into tombstones past ``max_receipts`` and the oldest
        tombstones past ``max_tombstones``.

        Raises:
            ConflictError: The request ID is bound to a different mutation, its
                receipt was pruned, a completed receipt would change, a prepared
                receipt would not advance to COMPLETED at its sequence, or a new
                receipt is out of sequence.
        """
        validated_receipt = validate_mutation_receipt(receipt)
        request_id = validated_receipt.get("request_id", "")
        operation = validated_receipt.get("operation", MutationOperation.COMMIT_RESPONSE)
        payload_signature = validated_receipt.get("payload_signature", "")
        sequence = validated_receipt.get("sequence", 0)
        with self.internal_lock:
            lookup = self.lookup(request_id, operation, payload_signature)
            outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
            if outcome == ReceiptLookupOutcome.CONFLICT:
                raise ConflictError(f"request_id is already associated with a different mutation: {request_id}")
            if outcome == ReceiptLookupOutcome.EXPIRED:
                raise ConflictError(f"request_id result was pruned and cannot be replayed safely: {request_id}")
            if outcome == ReceiptLookupOutcome.REPLAY:
                existing = receipt_lookup_receipt(lookup)
                if not strict_json_equal(existing, validated_receipt):
                    raise ConflictError(f"completed mutation receipt cannot be changed: {request_id}")
                return existing
            if outcome == ReceiptLookupOutcome.IN_PROGRESS:
                existing = receipt_lookup_receipt(lookup)
                completion_state = validated_receipt.get("completion_state", ReceiptCompletionState.PREPARED)
                if completion_state != ReceiptCompletionState.COMPLETED or sequence != existing.get("sequence", 0):
                    raise ConflictError(f"prepared mutation receipt can only advance to COMPLETED: {request_id}")
                self.internal_receipts[request_id] = validated_receipt
                self.internal_prepared_count -= 1
                self.internal_revision += 1
                self.prune()
                # The retained receipt is completed replay authority; callers get an isolated copy.
                result = deepcopy(validated_receipt)
                return result
            if self.internal_next_sequence > MAX_RESOURCE_COUNTER:
                raise ResourceExhaustedError("receipt sequence space is exhausted")
            if sequence != self.internal_next_sequence:
                received_sequence = sequence
                raise ConflictError(
                    f"receipt sequence conflict: expected {self.internal_next_sequence}, received {received_sequence}"
                )
            has_prunable = len(self.internal_receipts) > self.internal_prepared_count
            if len(self.internal_receipts) >= self.max_receipts and not has_prunable:
                raise ResourceExhaustedError("receipt ledger retention is full of unfinished mutations")
            self.internal_receipts[request_id] = validated_receipt
            if validated_receipt.get("completion_state", ReceiptCompletionState.PREPARED) == ReceiptCompletionState.PREPARED:
                self.internal_prepared_count += 1
            self.internal_next_sequence += 1
            self.internal_revision += 1
            self.prune()
            result = deepcopy(validated_receipt)
            return result

    def prune(self) -> None:
        while len(self.internal_receipts) > self.max_receipts:
            if len(self.internal_receipts) <= self.internal_prepared_count:
                break
            oldest = next(
                (
                    item
                    for item in self.internal_receipts.values()
                    if item.get("completion_state", ReceiptCompletionState.PREPARED) == ReceiptCompletionState.COMPLETED
                ),
                {},
            )
            if not oldest:
                break
            oldest_request_id = oldest.get("request_id", "")
            oldest_sequence = oldest.get("sequence", 0)
            del self.internal_receipts[oldest_request_id]
            tombstone = receipt_tombstone(
                oldest_sequence,
                oldest_request_id,
                oldest.get("operation", MutationOperation.COMMIT_RESPONSE),
                oldest.get("payload_signature", ""),
            )
            self.internal_tombstones[oldest_request_id] = tombstone
            heapq_heappush(self.internal_tombstone_heap, (oldest_sequence, oldest_request_id))
        while len(self.internal_tombstones) > self.max_tombstones and self.internal_tombstone_heap:
            _, oldest_id = heapq_heappop(self.internal_tombstone_heap)
            self.internal_tombstones.pop(oldest_id, None)

    def snapshot(self) -> dict:
        with self.internal_lock:
            result = {
                "max_receipts": self.max_receipts,
                "max_tombstones": self.max_tombstones,
                "next_sequence": self.internal_next_sequence,
                "receipts": [
                    trusted_mutation_receipt_to_dict(receipt)
                    for receipt in sorted(self.internal_receipts.values(), key=lambda item: item.get("sequence", 0))
                ],
                "tombstones": [
                    receipt_tombstone_to_dict(tombstone)
                    for tombstone in sorted(self.internal_tombstones.values(), key=lambda item: item.get("sequence", 0))
                ],
            }
            return result

    def replace_from_snapshot(self, value: object) -> None:
        """Atomically publish validated in-process ledger state without changing owner identity.

        A ``MutationReceiptLedger`` is adopted as is; a snapshot dictionary is
        validated first.
        """

        if isinstance(value, MutationReceiptLedger):
            self.adopt(value)
        else:
            replacement = MutationReceiptLedger(state=value)
            with self.internal_lock:
                self.max_receipts = replacement.max_receipts
                self.max_tombstones = replacement.max_tombstones
                self.internal_next_sequence = replacement.internal_next_sequence
                self.internal_receipts = dict(replacement.internal_receipts)
                self.internal_tombstones = dict(replacement.internal_tombstones)
                self.internal_revision += 1


def mutation_receipt_ledger_state(
    max_receipts: int,
    max_tombstones: int,
    receipts: tuple[dict, ...],
    tombstones: tuple[dict, ...],
    next_sequence: int,
) -> dict:
    """Validate and assemble one concrete process-memory ledger state."""
    if len(receipts) > max_receipts or len(tombstones) > max_tombstones:
        raise InvalidRequestError("receipt ledger state exceeds its configured retention bounds")
    sequences = [receipt.get("sequence", 0) for receipt in receipts] + [value.get("sequence", 0) for value in tombstones]
    request_ids = [receipt.get("request_id", "") for receipt in receipts] + [value.get("request_id", "") for value in tombstones]
    if len(set(sequences)) != len(sequences):
        raise InvalidRequestError("receipt ledger sequences must be unique")
    if len(set(request_ids)) != len(request_ids):
        raise InvalidRequestError("receipt ledger request IDs must be unique")
    if sequences and next_sequence <= max(sequences):
        raise InvalidRequestError("next receipt sequence must exceed every retained sequence")
    result = {
        "max_receipts": max_receipts,
        "max_tombstones": max_tombstones,
        "receipts": receipts,
        "tombstones": tombstones,
        "next_sequence": next_sequence,
    }
    return result


def validate_mutation_receipt_ledger_state(value: object) -> dict:
    """Validate one exact in-process mutation receipt ledger state."""
    data = exact_mapping(
        value,
        "MutationReceiptLedger",
        set(
            {
                "max_receipts",
                "max_tombstones",
                "next_sequence",
                "receipts",
                "tombstones",
            }
        ),
    )
    receipts = data.get("receipts", [])
    tombstones = data.get("tombstones", [])
    if not isinstance(receipts, list) or not isinstance(tombstones, list):
        raise InvalidRequestError("mutation ledger receipts and tombstones must be arrays")
    max_receipts = positive_int(data.get("max_receipts", 0), "max_receipts", MAX_RECEIPTS)
    max_tombstones = positive_int(data.get("max_tombstones", 0), "max_tombstones", MAX_TOMBSTONES)
    # Count before decoding, so an oversized state is refused without decoding its entries.
    if len(receipts) > max_receipts or len(tombstones) > max_tombstones:
        raise InvalidRequestError("receipt ledger state exceeds its configured retention bounds")
    result = mutation_receipt_ledger_state(
        max_receipts,
        max_tombstones,
        tuple(mutation_receipt_from_dict(receipt) for receipt in receipts),
        tuple(receipt_tombstone_from_dict(tombstone) for tombstone in tombstones),
        positive_int(data.get("next_sequence", 0), "next receipt sequence", MAX_RESOURCE_COUNTER + 1),
    )
    return result
