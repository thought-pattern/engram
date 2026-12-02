"""Accepted-response maintenance for the Engram service.

Learning, superseding and retiring accepted responses, and finding the responses a set
of graph records supports. Each function that takes ``core`` is bound on
``engram.service.EngramCore`` as the method of the same name.
"""

from copy import deepcopy

from engram import sessions
from engram.constants import DEFAULT_HUMAN_ID, DEFAULT_LEARNED_SOURCE_LABEL, EMPTY_METADATA
from engram.constants_artifacts import (
    MAX_ARTIFACT_ID_BYTES,
    MAX_RESPONSE_BYTES,
    MAX_SOURCE_LABEL_BYTES,
    LifecycleMutationReason,
    LifecycleState,
)
from engram.constants_feedback import MAX_FEEDBACK_REASON_BYTES
from engram.constants_identity import MAX_CONTEXT_FINGERPRINT_BYTES, MAX_NAMESPACE_BYTES
from engram.constants_mutations import MAX_REQUEST_ID_BYTES, MutationOperation
from engram.errors import ConflictError, InvalidRequestError, LifecycleError, ResourceNotFoundError
from engram.mutations import mutation_receipt_to_dict
from engram.responses import response_mutation_result_to_dict
from engram.service_requests import normalize_service_human_id, require_cache_request
from engram.text import normalize
from engram.validation import require_any_text


def learn_response(
    core,
    request: str,
    response: str,
    request_id: str,
    human_id: str = DEFAULT_HUMAN_ID,
    namespace: str = "",
    context_fingerprint: str = "",
    source_label: str = DEFAULT_LEARNED_SOURCE_LABEL,
    metadata: dict = EMPTY_METADATA,
) -> dict:
    """Create one DYNAMIC ACTIVE response artifact; it supersedes the answers holding its retrieval keys."""
    with core.lock:
        core.require_running()
        require_cache_request(request)
        require_any_text(response, "response", MAX_RESPONSE_BYTES, blank_is_empty=True)
        require_any_text(request_id, "request_id", MAX_REQUEST_ID_BYTES, blank_is_empty=True)
        require_any_text(namespace, "namespace", MAX_NAMESPACE_BYTES, allow_empty=True)
        require_any_text(context_fingerprint, "context_fingerprint", MAX_CONTEXT_FINGERPRINT_BYTES, allow_empty=True)
        require_any_text(source_label, "source_label", MAX_SOURCE_LABEL_BYTES, allow_empty=True)
        if normalize(response) == "idk":
            raise InvalidRequestError("IDK is not a cacheable response")
        if not isinstance(metadata, dict):
            raise InvalidRequestError("metadata must be an object")
        metadata = dict(metadata)
        normalized_human_id = normalize_service_human_id(human_id)
        if normalized_human_id != DEFAULT_HUMAN_ID and request_id not in core.learn_requests:
            with core.engram.session_lock:
                sessions.require_session_available(core.engram, normalized_human_id)
        mutation = core.response_mutations.learn_response(
            request,
            response,
            request_id,
            normalized_human_id,
            namespace,
            context_fingerprint,
            source_label,
            metadata,
        )
        replayed = mutation.get("replayed", False)
        receipt_value = mutation_receipt_to_dict(mutation.get("receipt", {}))
        receipt_result = receipt_value.get("result", False)
        if not isinstance(receipt_result, dict):
            raise LifecycleError("response mutation receipt result is not an object")
        receipt_statement_id = receipt_result.get("statement_id", False)
        evicted_statement_ids = receipt_result.get("evicted_statement_ids", False)
        superseded_statement_ids = receipt_result.get("superseded_statement_ids", False)
        if not isinstance(receipt_statement_id, str) or not isinstance(evicted_statement_ids, list):
            raise LifecycleError("response mutation receipt result is malformed")
        if not isinstance(superseded_statement_ids, list):
            raise LifecycleError("response mutation receipt result is malformed")
        result_code = receipt_value.get("result_code", "")
        learned = result_code != "REJECTED_CAPACITY"
        if learned and not replayed:
            core.engram.eviction_count += len(evicted_statement_ids)
        if learned and not replayed and normalized_human_id != DEFAULT_HUMAN_ID:
            with core.engram.session_lock:
                sessions.get_session(core.engram, normalized_human_id, create_if_missing=True)
                sessions.update_session_context(core.engram, normalized_human_id, response)
        if not replayed:
            core.learn_requests[request_id] = {"statement_id": receipt_statement_id}
            core.enforce_transient_bound()
        if replayed:
            core.regulated_metrics["idempotent_retries"] += 1
        elif learned:
            metric_name = "learned_replaced" if superseded_statement_ids else "learned_created"
            core.regulated_metrics[metric_name] += 1
        action = "rejected_capacity"
        if learned:
            action = "replaced" if superseded_statement_ids else "created"
        result = {
            "learned": learned,
            "statement_id": receipt_statement_id,
            "action": action,
            "request_id": request_id,
            "human_id": normalized_human_id,
            "namespace": namespace,
            "context_fingerprint": context_fingerprint,
            "source_label": source_label,
            "idempotent": replayed,
            "result_code": result_code,
            "evicted_statement_ids": evicted_statement_ids,
            "superseded_statement_ids": superseded_statement_ids,
        }
        result = deepcopy(result)
        return result


def learn_responses(
    core,
    entries: list[dict] | tuple[dict, ...],
    request_id: str,
    human_id: str = DEFAULT_HUMAN_ID,
    namespace: str = "",
    context_fingerprint: str = "",
    source_label: str = DEFAULT_LEARNED_SOURCE_LABEL,
    retire_statement_ids: tuple[str, ...] = (),
    retire_reason: str = "",
) -> dict:
    """Atomically admit one multi-part DYNAMIC ACTIVE response, superseding collisions and retiring old parts."""
    with core.lock:
        core.require_running()
        if not isinstance(entries, (list, tuple)) or not entries:
            raise InvalidRequestError("entries must be a non-empty sequence of response objects")
        require_any_text(request_id, "request_id", MAX_REQUEST_ID_BYTES, blank_is_empty=True)
        require_any_text(namespace, "namespace", MAX_NAMESPACE_BYTES, allow_empty=True)
        require_any_text(context_fingerprint, "context_fingerprint", MAX_CONTEXT_FINGERPRINT_BYTES, allow_empty=True)
        require_any_text(source_label, "source_label", MAX_SOURCE_LABEL_BYTES, allow_empty=True)
        require_any_text(retire_reason, "retire_reason", MAX_FEEDBACK_REASON_BYTES, allow_empty=True)
        if not isinstance(retire_statement_ids, (list, tuple)):
            raise InvalidRequestError("retire_statement_ids must be a sequence of statement IDs")
        normalized_retire = []
        for statement_id in retire_statement_ids:
            require_any_text(statement_id, "statement_id", MAX_ARTIFACT_ID_BYTES, blank_is_empty=True)
            normalized_retire.append(statement_id)
        normalized_entries = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise InvalidRequestError("each learn entry must be an object")
            entry_request = entry.get("request", "")
            entry_response = entry.get("response", "")
            entry_request_id = entry.get("request_id", "")
            entry_metadata = entry.get("metadata", {})
            require_cache_request(entry_request)
            require_any_text(entry_response, "response", MAX_RESPONSE_BYTES, blank_is_empty=True)
            require_any_text(entry_request_id, "request_id", MAX_REQUEST_ID_BYTES, blank_is_empty=True)
            if normalize(entry_response) == "idk":
                raise InvalidRequestError("IDK is not a cacheable response")
            if not isinstance(entry_metadata, dict):
                raise InvalidRequestError("metadata must be an object")
            normalized_entries.append(
                {
                    "request": entry_request,
                    "response": entry_response,
                    "request_id": entry_request_id,
                    "metadata": dict(entry_metadata),
                }
            )
        normalized_human_id = normalize_service_human_id(human_id)
        if normalized_human_id != DEFAULT_HUMAN_ID and request_id not in core.learn_requests:
            with core.engram.session_lock:
                sessions.require_session_available(core.engram, normalized_human_id)
        mutation = core.response_mutations.learn_responses(
            tuple(normalized_entries),
            request_id,
            normalized_human_id,
            namespace,
            context_fingerprint,
            source_label,
            retire_statement_ids=tuple(normalized_retire),
            retire_reason=retire_reason,
        )
        replayed = mutation.get("replayed", False)
        receipt_value = mutation_receipt_to_dict(mutation.get("receipt", {}))
        receipt_result = receipt_value.get("result", False)
        if not isinstance(receipt_result, dict):
            raise LifecycleError("response mutation receipt result is not an object")
        statement_ids = receipt_result.get("statement_ids", False)
        evicted_statement_ids = receipt_result.get("evicted_statement_ids", False)
        superseded_statement_ids = receipt_result.get("superseded_statement_ids", False)
        retired_statement_ids = receipt_result.get("retired_statement_ids", False)
        if (
            not isinstance(statement_ids, list)
            or not isinstance(evicted_statement_ids, list)
            or not isinstance(superseded_statement_ids, list)
            or not isinstance(retired_statement_ids, list)
        ):
            raise LifecycleError("response mutation receipt result is malformed")
        result_code = receipt_value.get("result_code", "")
        learned = result_code != "REJECTED_CAPACITY"
        if learned and not replayed:
            core.engram.eviction_count += len(evicted_statement_ids)
        if learned and not replayed and normalized_human_id != DEFAULT_HUMAN_ID:
            with core.engram.session_lock:
                sessions.get_session(core.engram, normalized_human_id, create_if_missing=True)
                sessions.update_session_context(core.engram, normalized_human_id, normalized_entries[0].get("response", ""))
        if not replayed:
            core.learn_requests[request_id] = {"statement_ids": list(statement_ids)}
            core.enforce_transient_bound()
        replaced_any = bool(superseded_statement_ids or retired_statement_ids)
        if replayed:
            core.regulated_metrics["idempotent_retries"] += 1
        elif learned:
            metric_name = "learned_replaced" if replaced_any else "learned_created"
            core.regulated_metrics[metric_name] += 1
        action = "rejected_capacity"
        if learned:
            action = "replaced" if replaced_any else "created"
        result = {
            "learned": learned,
            "statement_ids": statement_ids,
            "action": action,
            "request_id": request_id,
            "human_id": normalized_human_id,
            "namespace": namespace,
            "context_fingerprint": context_fingerprint,
            "source_label": source_label,
            "idempotent": replayed,
            "result_code": result_code,
            "evicted_statement_ids": evicted_statement_ids,
            "superseded_statement_ids": superseded_statement_ids,
            "retired_statement_ids": retired_statement_ids,
        }
        result = deepcopy(result)
        return result


def recovered_expected_generation(core, request_id: str, statement_id: str, operation: MutationOperation) -> int:
    """Recover the original expected generation from a retained durable receipt, or 0 when unavailable."""
    retained = core.response_mutations.coordinator.mutation_receipts.get_receipt(request_id)
    if not retained or retained.get("operation") != operation:
        return 0
    receipt_result = retained.get("result", {})
    if isinstance(receipt_result, dict):
        if operation == MutationOperation.RETIRE_RESPONSE and receipt_result.get("statement_id", "") == statement_id:
            before_generation = receipt_result.get("before_generation", 0)
            if not isinstance(before_generation, bool) and isinstance(before_generation, int) and before_generation >= 1:
                return before_generation
        if operation == MutationOperation.SUPERSEDE_RESPONSE and receipt_result.get("expected_statement_id", "") == statement_id:
            expected = receipt_result.get("expected_generation", 0)
            if not isinstance(expected, bool) and isinstance(expected, int) and expected >= 1:
                return expected
    for change in retained.get("affected_generations", ()):
        if change.get("statement_id", "") == statement_id:
            before_generation = change.get("before_generation", 0)
            if not isinstance(before_generation, bool) and isinstance(before_generation, int) and before_generation >= 1:
                return before_generation
    return 0


def supersede_response(
    core,
    statement_id: str,
    replacement: dict,
    reason: LifecycleMutationReason,
    request_id: str,
    audit_detail: str = "",
) -> dict:
    """Atomically replace one accepted-response artifact with its correction."""

    with core.lock:
        core.require_running()
        require_any_text(statement_id, "statement_id", MAX_ARTIFACT_ID_BYTES, blank_is_empty=True)
        require_any_text(request_id, "request_id", MAX_REQUEST_ID_BYTES, blank_is_empty=True)
        require_any_text(audit_detail, "audit_detail", MAX_FEEDBACK_REASON_BYTES, allow_empty=True)
        previous = core.supersede_requests.get(request_id, {})
        if previous:
            expected_generation = previous.get("expected_generation", 0)
        else:
            expected_generation = recovered_expected_generation(
                core, request_id, statement_id, MutationOperation.SUPERSEDE_RESPONSE
            )
            if expected_generation < 1:
                current = core.engram.response_repository.get_artifact(statement_id)
                expected_generation = current.get("generation", 0)
        mutation = core.response_mutations.supersede_response(
            statement_id,
            expected_generation,
            replacement,
            reason,
            "SupersedeResponse",
            request_id,
            audit_detail,
        )
        if not previous:
            core.supersede_requests[request_id] = {"expected_generation": expected_generation}
            core.enforce_transient_bound()
        if mutation.get("replayed", False):
            core.regulated_metrics["idempotent_retries"] += 1
        result = response_mutation_result_to_dict(mutation)
        return result


def retire_response(core, statement_id: str, reason: str, request_id: str) -> dict:
    """Retire one accepted-response artifact."""
    with core.lock:
        core.require_running()
        require_any_text(statement_id, "statement_id", MAX_ARTIFACT_ID_BYTES, blank_is_empty=True)
        require_any_text(reason, "reason", MAX_FEEDBACK_REASON_BYTES, blank_is_empty=True)
        require_any_text(request_id, "request_id", MAX_REQUEST_ID_BYTES, blank_is_empty=True)
        previous = core.retire_requests.get(request_id, {})
        if previous:
            if not isinstance(previous, dict):
                raise LifecycleError("retirement replay record is malformed")
            previous_result = previous.get("result", False)
            if not isinstance(previous_result, dict):
                raise LifecycleError("retirement replay result is malformed")
            if previous_result.get("statement_id", "") != statement_id or previous_result.get("reason", "") != reason:
                raise ConflictError("request_id is already associated with a different retirement")
            expected_generation = previous.get("expected_generation", False)
            if isinstance(expected_generation, bool) or not isinstance(expected_generation, int):
                raise LifecycleError("retirement replay generation is malformed")
        else:
            recovered = recovered_expected_generation(core, request_id, statement_id, MutationOperation.RETIRE_RESPONSE)
            if recovered >= 1:
                expected_generation = recovered
            else:
                try:
                    current = core.engram.response_repository.get_artifact(statement_id)
                except ResourceNotFoundError as err:
                    raise ResourceNotFoundError("accepted response artifact not found") from err
                current_generation = current.get("generation", False)
                if isinstance(current_generation, bool) or not isinstance(current_generation, int):
                    raise LifecycleError("accepted-response artifact generation is malformed")
                expected_generation = current_generation
        mutation = core.response_mutations.retire_response(
            statement_id,
            expected_generation,
            LifecycleMutationReason.ADMINISTRATIVE,
            "RetireResponse",
            request_id,
            reason,
        )
        replayed = mutation.get("replayed", False)
        if type(replayed) is not bool:
            raise LifecycleError("response mutation replay marker is malformed")
        metric_key = "idempotent_retries" if replayed else "retired"
        metric_value = core.regulated_metrics.get(metric_key, False)
        if isinstance(metric_value, bool) or not isinstance(metric_value, int):
            raise LifecycleError("response mutation metric is malformed")
        core.regulated_metrics[metric_key] = metric_value + 1
        receipt = mutation.get("receipt", False)
        if not isinstance(receipt, dict):
            raise LifecycleError("response mutation receipt is not an object")
        receipt_value = mutation_receipt_to_dict(receipt)
        receipt_result = receipt_value.get("result", False)
        if not isinstance(receipt_result, dict):
            raise LifecycleError("response mutation receipt result is not an object")
        generation = receipt_result.get("generation", False)
        if isinstance(generation, bool) or not isinstance(generation, int):
            raise LifecycleError("response mutation receipt generation is malformed")
        result = {
            "retired": True,
            "statement_id": statement_id,
            "reason": reason,
            "request_id": request_id,
            "idempotent": replayed,
            "generation": generation,
        }
        core.retire_requests[request_id] = {
            "expected_generation": expected_generation,
            "result": result,
        }
        core.enforce_transient_bound()
        result = deepcopy(result)
        return result


def responses_by_support(core, record_ids: list[str]) -> dict:
    """List ACTIVE accepted responses whose support names any given durable record."""
    with core.lock:
        core.require_running()
        if not isinstance(record_ids, list) or not record_ids:
            raise InvalidRequestError("record_ids must be a non-empty list")
        for identifier in record_ids:
            require_any_text(identifier, "record_id", MAX_ARTIFACT_ID_BYTES, blank_is_empty=True)
        wanted = set(record_ids)
        artifacts = core.engram.response_repository.trusted_artifacts()
        statement_ids = sorted(
            identifier
            for identifier, artifact in artifacts.items()
            if artifact.get("lifecycle", LifecycleState.RETIRED) == LifecycleState.ACTIVE
            and any(reference.get("id", "") in wanted for reference in artifact.get("support_references", ()))
        )
        result = {"statement_ids": statement_ids}
        return result
