"""Single-instance gRPC adapter for :class:`engram.service.EngramCore`."""

from argparse import ArgumentParser as argparse_ArgumentParser
from contextlib import suppress
from gc import collect as gc_collect, freeze as gc_freeze
from logging import (
    ERROR,
    INFO,
    WARNING,
    basicConfig,
    getLevelNamesMapping,
    getLogger,
)
from pathlib import Path
from signal import SIGINT, SIGTERM, signal
from sys import argv as sys_argv
from threading import TIMEOUT_MAX, Event as threading_Event, Lock as threading_Lock
from uuid import uuid4

from google.protobuf import empty_pb2, json_format, struct_pb2
from google.protobuf.message import Message as protobuf_Message
from grpc import StatusCode as grpc_StatusCode, server as grpc_server, ssl_server_credentials as grpc_ssl_server_credentials
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from engram import engram_pb2
from engram.config import load_config
from engram.constants import (
    DEFAULT_BIND_ADDRESS,
    DEFAULT_LEARNED_SOURCE_LABEL,
    DEFAULT_MAX_WORKERS,
    DEFAULT_PROPOSE_LIMIT,
    EMPTY_CONFIG,
    GRPC_SERVER_OPTIONS,
)
from engram.constants_artifacts import MAX_METADATA_DEPTH, MAX_METADATA_ITEMS
from engram.constants_resolution import MAX_DIAGNOSTIC_ID_BYTES
from engram.constants_service import GRPC_REGULATOR_OUTCOME_NAMES
from engram.engram_pb2_grpc import (
    EngramEvidenceServiceServicer,
    EngramServiceServicer,
    add_EngramEvidenceServiceServicer_to_server,
    add_EngramServiceServicer_to_server,
)
from engram.errors import (
    ConflictError,
    ConversationOwnershipError,
    EngramCoreError,
    InvalidRequestError,
    LifecycleError,
    ResolutionCancelledError,
    ResourceExhaustedError,
    ResourceNotFoundError,
    failure_origin,
)
from engram.health import CountedExecutor, EngramHealth, HealthInterceptor, HealthPage
from engram.identity import query_identity_from_dict
from engram.resolution import resolution_result_to_dict
from engram.resolution_budget import resolution_budget_from_dict
from engram.service import EngramCore
from engram.service_requests import normalize_service_human_id

LOGGER = getLogger(__name__)
# Log levels for errors returned to a client: internal failures are errors,
# absent resources, cancellations and deadlines are routine caller outcomes.
REQUEST_ERROR_LOG_LEVELS = {
    grpc_StatusCode.INTERNAL: ERROR,
    grpc_StatusCode.CANCELLED: INFO,
    grpc_StatusCode.DEADLINE_EXCEEDED: INFO,
    grpc_StatusCode.NOT_FOUND: INFO,
}
SERVICE_NAME = engram_pb2.DESCRIPTOR.services_by_name["EngramService"].full_name
EVIDENCE_SERVICE_NAME = engram_pb2.DESCRIPTOR.services_by_name["EngramEvidenceService"].full_name

outcome_names = {getattr(engram_pb2, name): outcome for name, outcome in GRPC_REGULATOR_OUTCOME_NAMES.items()}


MIN_SIGNED_INT64 = -(1 << 63)
MAX_SIGNED_INT64 = (1 << 63) - 1
MAX_EXACT_STRUCT_INT = (1 << 53) - 1
MIN_EXACT_STRUCT_INT = -MAX_EXACT_STRUCT_INT


def require_exact_struct_integers(value: object) -> None:
    """Reject integers that IEEE 754 double inside protobuf Struct cannot preserve exactly."""
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        if value < MIN_EXACT_STRUCT_INT or value > MAX_EXACT_STRUCT_INT:
            raise InvalidRequestError("protobuf Struct cannot represent integer exactly outside signed 53-bit range")
        return
    if isinstance(value, dict):
        for item in value.values():
            require_exact_struct_integers(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            require_exact_struct_integers(item)


def to_struct(value: dict) -> struct_pb2.Struct:
    """Convert a JSON-ready core result to its protobuf representation."""
    require_exact_struct_integers(value)
    result = struct_pb2.Struct()
    json_format.ParseDict(value, result)
    return result


def from_struct(value: struct_pb2.Struct) -> dict:
    """Convert a Struct message into a Python dictionary."""
    result = json_format.MessageToDict(value, preserving_proto_field_name=True)
    return result


def to_metadata_value(value: object, depth: int = 0) -> engram_pb2.MetadataValue:
    """Encode one native metadata value without collapsing integers and floats into doubles."""
    if depth > MAX_METADATA_DEPTH:
        raise InvalidRequestError(f"metadata exceeds the metadata depth limit of {MAX_METADATA_DEPTH}")
    if isinstance(value, bool):
        encoded = engram_pb2.MetadataValue(bool_value=value)
        return encoded
    if isinstance(value, int):
        if not MIN_SIGNED_INT64 <= value <= MAX_SIGNED_INT64:
            raise InvalidRequestError("metadata integer exceeds signed 64-bit range")
        encoded = engram_pb2.MetadataValue(int_value=value)
        return encoded
    if isinstance(value, float):
        encoded = engram_pb2.MetadataValue(float_value=value)
        return encoded
    if isinstance(value, str):
        encoded = engram_pb2.MetadataValue(string_value=value)
        return encoded
    if isinstance(value, (list, tuple)):
        encoded = engram_pb2.MetadataValue(
            list_value=engram_pb2.MetadataList(values=[to_metadata_value(item, depth + 1) for item in value])
        )
        return encoded
    if isinstance(value, dict):
        encoded = engram_pb2.MetadataValue(map_value=to_metadata_map(value, depth))
        return encoded
    raise InvalidRequestError("metadata contains an unsupported value")


def to_metadata_map(value: dict, depth: int = 0) -> engram_pb2.MetadataMap:
    """Encode a Python metadata dictionary into a typed protobuf MetadataMap."""
    if not isinstance(value, dict):
        raise InvalidRequestError("metadata must be an object")
    if depth > MAX_METADATA_DEPTH:
        raise InvalidRequestError(f"metadata exceeds the metadata depth limit of {MAX_METADATA_DEPTH}")
    entries = []
    for key, item in value.items():
        if not isinstance(key, str):
            raise InvalidRequestError("metadata keys must be strings")
        entries.append(engram_pb2.MetadataEntry(key=key, value=to_metadata_value(item, depth + 1)))
    encoded = engram_pb2.MetadataMap(entries=entries)
    return encoded


def decode_metadata_value(value: engram_pb2.MetadataValue, depth: int, item_count: list[int]) -> object:
    """Decode one typed protobuf MetadataValue into its exact Python primitive or container."""
    if depth > MAX_METADATA_DEPTH:
        raise InvalidRequestError(f"metadata exceeds the metadata depth limit of {MAX_METADATA_DEPTH}")
    item_count[0] += 1
    if item_count[0] > MAX_METADATA_ITEMS:
        raise InvalidRequestError(f"metadata exceeds the metadata item limit of {MAX_METADATA_ITEMS}")
    selected_kind = value.WhichOneof("kind") or ""
    if selected_kind == "bool_value":
        bool_result = bool(value.bool_value)
        return bool_result
    if selected_kind == "int_value":
        int_result = int(value.int_value)
        return int_result
    if selected_kind == "float_value":
        float_result = float(value.float_value)
        return float_result
    if selected_kind == "string_value":
        string_result = str(value.string_value)
        return string_result
    if selected_kind == "list_value":
        items = [decode_metadata_value(item, depth + 1, item_count) for item in value.list_value.values]
        return items
    if selected_kind == "map_value":
        mapped = decode_metadata_map(value.map_value, depth, item_count)
        return mapped
    raise InvalidRequestError("metadata value has no kind set")


def decode_metadata_map(value: engram_pb2.MetadataMap, depth: int, item_count: list[int]) -> dict:
    """Decode a typed protobuf MetadataMap while rejecting duplicate keys and unbounded nesting."""
    if depth > MAX_METADATA_DEPTH:
        raise InvalidRequestError(f"metadata exceeds the metadata depth limit of {MAX_METADATA_DEPTH}")
    decoded: dict = {}
    for entry in value.entries:
        if entry.key in decoded:
            raise InvalidRequestError(f"duplicate metadata key: {entry.key}")
        decoded[entry.key] = decode_metadata_value(entry.value, depth + 1, item_count)
    return decoded


def from_metadata_map(value: engram_pb2.MetadataMap) -> dict:
    """Decode request metadata with exact boolean, signed 64-bit integer, and float types."""
    item_count = [0]
    decoded = decode_metadata_map(value, 0, item_count)
    return decoded


def to_conversation_report(value: dict) -> engram_pb2.ConversationReport:
    """Translate one process-local conversation report while preserving signed 64-bit seeds."""
    learned = value.get("learned_dynamic", [])
    if not isinstance(learned, list) or not all(isinstance(item, dict) for item in learned):
        raise InvalidRequestError("conversation report learned_dynamic must be a list of objects")
    result = engram_pb2.ConversationReport(
        started_at=str(value.get("started_at", "")),
        finished_at=str(value.get("finished_at", "")),
        human_id=str(value.get("human_id", "")),
        initial_bot_text=str(value.get("initial_bot_text", "")),
        random_seed=int(value.get("random_seed", 0)),
        random_seed_present=bool(value.get("random_seed_present", False)),
        summary=to_struct(value.get("summary", {})),
        metrics_baseline=to_struct(value.get("metrics_baseline", {})),
        metrics_final=to_struct(value.get("metrics_final", {})),
        session=to_struct(value.get("session", {})),
        learned_dynamic=[to_struct(item) for item in learned],
    )
    return result


def restore_contract_integers(value: object) -> object:
    """Restore integer JSON fields erased by protobuf Struct's number type."""
    if isinstance(value, dict):
        result: object = {key: restore_contract_integers(item) for key, item in value.items()}
    elif isinstance(value, list):
        result = [restore_contract_integers(item) for item in value]
    elif isinstance(value, float) and value.is_integer():
        restored = int(value)
        if restored < MIN_EXACT_STRUCT_INT or restored > MAX_EXACT_STRUCT_INT:
            raise InvalidRequestError("protobuf Struct number exceeds exact signed 53-bit integer range")
        result = restored
    else:
        result = value
    return result


def contract_from_struct(value: struct_pb2.Struct) -> dict:
    """Convert a Struct into JSON-facing contract primitives."""
    restored = restore_contract_integers(from_struct(value))
    if not isinstance(restored, dict):
        raise InvalidRequestError("contract payload must be an object")
    return restored


def identity_from_struct(value: struct_pb2.Struct) -> dict:
    """Decode a JSON-facing identity payload into its runtime contract."""
    data = contract_from_struct(value)
    result = query_identity_from_dict(data) if data else {}
    return result


def budget_from_struct(value: struct_pb2.Struct) -> dict:
    """Decode a JSON-facing budget payload into its runtime contract."""
    data = contract_from_struct(value)
    result = resolution_budget_from_dict(data) if data else {}
    return result


def to_evidence_resolution(value: dict) -> engram_pb2.ResolutionResult:
    """Translate one validated core result to the explicit wire contract."""
    current = resolution_result_to_dict(value)
    require_exact_struct_integers(current)
    package = current.get("evidence_package", {})
    if not isinstance(package, dict):
        raise InvalidRequestError("resolution evidence package must be an object")
    result = engram_pb2.ResolutionResult(
        outcome=current.get("outcome", ""),
        selected_candidate=current.get("selected_candidate", {}),
        selected_candidate_available=current.get("selected_candidate_available", False),
        response_candidates=current.get("response_candidates", []),
        evidence=current.get("evidence", []),
        confidence=current.get("confidence", 0.0),
        confidence_available=current.get("confidence_available", False),
        reason_codes=current.get("reason_codes", []),
        frame_diagnostics=current.get("frame_diagnostics", {}),
        resolver_results=current.get("resolver_results", []),
        budget=current.get("budget", {}),
        evidence_package_available=current.get("evidence_package_available", False),
        evidence_package={
            "records": package.get("records", []),
            "retained_count": package.get("retained_count", 0),
            "omitted_count": package.get("omitted_count", 0),
            "truncated": package.get("truncated", False),
            "truncation_reasons": package.get("truncation_reasons", []),
        },
    )
    return result


def status_code(error: EngramCoreError, context) -> grpc_StatusCode:
    if isinstance(error, ResolutionCancelledError):
        remaining = context.time_remaining()
        result = (
            grpc_StatusCode.DEADLINE_EXCEEDED
            if isinstance(remaining, (int, float)) and not isinstance(remaining, bool) and remaining <= 0
            else grpc_StatusCode.CANCELLED
        )
        return result
    if isinstance(error, InvalidRequestError):
        result = grpc_StatusCode.INVALID_ARGUMENT
        return result
    if isinstance(error, ResourceNotFoundError):
        result = grpc_StatusCode.NOT_FOUND
        return result
    if isinstance(error, ConflictError):
        result = grpc_StatusCode.ABORTED
        return result
    if isinstance(error, ConversationOwnershipError):
        result = grpc_StatusCode.PERMISSION_DENIED
        return result
    if isinstance(error, LifecycleError):
        result = grpc_StatusCode.FAILED_PRECONDITION
        return result
    if isinstance(error, ResourceExhaustedError):
        result = grpc_StatusCode.RESOURCE_EXHAUSTED
        return result
    result = grpc_StatusCode.INTERNAL
    return result


def grpc_cancellation_check(context, cancelled: threading_Event) -> None:
    """Translate the gRPC call lifecycle into the core cooperative boundary."""
    if cancelled.is_set() or not context.is_active():
        raise ResolutionCancelledError("gRPC resolution request is no longer active")


def require_struct_message(value: protobuf_Message, operation: str) -> struct_pb2.Struct:
    """Require the concrete response type promised by a Struct RPC."""
    if not isinstance(value, struct_pb2.Struct):
        raise InvalidRequestError(f"{operation} returned an invalid protobuf message")
    return value


def require_predicate_message(value: protobuf_Message, operation: str) -> engram_pb2.PredicateResponse:
    """Require the concrete response type promised by a predicate RPC."""
    if not isinstance(value, engram_pb2.PredicateResponse):
        raise InvalidRequestError(f"{operation} returned an invalid protobuf message")
    return value


def require_resolution_message(value: protobuf_Message) -> engram_pb2.ResolutionResult:
    """Require the concrete response type promised by unified resolution."""
    if not isinstance(value, engram_pb2.ResolutionResult):
        raise InvalidRequestError("ResolveEvidence returned an invalid protobuf message")
    return value


def require_report_message(value: protobuf_Message) -> engram_pb2.ConversationReport:
    """Require the concrete response type promised by FinishConversation."""
    if not isinstance(value, engram_pb2.ConversationReport):
        raise InvalidRequestError("FinishConversation returned an invalid protobuf message")
    return value


class EngramGrpcService(EngramServiceServicer):
    """Translate protobuf requests into calls on one shared core; GetStatus also carries the health page's snapshot."""

    def __init__(
        self,
        core: EngramCore,
        health_servicer: health.HealthServicer,
        health_page: HealthPage,
    ) -> None:
        self.core = core
        self.health_servicer = health_servicer
        self.health_page = health_page
        self.sync_health()

    def sync_health(self) -> None:
        """Publish core health for both the aggregate and named services."""
        status = self.core.status()
        # A status without both readiness fields publishes NOT_SERVING.
        serving_status = (
            health_pb2.HealthCheckResponse.SERVING
            if status.get("ready", False) and status.get("healthy", False)
            else health_pb2.HealthCheckResponse.NOT_SERVING
        )
        self.health_servicer.set("", serving_status)
        self.health_servicer.set(SERVICE_NAME, serving_status)
        self.health_servicer.set(EVIDENCE_SERVICE_NAME, serving_status)

    def invoke(self, context, method: str, operation: object, *, request_id: str = "") -> protobuf_Message:
        """Run one RPC operation and translate its failure into a gRPC status.

        An ``EngramCoreError`` aborts the context with its mapped status code, logged at
        that code's level with the error class and origin and returned with an
        ``engram-error-type`` trailer; any other failure aborts as INTERNAL. After every
        RPC, successful or not, the graph reconnect is attempted and health is resynced.
        """
        if not callable(operation):
            raise InvalidRequestError("gRPC operation must be callable")
        diagnostic_id = request_id
        if not (
            isinstance(diagnostic_id, str)
            and 0 < len(diagnostic_id) <= MAX_DIAGNOSTIC_ID_BYTES
            and diagnostic_id.isascii()
            and all(character.isprintable() and not character.isspace() for character in diagnostic_id)
        ):
            diagnostic_id = str(uuid4())
        try:
            result = operation()
            if not isinstance(result, protobuf_Message):
                raise InvalidRequestError("gRPC operation returned a non-message result")
            return result
        except EngramCoreError as err:
            # Keep expected lifecycle outcomes visible without a fault traceback.
            code = status_code(err, context)
            level = REQUEST_ERROR_LOG_LEVELS.get(code, WARNING)
            LOGGER.log(
                level,
                "Engram gRPC request ended with %s operation=%s request_id=%s (%s)",
                code.name,
                method,
                diagnostic_id,
                failure_origin(err),
            )
            metadata: list[tuple[str, str]] = [
                ("engram-error-type", type(err).__name__),
                ("engram-request-id", diagnostic_id),
            ]
            context.set_trailing_metadata(tuple(metadata))
            context.abort(code, str(err))
            # ServicerContext.abort always raises; the original failure propagates if a context ever returns.
            raise
        except Exception as err:
            LOGGER.error(
                "Unhandled Engram gRPC operation failure operation=%s request_id=%s (%s)",
                method,
                diagnostic_id,
                failure_origin(err),
            )
            context.set_trailing_metadata((("engram-request-id", diagnostic_id),))
            context.abort(grpc_StatusCode.INTERNAL, "internal Engram failure")
            raise
        finally:
            self.core.reconnect_graph_after_turn()
            self.sync_health()

    def StartConversation(self, request: engram_pb2.StartConversationRequest, context) -> struct_pb2.Struct:
        random_seed_present = request.HasField("random_seed")
        random_seed = request.random_seed if random_seed_present else 0
        message = self.invoke(
            context,
            "StartConversation",
            lambda: to_struct(
                self.core.start_conversation(
                    human_id=normalize_service_human_id(request.human_id),
                    initial_bot_text=request.initial_bot_text,
                    random_seed=random_seed,
                    random_seed_present=random_seed_present,
                )
            ),
        )
        result = require_struct_message(message, "StartConversation")
        return result

    def Chat(self, request: engram_pb2.ChatRequest, context) -> struct_pb2.Struct:
        message = self.invoke(
            context,
            "Chat",
            lambda: to_struct(
                self.core.chat(
                    normalize_service_human_id(request.human_id), request.text, conversation_token=request.conversation_token
                )
            ),
        )
        result = require_struct_message(message, "Chat")
        return result

    def InspectConversation(self, request: engram_pb2.HumanRequest, context) -> struct_pb2.Struct:
        message = self.invoke(
            context,
            "InspectConversation",
            lambda: to_struct(
                self.core.inspect_conversation(
                    normalize_service_human_id(request.human_id), conversation_token=request.conversation_token
                )
            ),
        )
        result = require_struct_message(message, "InspectConversation")
        return result

    def FinishConversation(self, request: engram_pb2.HumanRequest, context) -> engram_pb2.ConversationReport:
        message = self.invoke(
            context,
            "FinishConversation",
            lambda: to_conversation_report(
                self.core.finish_conversation(
                    normalize_service_human_id(request.human_id), conversation_token=request.conversation_token
                )
            ),
        )
        result = require_report_message(message)
        return result

    def StopConversation(self, request: engram_pb2.HumanRequest, context) -> struct_pb2.Struct:
        message = self.invoke(
            context,
            "StopConversation",
            lambda: to_struct(
                self.core.stop_conversation(
                    normalize_service_human_id(request.human_id), conversation_token=request.conversation_token
                )
            ),
        )
        result = require_struct_message(message, "StopConversation")
        return result

    def AddFact(self, request: engram_pb2.AddFactRequest, context) -> struct_pb2.Struct:
        message = self.invoke(
            context, "AddFact", lambda: to_struct(self.core.add_fact(request.text, source_label=request.source_label))
        )
        result = require_struct_message(message, "AddFact")
        return result

    def SetPredicate(self, request: engram_pb2.SetPredicateRequest, context) -> engram_pb2.PredicateResponse:
        def set_predicate() -> engram_pb2.PredicateResponse:
            self.core.set_predicate(request.human_id, request.name, request.value)
            result = engram_pb2.PredicateResponse(value=request.value)
            return result

        message = self.invoke(context, "SetPredicate", set_predicate)
        result = require_predicate_message(message, "SetPredicate")
        return result

    def GetPredicate(self, request: engram_pb2.GetPredicateRequest, context) -> engram_pb2.PredicateResponse:
        message = self.invoke(
            context,
            "GetPredicate",
            lambda: engram_pb2.PredicateResponse(
                value=self.core.get_predicate(request.human_id, request.name, request.default_value),
            ),
        )
        result = require_predicate_message(message, "GetPredicate")
        return result

    def Propose(self, request: engram_pb2.ProposeRequest, context) -> struct_pb2.Struct:
        limit = request.limit if request.HasField("limit") else DEFAULT_PROPOSE_LIMIT
        message = self.invoke(
            context,
            "Propose",
            lambda: to_struct(
                self.core.propose(
                    request=request.request,
                    request_id=request.request_id,
                    human_id=request.human_id,
                    namespace=request.namespace,
                    context_fingerprint=request.context_fingerprint,
                    limit=limit,
                    required_metadata=from_metadata_map(request.required_metadata),
                    required_source_label=request.required_source_label,
                )
            ),
            request_id=request.request_id,
        )
        result = require_struct_message(message, "Propose")
        return result

    def Resolve(self, request: engram_pb2.ResolveRequest, context) -> struct_pb2.Struct:
        outcome = outcome_names.get(request.outcome, "")
        message = self.invoke(
            context,
            "Resolve",
            lambda: to_struct(
                self.core.resolve(
                    request.proposal_id,
                    outcome,
                    statement_id=request.statement_id,
                    reason=request.reason,
                )
            ),
        )
        result = require_struct_message(message, "Resolve")
        return result

    def LearnResponse(self, request: engram_pb2.LearnResponseRequest, context) -> struct_pb2.Struct:
        source_label = request.source_label or DEFAULT_LEARNED_SOURCE_LABEL
        message = self.invoke(
            context,
            "LearnResponse",
            lambda: to_struct(
                self.core.learn_response(
                    request=request.request,
                    response=request.response,
                    request_id=request.request_id,
                    human_id=request.human_id,
                    namespace=request.namespace,
                    context_fingerprint=request.context_fingerprint,
                    source_label=source_label,
                    metadata=from_metadata_map(request.metadata),
                )
            ),
            request_id=request.request_id,
        )
        result = require_struct_message(message, "LearnResponse")
        return result

    def RetireResponse(self, request: engram_pb2.RetireResponseRequest, context) -> struct_pb2.Struct:
        message = self.invoke(
            context,
            "RetireResponse",
            lambda: to_struct(
                self.core.retire_response(
                    request.statement_id,
                    request.reason,
                    request.request_id,
                )
            ),
            request_id=request.request_id,
        )
        result = require_struct_message(message, "RetireResponse")
        return result

    def ResponsesBySupport(self, request: engram_pb2.ResponsesBySupportRequest, context) -> struct_pb2.Struct:
        message = self.invoke(
            context, "ResponsesBySupport", lambda: to_struct(self.core.responses_by_support(list(request.record_ids)))
        )
        result = require_struct_message(message, "ResponsesBySupport")
        return result

    def GetStatus(self, request: empty_pb2.Empty, context) -> struct_pb2.Struct:
        def status() -> struct_pb2.Struct:
            current = self.core.status()
            reply = to_struct({**current, "health": self.health_page.snapshot_from(current)})
            return reply

        message = self.invoke(context, "GetStatus", status)
        result = require_struct_message(message, "GetStatus")
        return result


class EngramEvidenceGrpcService(EngramEvidenceServiceServicer):
    """Expose unified resolution as an additional Engram service."""

    def __init__(self, adapter: EngramGrpcService) -> None:
        self.adapter = adapter

    def ResolveEvidence(
        self,
        request: engram_pb2.ResolveEvidenceRequest,
        context,
    ) -> engram_pb2.ResolutionResult:
        cancelled = threading_Event()
        if not context.add_callback(cancelled.set):
            cancelled.set()
        message = self.adapter.invoke(
            context,
            "ResolveEvidence",
            lambda: to_evidence_resolution(
                self.adapter.core.resolve_request(
                    request=request.request,
                    request_id=request.request_id,
                    human_id=request.human_id,
                    namespace=request.namespace,
                    context_fingerprint=request.context_fingerprint,
                    identity=identity_from_struct(request.identity),
                    required_metadata=from_metadata_map(request.required_metadata),
                    required_source_label=request.required_source_label,
                    budget=budget_from_struct(request.budget),
                    configured_resolvers=tuple(request.configured_resolvers),
                    accept_exact=request.accept_exact,
                    cancellation_check=lambda: grpc_cancellation_check(context, cancelled),
                )
            ),
            request_id=request.request_id,
        )
        result = require_resolution_message(message)
        return result


class EngramGrpcServer:
    """Own one gRPC server, one health service, one HTTP health page and exactly one Engram core.

    `http` is the validated `http` section of Engram's configuration; the page is served only when it is enabled, so a
    server built without it serves no page while GetStatus still carries the health snapshot.
    """

    def __init__(
        self,
        core: EngramCore,
        *,
        bind_address: str = DEFAULT_BIND_ADDRESS,
        max_workers: int = DEFAULT_MAX_WORKERS,
        tls_certificate: bytes = b"",
        tls_private_key: bytes = b"",
        use_tls: bool = False,
        http: dict = EMPTY_CONFIG,
        message_limit_bytes: int = 0,
    ) -> None:
        if not isinstance(bind_address, str) or not bind_address.strip():
            raise InvalidRequestError("bind_address must be a non-empty string")
        if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
            raise InvalidRequestError("max_workers must be a positive integer")
        if isinstance(message_limit_bytes, bool) or not isinstance(message_limit_bytes, int) or message_limit_bytes < 0:
            raise InvalidRequestError("message_limit_bytes must be a non-negative integer")
        if not isinstance(use_tls, bool):
            raise InvalidRequestError("use_tls must be a boolean")
        if bool(tls_certificate) != bool(tls_private_key):
            raise InvalidRequestError("TLS certificate and private key must be configured together")
        if use_tls and (not tls_certificate or not tls_private_key):
            raise InvalidRequestError("TLS certificate and private key must not be empty")

        self.core = core
        self.bind_address = bind_address
        self.started = False
        self.shutdown_started = False
        self.health_metrics = EngramHealth(str(uuid4()))
        self.health_page = HealthPage(http, self.health_metrics, core.status, self.stopping)
        self.health_servicer = health.HealthServicer()
        self.service = EngramGrpcService(core, self.health_servicer, self.health_page)
        self.evidence_service = EngramEvidenceGrpcService(self.service)
        # A call that waits for one of these threads is in Engram's queue until a thread starts it.
        executor = CountedExecutor(self.health_metrics, max_workers)
        # A host that carries larger messages than gRPC's own defaults names its message limit; 0 keeps gRPC's.
        options = list(GRPC_SERVER_OPTIONS)
        if message_limit_bytes:
            options.extend(
                (("grpc.max_receive_message_length", message_limit_bytes), ("grpc.max_send_message_length", message_limit_bytes))
            )
        self.internal_server = grpc_server(executor, interceptors=[HealthInterceptor(self.health_metrics)], options=options)
        bound = False
        try:
            add_EngramServiceServicer_to_server(self.service, self.internal_server)
            add_EngramEvidenceServiceServicer_to_server(self.evidence_service, self.internal_server)
            health_pb2_grpc.add_HealthServicer_to_server(self.health_servicer, self.internal_server)

            if tls_certificate and tls_private_key:
                credentials = grpc_ssl_server_credentials([(tls_private_key, tls_certificate)])
                self.bound_port = self.internal_server.add_secure_port(bind_address, credentials)
            else:
                self.bound_port = self.internal_server.add_insecure_port(bind_address)
            if self.bound_port == 0:
                raise InvalidRequestError(f"gRPC server could not bind to {bind_address}")
            bound = True
        finally:
            if not bound:
                # Retire only the transport this constructor created; the caller keeps its core.
                # The server never started, so it has no calls to wait for and stops at once.
                self.internal_server.stop(0)
                executor.shutdown(wait=False, cancel_futures=True)

        self.internal_closed = False
        self.lifecycle_lock = threading_Lock()

    def stopping(self) -> bool:
        """Whether shutdown has begun; the health page then reports the server not ready."""
        return self.shutdown_started

    @property
    def target(self) -> str:
        """Return the dial target, including an allocated ephemeral port."""
        if self.bind_address.endswith(":0"):
            result = f"{self.bind_address[:-1]}{self.bound_port}"
            return result
        result = self.bind_address
        return result

    def start(self) -> str:
        """Start accepting RPCs and return the client dial target."""
        with self.lifecycle_lock:
            if self.shutdown_started:
                raise LifecycleError("gRPC server has already stopped")
            if not self.started:
                self.service.sync_health()
                self.internal_server.start()
                self.started = True
                self.health_page.grpc_state.update(available=True, url=self.target)
                self.health_page.start()
            result = self.target
            return result

    def wait_for_termination(self, timeout: float = 0.0, timeout_present: bool = False) -> bool:
        """Wait for server termination, returning gRPC's timeout indicator."""
        if timeout_present or timeout:
            result = self.internal_server.wait_for_termination(timeout=timeout)
            return result
        result = self.internal_server.wait_for_termination()
        return result

    def stop(self) -> bool:
        """Stop admission, wait for every call in progress to finish, then close the single core instance.

        No call is cut short for the time it takes: gRPC's drain is given the longest wait the platform has, which is
        no limit, and cancels nothing while a call is still running.
        """
        with self.lifecycle_lock:
            if self.internal_closed:
                result = False
                return result
            try:
                if not self.shutdown_started:
                    self.shutdown_started = True
                    self.health_page.grpc_state["available"] = False
                    self.health_servicer.enter_graceful_shutdown()
                    stop_event = self.internal_server.stop(TIMEOUT_MAX if self.started else 0)
                    stop_event.wait()
            finally:
                # A drain that raises still retires the page and the core, which waits for its own in-flight work.
                self.health_page.stop()
                closed = self.core.close()
                self.internal_closed = True
            return closed


def read_tls_files(parser: argparse_ArgumentParser, certificate_path: str, private_key_path: str) -> tuple[bytes, bytes]:
    if bool(certificate_path) != bool(private_key_path):
        parser.error("--tls-cert and --tls-key must be provided together")
    if not certificate_path:
        result = b"", b""
        return result
    try:
        certificate = Path(certificate_path).read_bytes()
        private_key = Path(private_key_path).read_bytes()
    except OSError as err:
        parser.error(f"unable to read TLS files: {err}")
    if not certificate or not private_key:
        parser.error("TLS certificate and private key files must not be empty")
    return certificate, private_key


def main(argv: tuple[str, ...] = ()) -> int:
    """Run Engram until SIGINT or SIGTERM requests graceful shutdown."""
    parser = argparse_ArgumentParser(description="Run the single-instance Engram gRPC server")
    parser.add_argument("--bind", default=DEFAULT_BIND_ADDRESS, help="listen address, default: %(default)s")
    parser.add_argument("--config-path", default="", help="Engram YAML configuration")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS, help="maximum concurrent RPC handlers")
    parser.add_argument("--tls-cert", default="", help="PEM server certificate")
    parser.add_argument("--tls-key", default="", help="PEM server private key")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args(argv)
    log_level = getLevelNamesMapping().get(args.log_level, INFO)
    basicConfig(level=log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    certificate, private_key = read_tls_files(parser, args.tls_cert, args.tls_key)

    config = load_config(args.config_path) if args.config_path else {}
    try:
        core = EngramCore(config=config)
    except (EngramCoreError, RuntimeError) as err:
        # An enabled graph that is unreachable or fails schema preflight
        # raises RuntimeError at startup; report it like any startup failure.
        LOGGER.error("Unable to initialize Engram gRPC server", exc_info=err)
        result = 1
        return result
    # main owns the core until a constructed server takes over its closure.
    server_constructed = False
    try:
        server = EngramGrpcServer(
            core,
            bind_address=args.bind,
            max_workers=args.max_workers,
            tls_certificate=certificate,
            tls_private_key=private_key,
            use_tls=bool(args.tls_cert or args.tls_key),
            http=core.engram.config.get("http", EMPTY_CONFIG),
        )
        server_constructed = True
    except (EngramCoreError, RuntimeError) as err:
        LOGGER.error("Unable to initialize Engram gRPC server", exc_info=err)
        result = 1
        return result
    finally:
        if not server_constructed:
            core.close()

    shutdown_requested = threading_Event()

    # signal.signal calls a handler with (signum, frame); shutdown needs only the signal number.
    def request_shutdown(signum, unused_frame) -> None:
        LOGGER.info("Received signal %s; beginning graceful shutdown", signum)
        shutdown_requested.set()

    try:
        signal(SIGINT, request_shutdown)
        signal(SIGTERM, request_shutdown)

        # Models, seed data, and the stored state live for the whole process.
        # Freezing them after startup keeps full garbage collections from
        # rescanning them, which otherwise pauses requests for hundreds of
        # milliseconds on a large store.
        gc_collect()
        gc_freeze()
        server.start()
        LOGGER.info("Engram gRPC server listening on %s", server.target)
        with suppress(KeyboardInterrupt):
            shutdown_requested.wait()
    finally:
        # A startup or wait failure still retires the server and its core; the
        # original failure keeps propagating and a shutdown failure is logged.
        try:
            server.stop()
            stopped = True
        except EngramCoreError as err:
            LOGGER.error("Engram gRPC shutdown failed", exc_info=err)
            stopped = False
    if not stopped:
        result = 1
        return result
    LOGGER.info("Engram gRPC server stopped")
    result = 0
    return result


def console_main() -> int:
    """Run the packaged console entry point with the process arguments."""
    result = main(tuple(sys_argv[1:]))
    return result


if __name__ == "__main__":
    raise SystemExit(main(tuple(sys_argv[1:])))
