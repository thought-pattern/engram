"""Transport-neutral accepted-response mutation operations."""

from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid5

from engram.artifacts import (
    cached_response_artifact_from_dict,
    cached_response_artifact_to_dict,
    require_lifecycle_transition,
    validate_artifact_provenance,
    validate_cached_response_artifact,
)
from engram.constants_artifacts import (
    INITIAL_ARTIFACT_STATISTICS,
    LIFECYCLE_AUDIT_KEY,
    MAX_ARTIFACT_ID_BYTES,
    MAX_CALLER_ID_BYTES,
    MAX_LIFECYCLE_AUDIT_DETAIL_BYTES,
    AdmissionOutcome,
    LifecycleMutationReason,
    LifecycleOperation,
    LifecycleState,
    Tier,
)
from engram.constants_mutations import MutationOperation, MutationResultCode, ReceiptCompletionState, ReceiptLookupOutcome
from engram.coordination import AtomicMutationCoordinator, validate_mutation_execution_result
from engram.errors import ConflictError, InvalidRequestError
from engram.identity import (
    extract_standalone_identity,
    retrieval_form,
    retrieval_representation,
    retrieval_representation_bindings,
    scope_key,
    trusted_scoped_retrieval_key_signature,
)
from engram.mutations import (
    artifact_generation_change,
    canonical_payload_signature,
    mutation_receipt,
    mutation_receipt_to_dict,
    normalize_artifact_generation_changes,
    receipt_lookup_receipt,
    validate_mutation_receipt,
)
from engram.repository import repository_state_with_artifact_updates, validate_tier_admission_policy
from engram.support import validate_support_reference
from engram.validation import require_text


def utc_receipt_clock() -> str:
    """Return one canonical UTC receipt timestamp."""

    timestamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    return timestamp


def mapping_copy(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise ConflictError(f"authoritative artifact {name} must be an object")
    copied = dict(value)
    return copied


def response_mutation_result(
    receipt: dict,
    replayed: bool,
) -> dict:
    """Build one validated mutation-result dictionary."""
    validated_receipt = validate_mutation_receipt(receipt)
    if not isinstance(replayed, bool):
        raise InvalidRequestError("response mutation replayed must be a boolean")
    result: dict = {
        "receipt": validated_receipt,
        "replayed": replayed,
    }
    return result


def response_mutation_result_from_execution(execution: dict) -> dict:
    """Build a mutation-result dictionary from one coordinated execution."""
    validated = validate_mutation_execution_result(execution)
    result = response_mutation_result(
        receipt=validated.get("receipt", {}),
        replayed=False,
    )
    return result


def response_mutation_result_to_dict(value: dict) -> dict:
    """Return the stable external dictionary for one validated mutation result."""
    validated = response_mutation_result(**value)
    receipt = validated.get("receipt", {})
    receipt_value = mutation_receipt_to_dict(receipt)
    result = {
        "request_id": receipt.get("request_id", ""),
        "operation": receipt.get("operation", MutationOperation.COMMIT_RESPONSE).value,
        "result_code": receipt.get("result_code", MutationResultCode.REJECTED_CAPACITY).value,
        "result": receipt_value.get("result", {}),
        "receipt_sequence": receipt.get("sequence", 0),
        "replayed": validated.get("replayed", False),
    }
    return result


def validate_base_response_artifact(artifact: dict) -> dict:
    """Validate the stricter invariants for a new accepted response."""
    try:
        validated_artifact = validate_cached_response_artifact(artifact)
    except InvalidRequestError as err:
        raise InvalidRequestError("commit artifact must be a CachedResponseArtifact") from err
    if validated_artifact.get("lifecycle", LifecycleState.RETIRED) != LifecycleState.ACTIVE:
        raise InvalidRequestError("base commit requires an ACTIVE artifact")
    if validated_artifact.get("generation", 0) != 1:
        raise InvalidRequestError("base commit requires artifact generation 1")
    if retrieval_form(validated_artifact.get("response", "")) == "idk":
        raise InvalidRequestError("IDK is not a cacheable response")
    if LIFECYCLE_AUDIT_KEY in validated_artifact.get("metadata", {}):
        raise InvalidRequestError("base commit metadata must not use the reserved lifecycle_audit field")
    return validated_artifact


def response_collision_owner_ids(
    artifact: dict,
    coordinator: AtomicMutationCoordinator,
) -> tuple[str, ...]:
    """Return current owners that collide with an artifact's retrieval keys."""
    artifacts = coordinator.repository.trusted_artifacts()
    target_keys = tuple(
        binding.get("key", {})
        for binding in retrieval_representation_bindings(artifact.get("retrieval", {}), artifact.get("scope", {}))
    )
    # The key index narrows the check to artifacts that carry one of the keys,
    # and it tracks the live state, so every candidate names a stored artifact.
    candidates = coordinator.repository.key_owner_ids(target_keys)
    owners = {
        statement_id
        for statement_id, current in ((statement_id, artifacts.get(statement_id, {})) for statement_id in candidates)
        if current.get("lifecycle", LifecycleState.ACTIVE) == LifecycleState.ACTIVE
        if any(
            any(binding.get("key", {}) == target_key for target_key in target_keys)
            for binding in retrieval_representation_bindings(current.get("retrieval", {}), current.get("scope", {}))
        )
    }
    result = tuple(sorted(owners))
    return result


class AcceptedResponseService:
    """Apply accepted-response commands through one atomic coordinator."""

    def __init__(
        self,
        coordinator: AtomicMutationCoordinator,
        admission_policy: dict,
        *,
        clock: object = utc_receipt_clock,
    ) -> None:
        if not isinstance(coordinator, AtomicMutationCoordinator):
            raise InvalidRequestError("response coordinator must be an AtomicMutationCoordinator")
        validated_policy = validate_tier_admission_policy(admission_policy)
        if not callable(clock):
            raise InvalidRequestError("response receipt clock must be callable")
        self.internal_coordinator = coordinator
        self.internal_admission_policy = validated_policy
        self.internal_clock = clock

    def receipt_time(self) -> str:
        """Read and validate the configured mutation clock boundary."""
        value = self.internal_clock()
        if not isinstance(value, str):
            raise InvalidRequestError("response receipt clock must return a timestamp string")
        return value

    @property
    def coordinator(self) -> AtomicMutationCoordinator:
        coordinator = self.internal_coordinator
        return coordinator

    def internal_lookup(
        self,
        request_id: str,
        operation: MutationOperation,
        payload_signature: str,
    ) -> dict:
        lookup = self.internal_coordinator.receipt_lookup(request_id, operation, payload_signature)
        return lookup

    def commit_response(self, artifact: dict, request_id: str) -> dict:
        """Create one accepted-response artifact without implicit replacement."""

        artifact = validate_base_response_artifact(artifact)
        payload_signature = canonical_payload_signature({"artifact": cached_response_artifact_to_dict(artifact)})
        with self.internal_coordinator.mutation():
            lookup = self.internal_lookup(request_id, MutationOperation.COMMIT_RESPONSE, payload_signature)
            outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
            if outcome == ReceiptLookupOutcome.REPLAY:
                result = response_mutation_result(
                    receipt=receipt_lookup_receipt(lookup),
                    replayed=True,
                )
                return result
            if outcome == ReceiptLookupOutcome.IN_PROGRESS:
                raise ConflictError(f"mutation request is already in progress: {request_id}")
            if outcome == ReceiptLookupOutcome.EXPIRED:
                raise ConflictError(f"mutation request result expired and cannot be reapplied safely: {request_id}")
            if outcome == ReceiptLookupOutcome.CONFLICT:
                raise ConflictError(f"request_id is already associated with a different mutation: {request_id}")
            created_at = self.receipt_time()
            result = self.commit_new_locked(artifact, request_id, payload_signature, created_at)
            return result

    def superseded_by_learned(self, current: dict, replacement_id: str, request_id: str, occurred_at: str) -> dict:
        """`current` as SUPERSEDED by the newer learned response `replacement_id`, one generation on."""
        updated = cached_response_artifact_to_dict(current)
        updated["generation"] = current.get("generation", 0) + 1
        updated["lifecycle"] = LifecycleState.SUPERSEDED.value
        updated["superseded_by"] = replacement_id
        updated_metadata = mapping_copy(updated.get("metadata", {}), "metadata")
        updated_metadata[LIFECYCLE_AUDIT_KEY] = {
            "operation": MutationOperation.SUPERSEDE_RESPONSE.value,
            "reason": LifecycleMutationReason.STALE.value,
            "caller_id": "LearnResponse",
            "request_id": request_id,
            "occurred_at": occurred_at,
            "detail": "replaced by a newer learned response",
            "replacement_statement_id": replacement_id,
        }
        updated["metadata"] = updated_metadata
        superseded = cached_response_artifact_from_dict(updated)
        return superseded

    def commit_new_locked(
        self,
        artifact: dict,
        request_id: str,
        payload_signature: str,
        created_at: str,
        *,
        replaces_owners: bool = False,
    ) -> dict:
        """Admit one new artifact; a learned response (`replaces_owners`) supersedes the answers holding its keys."""
        current = self.internal_coordinator.repository.trusted_state()
        current_artifacts = current.get("artifacts", {})
        if artifact.get("statement_id", "") in current_artifacts:
            raise ConflictError(f"artifact statement_id already exists: {artifact.get('statement_id', '')}")
        collision_owner_ids = response_collision_owner_ids(artifact, self.internal_coordinator)
        if collision_owner_ids and not replaces_owners:
            named = ", ".join(collision_owner_ids)
            raise ConflictError(f"retrieval key collision with existing statement IDs: {named}")

        plan = self.internal_coordinator.repository.plan_admission(
            artifact,
            self.internal_admission_policy,
            protected_ids=collision_owner_ids if replaces_owners else (),
        )
        admission_outcome = plan.get("outcome", AdmissionOutcome.REJECTED_CAPACITY)
        evicted_statement_ids = plan.get("evicted_statement_ids", ())
        repository_candidate = plan.get("candidate", {})
        superseded = ()
        if admission_outcome == AdmissionOutcome.REJECTED_CAPACITY:
            result_code = MutationResultCode.REJECTED_CAPACITY
            affected_generations = ()
        else:
            result_code = (
                MutationResultCode.CREATED_WITH_EVICTION
                if admission_outcome == AdmissionOutcome.ADMITTED_WITH_EVICTION
                else MutationResultCode.CREATED
            )
            superseded = tuple(
                self.superseded_by_learned(
                    current_artifacts.get(statement_id, {}), artifact.get("statement_id", ""), request_id, created_at
                )
                for statement_id in collision_owner_ids
            )
            if superseded:
                repository_candidate = repository_state_with_artifact_updates(repository_candidate, superseded)
            # Evicted IDs come from the live state the plan was built from.
            removed = tuple(
                artifact_generation_change(
                    statement_id,
                    current_artifacts.get(statement_id, {}).get("generation", 0),
                    0,
                )
                for statement_id in evicted_statement_ids
            )
            replaced = tuple(
                artifact_generation_change(item.get("statement_id", ""), item.get("generation", 0) - 1, item.get("generation", 0))
                for item in superseded
            )
            affected_generations = normalize_artifact_generation_changes(
                (
                    *removed,
                    *replaced,
                    artifact_generation_change(artifact.get("statement_id", ""), 0, artifact.get("generation", 0)),
                )
            )
        result = {
            "statement_id": artifact.get("statement_id", ""),
            "generation": artifact.get("generation", 0),
            "admission_outcome": admission_outcome.value,
            "evicted_statement_ids": list(evicted_statement_ids),
            "superseded_statement_ids": [item.get("statement_id", "") for item in superseded],
        }
        mutation_receipt_value = mutation_receipt(
            sequence=self.internal_coordinator.next_receipt_sequence,
            request_id=request_id,
            operation=MutationOperation.COMMIT_RESPONSE,
            payload_signature=payload_signature,
            result_code=result_code,
            affected_generations=affected_generations,
            result=result,
            completion_state=ReceiptCompletionState.COMPLETED,
            created_at=created_at,
        )
        candidate = self.internal_coordinator.build_candidate(
            repository_candidate,
            mutation_receipt_value,
        )
        execution = self.internal_coordinator.execute(candidate)
        result = response_mutation_result_from_execution(execution)
        return result

    def retired_by_learned(self, current: dict, request_id: str, occurred_at: str, detail: str) -> dict:
        """`current` as RETIRED during an atomic replacement learn, one generation on."""
        require_lifecycle_transition(
            current.get("lifecycle", LifecycleState.RETIRED),
            LifecycleState.RETIRED,
            LifecycleOperation.RETIRE,
        )
        updated = cached_response_artifact_to_dict(current)
        updated["generation"] = current.get("generation", 0) + 1
        updated["lifecycle"] = LifecycleState.RETIRED.value
        updated_metadata = mapping_copy(updated.get("metadata", {}), "metadata")
        updated_metadata[LIFECYCLE_AUDIT_KEY] = {
            "operation": MutationOperation.RETIRE_RESPONSE.value,
            "reason": LifecycleMutationReason.ADMINISTRATIVE.value,
            "caller_id": "LearnResponse",
            "request_id": request_id,
            "occurred_at": occurred_at,
            "detail": detail or "replaced by a newer learned response",
        }
        updated["metadata"] = updated_metadata
        retired = cached_response_artifact_from_dict(updated)
        return retired

    def build_learned_artifact(
        self,
        request: str,
        response: str,
        entry_request_id: str,
        provenance: dict,
        scope: dict,
        metadata: dict,
    ) -> dict:
        """Build and validate one DYNAMIC ACTIVE learned-response artifact off-live."""
        support_records = metadata.get("support", [])
        if not isinstance(support_records, list) or not all(isinstance(record, dict) for record in support_records):
            raise InvalidRequestError("learn response metadata support must be an array of objects")
        try:
            support_references = tuple(validate_support_reference(record) for record in support_records)
        except ValueError as err:
            raise InvalidRequestError(str(err)) from err
        raw_artifact = {
            "statement_id": f"response_{uuid5(NAMESPACE_URL, f'engram:LearnResponse:{entry_request_id}').hex}",
            "generation": 1,
            "response": response,
            "query_identity": extract_standalone_identity(request, scope),
            "retrieval": retrieval_representation(request),
            "tier": Tier.DYNAMIC,
            "lifecycle": LifecycleState.ACTIVE,
            "scope": scope,
            "support_references": support_references,
            "valid_from": "",
            "valid_from_available": False,
            "valid_until": "",
            "valid_until_available": False,
            "superseded_by": "",
            "provenance": provenance,
            "statistics": INITIAL_ARTIFACT_STATISTICS,
            "metadata": dict(metadata),
        }
        artifact = validate_cached_response_artifact(raw_artifact)
        artifact = validate_base_response_artifact(artifact)
        return artifact

    def commit_batch_locked(
        self,
        artifacts: tuple[dict, ...],
        request_id: str,
        payload_signature: str,
        created_at: str,
        *,
        retire_statement_ids: tuple[str, ...] = (),
        retire_reason: str = "",
    ) -> dict:
        """Admit or refuse one complete learned-response batch atomically without partial eviction."""
        current = self.internal_coordinator.repository.trusted_state()
        current_artifacts = current.get("artifacts", {})
        seen_keys: set[tuple] = set()
        superseded_by_map: dict[str, str] = {}
        for artifact in artifacts:
            statement_id = artifact.get("statement_id", "")
            if statement_id in current_artifacts:
                raise ConflictError(f"artifact statement_id already exists: {statement_id}")
            bindings = retrieval_representation_bindings(artifact.get("retrieval", {}), artifact.get("scope", {}))
            entry_keys = {trusted_scoped_retrieval_key_signature(binding.get("key", {})) for binding in bindings}
            if seen_keys & entry_keys:
                raise ConflictError("batch learned responses collide on a retrieval key")
            seen_keys.update(entry_keys)
            for owner_id in response_collision_owner_ids(artifact, self.internal_coordinator):
                superseded_by_map.setdefault(owner_id, statement_id)

        collision_owner_ids = tuple(sorted(superseded_by_map))
        plan = self.internal_coordinator.repository.plan_batch_admission(
            artifacts,
            self.internal_admission_policy,
            protected_ids=collision_owner_ids,
        )
        admission_outcome = plan.get("outcome", AdmissionOutcome.REJECTED_CAPACITY)
        evicted_statement_ids = plan.get("evicted_statement_ids", ())
        repository_candidate = plan.get("candidate", {})
        superseded: tuple[dict, ...] = ()
        retired: tuple[dict, ...] = ()
        if admission_outcome == AdmissionOutcome.REJECTED_CAPACITY:
            result_code = MutationResultCode.REJECTED_CAPACITY
            affected_generations: tuple[dict, ...] = ()
        else:
            result_code = (
                MutationResultCode.CREATED_WITH_EVICTION
                if admission_outcome == AdmissionOutcome.ADMITTED_WITH_EVICTION
                else MutationResultCode.CREATED
            )
            superseded = tuple(
                self.superseded_by_learned(
                    current_artifacts.get(owner_id, {}),
                    superseded_by_map.get(owner_id, ""),
                    request_id,
                    created_at,
                )
                for owner_id in collision_owner_ids
            )
            evicted_set = set(evicted_statement_ids)
            retired_list = []
            seen_retire: set[str] = set()
            for retire_id in retire_statement_ids:
                if retire_id in seen_retire or retire_id in superseded_by_map or retire_id in evicted_set:
                    continue
                seen_retire.add(retire_id)
                existing = current_artifacts.get(retire_id, {})
                if not existing or existing.get("lifecycle", LifecycleState.RETIRED) != LifecycleState.ACTIVE:
                    continue
                retired_list.append(self.retired_by_learned(existing, request_id, created_at, retire_reason))
            retired = tuple(retired_list)
            updates = (*superseded, *retired)
            if updates:
                repository_candidate = repository_state_with_artifact_updates(repository_candidate, updates)
            removed = tuple(
                artifact_generation_change(
                    statement_id,
                    current_artifacts.get(statement_id, {}).get("generation", 0),
                    0,
                )
                for statement_id in evicted_statement_ids
            )
            updated_changes = tuple(
                artifact_generation_change(item.get("statement_id", ""), item.get("generation", 0) - 1, item.get("generation", 0))
                for item in updates
            )
            added = tuple(
                artifact_generation_change(artifact.get("statement_id", ""), 0, artifact.get("generation", 0))
                for artifact in artifacts
            )
            affected_generations = normalize_artifact_generation_changes((*removed, *updated_changes, *added))
        result_payload = {
            "statement_ids": [artifact.get("statement_id", "") for artifact in artifacts],
            "generations": [artifact.get("generation", 0) for artifact in artifacts],
            "admission_outcome": admission_outcome.value,
            "evicted_statement_ids": list(evicted_statement_ids),
            "superseded_statement_ids": [item.get("statement_id", "") for item in superseded],
            "retired_statement_ids": [item.get("statement_id", "") for item in retired],
        }
        mutation_receipt_value = mutation_receipt(
            sequence=self.internal_coordinator.next_receipt_sequence,
            request_id=request_id,
            operation=MutationOperation.COMMIT_RESPONSE,
            payload_signature=payload_signature,
            result_code=result_code,
            affected_generations=affected_generations,
            result=result_payload,
            completion_state=ReceiptCompletionState.COMPLETED,
            created_at=created_at,
        )
        candidate = self.internal_coordinator.build_candidate(
            repository_candidate,
            mutation_receipt_value,
        )
        execution = self.internal_coordinator.execute(candidate)
        result = response_mutation_result_from_execution(execution)
        return result

    def learn_response(
        self,
        request: str,
        response: str,
        request_id: str,
        caller_id: str,
        namespace: str,
        context_fingerprint: str,
        source_label: str,
        metadata: dict,
    ) -> dict:
        """Construct one DYNAMIC ACTIVE response artifact and commit it; it replaces the answers holding its keys."""

        if not isinstance(metadata, dict):
            raise InvalidRequestError("learn response metadata must be an object")
        payload_signature = canonical_payload_signature(
            {
                "operation": MutationOperation.COMMIT_RESPONSE.value,
                "request": request,
                "response": response,
                "caller_id": caller_id,
                "namespace": namespace,
                "context_fingerprint": context_fingerprint,
                "source_label": source_label,
                "metadata": metadata,
            }
        )
        with self.internal_coordinator.mutation():
            lookup = self.internal_lookup(request_id, MutationOperation.COMMIT_RESPONSE, payload_signature)
            outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
            if outcome == ReceiptLookupOutcome.REPLAY:
                result = response_mutation_result(
                    receipt=receipt_lookup_receipt(lookup),
                    replayed=True,
                )
                return result
            if outcome == ReceiptLookupOutcome.IN_PROGRESS:
                raise ConflictError(f"mutation request is already in progress: {request_id}")
            if outcome == ReceiptLookupOutcome.EXPIRED:
                raise ConflictError(f"mutation request result expired and cannot be reapplied safely: {request_id}")
            if outcome == ReceiptLookupOutcome.CONFLICT:
                raise ConflictError(f"request_id is already associated with a different learned response: {request_id}")
            accepted_at = self.receipt_time()
            scope = scope_key(namespace=namespace, context_fingerprint=context_fingerprint)
            provenance = validate_artifact_provenance(
                {"source_label": source_label, "caller_id": caller_id, "accepted_at": accepted_at}
            )
            artifact = self.build_learned_artifact(request, response, request_id, provenance, scope, metadata)
            result = self.commit_new_locked(artifact, request_id, payload_signature, accepted_at, replaces_owners=True)
            return result

    def learn_responses(
        self,
        entries: tuple[dict, ...],
        request_id: str,
        caller_id: str,
        namespace: str,
        context_fingerprint: str,
        source_label: str,
        *,
        retire_statement_ids: tuple[str, ...] = (),
        retire_reason: str = "",
    ) -> dict:
        """Atomically admit one multi-artifact learned response, superseding collisions and retiring old parts."""
        if not isinstance(entries, tuple) or not entries:
            raise InvalidRequestError("learn response entries must be a non-empty tuple")
        normalized_entries = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise InvalidRequestError("each learn response entry must be an object")
            entry_metadata = entry.get("metadata", {})
            if not isinstance(entry_metadata, dict):
                raise InvalidRequestError("learn response metadata must be an object")
            normalized_entries.append(
                {
                    "request": entry.get("request", ""),
                    "response": entry.get("response", ""),
                    "request_id": entry.get("request_id", ""),
                    "metadata": dict(entry_metadata),
                }
            )
        if not isinstance(retire_statement_ids, tuple) or not all(isinstance(item, str) and item for item in retire_statement_ids):
            raise InvalidRequestError("retire_statement_ids must be a tuple of non-empty strings")
        normalized_reason = require_text(
            retire_reason,
            "lifecycle audit_detail",
            MAX_LIFECYCLE_AUDIT_DETAIL_BYTES,
            allow_empty=True,
        )
        payload_signature = canonical_payload_signature(
            {
                "operation": MutationOperation.COMMIT_RESPONSE.value,
                "entries": normalized_entries,
                "caller_id": caller_id,
                "namespace": namespace,
                "context_fingerprint": context_fingerprint,
                "source_label": source_label,
            }
        )
        with self.internal_coordinator.mutation():
            lookup = self.internal_lookup(request_id, MutationOperation.COMMIT_RESPONSE, payload_signature)
            outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
            if outcome == ReceiptLookupOutcome.REPLAY:
                result = response_mutation_result(
                    receipt=receipt_lookup_receipt(lookup),
                    replayed=True,
                )
                return result
            if outcome == ReceiptLookupOutcome.IN_PROGRESS:
                raise ConflictError(f"mutation request is already in progress: {request_id}")
            if outcome == ReceiptLookupOutcome.EXPIRED:
                raise ConflictError(f"mutation request result expired and cannot be reapplied safely: {request_id}")
            if outcome == ReceiptLookupOutcome.CONFLICT:
                raise ConflictError(f"request_id is already associated with a different learned response: {request_id}")
            accepted_at = self.receipt_time()
            scope = scope_key(namespace=namespace, context_fingerprint=context_fingerprint)
            provenance = validate_artifact_provenance(
                {"source_label": source_label, "caller_id": caller_id, "accepted_at": accepted_at}
            )
            artifacts = tuple(
                self.build_learned_artifact(
                    item.get("request", ""),
                    item.get("response", ""),
                    item.get("request_id", ""),
                    provenance,
                    scope,
                    item.get("metadata", {}),
                )
                for item in normalized_entries
            )
            result = self.commit_batch_locked(
                artifacts,
                request_id,
                payload_signature,
                accepted_at,
                retire_statement_ids=retire_statement_ids,
                retire_reason=normalized_reason,
            )
            return result

    def record_response_queries(
        self,
        statement_ids: tuple[str, ...],
        request_id: str,
    ) -> dict:
        """Increment authoritative candidate-query statistics once per artifact."""

        if not isinstance(statement_ids, tuple) or not statement_ids:
            raise InvalidRequestError("response query statement_ids must be a non-empty tuple")
        if not all(isinstance(statement_id, str) and statement_id for statement_id in statement_ids):
            raise InvalidRequestError("response query statement_ids must contain non-empty strings")
        normalized_ids = tuple(sorted(set(statement_ids)))
        if normalized_ids != statement_ids:
            raise InvalidRequestError("response query statement_ids must be sorted and unique")
        payload_signature = canonical_payload_signature({"statement_ids": list(normalized_ids)})
        with self.internal_coordinator.mutation():
            lookup = self.internal_lookup(request_id, MutationOperation.RECORD_RESPONSE_QUERY, payload_signature)
            outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
            if outcome == ReceiptLookupOutcome.REPLAY:
                result = response_mutation_result(
                    receipt=receipt_lookup_receipt(lookup),
                    replayed=True,
                )
                return result
            if outcome != ReceiptLookupOutcome.NEW:
                raise ConflictError(f"response query accounting request cannot be applied: {request_id}")
            updated_artifacts = []
            effects = []
            for statement_id in normalized_ids:
                current = self.internal_coordinator.repository.get_artifact(statement_id)
                current_generation = current.get("generation", 0)
                current_statistics = current.get("statistics", {})
                updated = cached_response_artifact_to_dict(current)
                updated["generation"] = current_generation + 1
                statistics = mapping_copy(updated.get("statistics", {}), "statistics")
                statistics["query_count"] = current_statistics.get("query_count", 0) + 1
                updated["statistics"] = statistics
                artifact = cached_response_artifact_from_dict(updated)
                updated_artifacts.append(artifact)
                effects.append(artifact_generation_change(statement_id, current_generation, artifact.get("generation", 0)))
            repository_candidate = self.internal_coordinator.repository.candidate_with_artifacts(tuple(updated_artifacts))
            recorded_at = self.receipt_time()
            receipt = mutation_receipt(
                sequence=self.internal_coordinator.next_receipt_sequence,
                request_id=request_id,
                operation=MutationOperation.RECORD_RESPONSE_QUERY,
                payload_signature=payload_signature,
                result_code=MutationResultCode.QUERY_RECORDED,
                affected_generations=tuple(effects),
                result={"statement_ids": list(normalized_ids), "recorded_at": recorded_at},
                completion_state=ReceiptCompletionState.COMPLETED,
                created_at=recorded_at,
            )
            candidate = self.internal_coordinator.build_candidate(repository_candidate, receipt)
            execution = self.internal_coordinator.execute(candidate)
            result = response_mutation_result_from_execution(execution)
            return result

    def record_response_hit(self, statement_id: str, request_id: str) -> dict:
        """Increment one authoritative accepted-hit statistic and last-hit time."""

        normalized_id = require_text(statement_id, "response hit statement_id", MAX_ARTIFACT_ID_BYTES, allow_empty=False)
        payload_signature = canonical_payload_signature({"statement_id": normalized_id})
        with self.internal_coordinator.mutation():
            lookup = self.internal_lookup(request_id, MutationOperation.RECORD_RESPONSE_HIT, payload_signature)
            outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
            if outcome == ReceiptLookupOutcome.REPLAY:
                result = response_mutation_result(
                    receipt=receipt_lookup_receipt(lookup),
                    replayed=True,
                )
                return result
            if outcome != ReceiptLookupOutcome.NEW:
                raise ConflictError(f"response hit accounting request cannot be applied: {request_id}")
            current = self.internal_coordinator.repository.get_artifact(normalized_id)
            current_generation = current.get("generation", 0)
            recorded_at = self.receipt_time()
            updated = cached_response_artifact_to_dict(current)
            updated["generation"] = current_generation + 1
            statistics = mapping_copy(updated.get("statistics", {}), "statistics")
            new_hit_count = current.get("statistics", {}).get("hit_count", 0) + 1
            statistics["hit_count"] = new_hit_count
            statistics["last_hit"] = recorded_at
            statistics["last_hit_available"] = True
            updated["statistics"] = statistics
            artifact = cached_response_artifact_from_dict(updated)
            change = artifact_generation_change(normalized_id, current_generation, artifact.get("generation", 0))
            repository_candidate = self.internal_coordinator.repository.candidate_with_artifacts((artifact,))
            receipt = mutation_receipt(
                sequence=self.internal_coordinator.next_receipt_sequence,
                request_id=request_id,
                operation=MutationOperation.RECORD_RESPONSE_HIT,
                payload_signature=payload_signature,
                result_code=MutationResultCode.HIT_RECORDED,
                affected_generations=(change,),
                result={"statement_id": normalized_id, "hit_count": new_hit_count, "recorded_at": recorded_at},
                completion_state=ReceiptCompletionState.COMPLETED,
                created_at=recorded_at,
            )
            candidate = self.internal_coordinator.build_candidate(repository_candidate, receipt)
            execution = self.internal_coordinator.execute(candidate)
            result = response_mutation_result_from_execution(execution)
            return result

    def finalize_resolution_accounting(
        self,
        statement_ids: tuple[str, ...],
        accepted_statement_id: str,
        request_id: str,
    ) -> dict:
        """Atomically record unique candidacy and an optional accepted hit."""
        if not isinstance(statement_ids, tuple) or not statement_ids:
            raise InvalidRequestError("resolution statement_ids must be a non-empty tuple")
        if not all(isinstance(statement_id, str) and statement_id for statement_id in statement_ids):
            raise InvalidRequestError("resolution statement_ids must contain non-empty strings")
        normalized_ids = tuple(sorted(set(statement_ids)))
        if normalized_ids != statement_ids:
            raise InvalidRequestError("resolution statement_ids must be sorted and unique")
        normalized_accepted = require_text(
            accepted_statement_id,
            "resolution accepted_statement_id",
            MAX_ARTIFACT_ID_BYTES,
            allow_empty=True,
        )
        if normalized_accepted and normalized_accepted not in normalized_ids:
            raise InvalidRequestError("resolution accepted_statement_id must be a candidate")
        payload_signature = canonical_payload_signature(
            {"statement_ids": list(normalized_ids), "accepted_statement_id": normalized_accepted}
        )
        with self.internal_coordinator.mutation():
            lookup = self.internal_lookup(request_id, MutationOperation.FINALIZE_RESOLUTION_ACCOUNTING, payload_signature)
            outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
            if outcome == ReceiptLookupOutcome.REPLAY:
                result = response_mutation_result(
                    receipt=receipt_lookup_receipt(lookup),
                    replayed=True,
                )
                return result
            if outcome != ReceiptLookupOutcome.NEW:
                raise ConflictError(f"resolution accounting request cannot be applied: {request_id}")
            recorded_at = self.receipt_time()
            updated_artifacts = []
            effects = []
            for statement_id in normalized_ids:
                current = self.internal_coordinator.repository.get_artifact(statement_id)
                current_generation = current.get("generation", 0)
                current_statistics = current.get("statistics", {})
                updated = cached_response_artifact_to_dict(current)
                updated["generation"] = current_generation + 1
                statistics = mapping_copy(updated.get("statistics", {}), "statistics")
                statistics["query_count"] = current_statistics.get("query_count", 0) + 1
                if statement_id == normalized_accepted:
                    statistics["hit_count"] = current_statistics.get("hit_count", 0) + 1
                    statistics["last_hit"] = recorded_at
                    statistics["last_hit_available"] = True
                updated["statistics"] = statistics
                artifact = cached_response_artifact_from_dict(updated)
                updated_artifacts.append(artifact)
                effects.append(artifact_generation_change(statement_id, current_generation, artifact.get("generation", 0)))
            repository_candidate = self.internal_coordinator.repository.candidate_with_artifacts(tuple(updated_artifacts))
            receipt = mutation_receipt(
                sequence=self.internal_coordinator.next_receipt_sequence,
                request_id=request_id,
                operation=MutationOperation.FINALIZE_RESOLUTION_ACCOUNTING,
                payload_signature=payload_signature,
                result_code=MutationResultCode.RESOLUTION_ACCOUNTING_RECORDED,
                affected_generations=tuple(effects),
                result={
                    "statement_ids": list(normalized_ids),
                    "accepted_statement_id": normalized_accepted,
                    "recorded_at": recorded_at,
                },
                completion_state=ReceiptCompletionState.COMPLETED,
                created_at=recorded_at,
            )
            candidate = self.internal_coordinator.build_candidate(repository_candidate, receipt)
            execution = self.internal_coordinator.execute(candidate)
            result = response_mutation_result_from_execution(execution)
            return result

    def transition_response(
        self,
        statement_id: str,
        expected_generation: int,
        reason: LifecycleMutationReason,
        caller_id: str,
        request_id: str,
        audit_detail: str,
        *,
        lifecycle_operation: LifecycleOperation,
        mutation_operation: MutationOperation,
        target: LifecycleState,
        result_code: MutationResultCode,
    ) -> dict:
        normalized_statement_id = require_text(statement_id, "lifecycle statement_id", MAX_ARTIFACT_ID_BYTES, allow_empty=False)
        if isinstance(expected_generation, bool) or not isinstance(expected_generation, int) or expected_generation < 1:
            raise InvalidRequestError("expected_generation must be a positive integer")
        if not isinstance(reason, LifecycleMutationReason):
            raise InvalidRequestError("lifecycle reason must be a LifecycleMutationReason")
        normalized_caller_id = require_text(caller_id, "lifecycle caller_id", MAX_CALLER_ID_BYTES, allow_empty=False)
        normalized_detail = require_text(audit_detail, "lifecycle audit_detail", MAX_LIFECYCLE_AUDIT_DETAIL_BYTES, allow_empty=True)
        payload_signature = canonical_payload_signature(
            {
                "statement_id": normalized_statement_id,
                "expected_generation": expected_generation,
                "reason": reason.value,
                "caller_id": normalized_caller_id,
                "audit_detail": normalized_detail,
            }
        )
        with self.internal_coordinator.mutation():
            lookup = self.internal_lookup(request_id, mutation_operation, payload_signature)
            outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
            if outcome == ReceiptLookupOutcome.REPLAY:
                result = response_mutation_result(
                    receipt=receipt_lookup_receipt(lookup),
                    replayed=True,
                )
                return result
            if outcome == ReceiptLookupOutcome.IN_PROGRESS:
                raise ConflictError(f"mutation request is already in progress: {request_id}")
            if outcome == ReceiptLookupOutcome.EXPIRED:
                raise ConflictError(f"mutation request result expired and cannot be reapplied safely: {request_id}")
            if outcome == ReceiptLookupOutcome.CONFLICT:
                raise ConflictError(f"request_id is already associated with a different mutation: {request_id}")

            current = self.internal_coordinator.repository.get_artifact(normalized_statement_id)
            current_generation = current.get("generation", 0)
            if current_generation != expected_generation:
                raise ConflictError(
                    f"artifact generation conflict for {normalized_statement_id}: "
                    f"expected {expected_generation}, current {current_generation}"
                )
            require_lifecycle_transition(current.get("lifecycle", LifecycleState.RETIRED), target, lifecycle_operation)
            occurred_at = self.receipt_time()
            updated = cached_response_artifact_to_dict(current)
            updated["generation"] = current_generation + 1
            updated["lifecycle"] = target.value
            updated_metadata = mapping_copy(updated.get("metadata", {}), "metadata")
            updated_metadata[LIFECYCLE_AUDIT_KEY] = {
                "operation": mutation_operation.value,
                "reason": reason.value,
                "caller_id": normalized_caller_id,
                "request_id": request_id,
                "occurred_at": occurred_at,
                "detail": normalized_detail,
            }
            updated["metadata"] = updated_metadata
            transitioned = cached_response_artifact_from_dict(updated)
            transitioned_id = transitioned.get("statement_id", "")
            transitioned_generation = transitioned.get("generation", 0)
            repository_candidate = self.internal_coordinator.repository.candidate_with_artifact(transitioned)
            result = {
                "statement_id": transitioned_id,
                "before_generation": current_generation,
                "generation": transitioned_generation,
                "lifecycle": transitioned.get("lifecycle", target).value,
                "reason": reason.value,
                "caller_id": normalized_caller_id,
                "audit_detail": normalized_detail,
                "occurred_at": occurred_at,
            }
            mutation_receipt_value = mutation_receipt(
                sequence=self.internal_coordinator.next_receipt_sequence,
                request_id=request_id,
                operation=mutation_operation,
                payload_signature=payload_signature,
                result_code=result_code,
                affected_generations=(
                    artifact_generation_change(
                        transitioned_id,
                        current_generation,
                        transitioned_generation,
                    ),
                ),
                result=result,
                completion_state=ReceiptCompletionState.COMPLETED,
                created_at=occurred_at,
            )
            candidate = self.internal_coordinator.build_candidate(
                repository_candidate,
                mutation_receipt_value,
            )
            execution = self.internal_coordinator.execute(candidate)
            result = response_mutation_result_from_execution(execution)
            return result

    def invalidate_response(
        self,
        statement_id: str,
        expected_generation: int,
        reason: LifecycleMutationReason,
        caller_id: str,
        request_id: str,
        audit_detail: str = "",
    ) -> dict:
        """Invalidate one ACTIVE in-memory artifact with an audit record."""

        result = self.transition_response(
            statement_id,
            expected_generation,
            reason,
            caller_id,
            request_id,
            audit_detail,
            lifecycle_operation=LifecycleOperation.INVALIDATE,
            mutation_operation=MutationOperation.INVALIDATE_RESPONSE,
            target=LifecycleState.INVALIDATED,
            result_code=MutationResultCode.INVALIDATED,
        )
        return result

    def retire_response(
        self,
        statement_id: str,
        expected_generation: int,
        reason: LifecycleMutationReason,
        caller_id: str,
        request_id: str,
        audit_detail: str = "",
    ) -> dict:
        """Retire one ACTIVE in-memory artifact with an audit record."""

        result = self.transition_response(
            statement_id,
            expected_generation,
            reason,
            caller_id,
            request_id,
            audit_detail,
            lifecycle_operation=LifecycleOperation.RETIRE,
            mutation_operation=MutationOperation.RETIRE_RESPONSE,
            target=LifecycleState.RETIRED,
            result_code=MutationResultCode.RETIRED,
        )
        return result

    def supersede_response(
        self,
        expected_statement_id: str,
        expected_generation: int,
        replacement: dict,
        reason: LifecycleMutationReason,
        caller_id: str,
        request_id: str,
        audit_detail: str = "",
    ) -> dict:
        """Atomically supersede one expected ACTIVE artifact with one new artifact."""

        normalized_statement_id = require_text(
            expected_statement_id,
            "supersession expected_statement_id",
            MAX_ARTIFACT_ID_BYTES,
            allow_empty=False,
        )
        if isinstance(expected_generation, bool) or not isinstance(expected_generation, int) or expected_generation < 1:
            raise InvalidRequestError("expected_generation must be a positive integer")
        replacement = validate_base_response_artifact(replacement)
        if replacement.get("statement_id", "") == normalized_statement_id:
            raise InvalidRequestError("supersession replacement must have a new statement_id")
        if not isinstance(reason, LifecycleMutationReason):
            raise InvalidRequestError("supersession reason must be a LifecycleMutationReason")
        normalized_caller_id = require_text(caller_id, "supersession caller_id", MAX_CALLER_ID_BYTES, allow_empty=False)
        normalized_detail = require_text(
            audit_detail,
            "supersession audit_detail",
            MAX_LIFECYCLE_AUDIT_DETAIL_BYTES,
            allow_empty=True,
        )
        payload_signature = canonical_payload_signature(
            {
                "expected_statement_id": normalized_statement_id,
                "expected_generation": expected_generation,
                "replacement": cached_response_artifact_to_dict(replacement),
                "reason": reason.value,
                "caller_id": normalized_caller_id,
                "audit_detail": normalized_detail,
            }
        )
        with self.internal_coordinator.mutation():
            lookup = self.internal_lookup(request_id, MutationOperation.SUPERSEDE_RESPONSE, payload_signature)
            outcome = lookup.get("outcome", ReceiptLookupOutcome.NEW)
            if outcome == ReceiptLookupOutcome.REPLAY:
                result = response_mutation_result(
                    receipt=receipt_lookup_receipt(lookup),
                    replayed=True,
                )
                return result
            if outcome == ReceiptLookupOutcome.IN_PROGRESS:
                raise ConflictError(f"mutation request is already in progress: {request_id}")
            if outcome == ReceiptLookupOutcome.EXPIRED:
                raise ConflictError(f"mutation request result expired and cannot be reapplied safely: {request_id}")
            if outcome == ReceiptLookupOutcome.CONFLICT:
                raise ConflictError(f"request_id is already associated with a different mutation: {request_id}")

            before = self.internal_coordinator.repository.trusted_state()
            current = self.internal_coordinator.repository.get_artifact(normalized_statement_id)
            current_generation = current.get("generation", 0)
            if current_generation != expected_generation:
                raise ConflictError(
                    f"artifact generation conflict for {normalized_statement_id}: "
                    f"expected {expected_generation}, current {current_generation}"
                )
            require_lifecycle_transition(
                current.get("lifecycle", LifecycleState.RETIRED),
                LifecycleState.SUPERSEDED,
                LifecycleOperation.SUPERSEDE,
            )
            before_artifacts = before.get("artifacts", {})
            if replacement.get("statement_id", "") in before_artifacts:
                raise ConflictError(f"artifact statement_id already exists: {replacement.get('statement_id', '')}")
            conflicting_owners = set(response_collision_owner_ids(replacement, self.internal_coordinator))
            conflicting_owners.discard(normalized_statement_id)
            if conflicting_owners:
                named = ", ".join(sorted(conflicting_owners))
                raise ConflictError(f"replacement retrieval key collision with existing statement IDs: {named}")

            plan = self.internal_coordinator.repository.plan_admission(
                replacement,
                self.internal_admission_policy,
                protected_ids=(normalized_statement_id,),
            )
            admission_outcome = plan.get("outcome", AdmissionOutcome.REJECTED_CAPACITY)
            evicted_statement_ids = plan.get("evicted_statement_ids", ())
            lineage_evicted = normalized_statement_id in evicted_statement_ids
            if admission_outcome == AdmissionOutcome.REJECTED_CAPACITY or lineage_evicted:
                result = {
                    "expected_statement_id": normalized_statement_id,
                    "expected_generation": expected_generation,
                    "replacement_statement_id": replacement.get("statement_id", ""),
                    "admission_outcome": AdmissionOutcome.REJECTED_CAPACITY.value,
                    "evicted_statement_ids": [],
                }
                rejected_receipt = mutation_receipt(
                    sequence=self.internal_coordinator.next_receipt_sequence,
                    request_id=request_id,
                    operation=MutationOperation.SUPERSEDE_RESPONSE,
                    payload_signature=payload_signature,
                    result_code=MutationResultCode.REJECTED_CAPACITY,
                    affected_generations=(),
                    result=result,
                    completion_state=ReceiptCompletionState.COMPLETED,
                    created_at=self.receipt_time(),
                )
                candidate = self.internal_coordinator.build_candidate(before, rejected_receipt)
                execution = self.internal_coordinator.execute(candidate)
                result = response_mutation_result_from_execution(execution)
                return result

            occurred_at = self.receipt_time()
            updated_current = cached_response_artifact_to_dict(current)
            updated_current["generation"] = current_generation + 1
            updated_current["lifecycle"] = LifecycleState.SUPERSEDED.value
            updated_current["superseded_by"] = replacement.get("statement_id", "")
            updated_metadata = mapping_copy(updated_current.get("metadata", {}), "metadata")
            updated_metadata[LIFECYCLE_AUDIT_KEY] = {
                "operation": MutationOperation.SUPERSEDE_RESPONSE.value,
                "reason": reason.value,
                "caller_id": normalized_caller_id,
                "request_id": request_id,
                "occurred_at": occurred_at,
                "detail": normalized_detail,
                "replacement_statement_id": replacement.get("statement_id", ""),
            }
            updated_current["metadata"] = updated_metadata
            superseded = cached_response_artifact_from_dict(updated_current)
            superseded_id = superseded.get("statement_id", "")
            superseded_generation = superseded.get("generation", 0)
            repository_candidate = repository_state_with_artifact_updates(plan.get("candidate", {}), (superseded,))
            # Evicted IDs come from the live state the plan was built from.
            removed = tuple(
                artifact_generation_change(statement_id, before_artifacts.get(statement_id, {}).get("generation", 0), 0)
                for statement_id in evicted_statement_ids
            )
            affected_generations = normalize_artifact_generation_changes(
                (
                    *removed,
                    artifact_generation_change(
                        superseded_id,
                        current_generation,
                        superseded_generation,
                    ),
                    artifact_generation_change(replacement.get("statement_id", ""), 0, replacement.get("generation", 0)),
                )
            )
            result = {
                "superseded_statement_id": superseded_id,
                "superseded_generation": superseded_generation,
                "replacement_statement_id": replacement.get("statement_id", ""),
                "replacement_generation": replacement.get("generation", 0),
                "admission_outcome": admission_outcome.value,
                "evicted_statement_ids": list(evicted_statement_ids),
                "reason": reason.value,
                "caller_id": normalized_caller_id,
                "audit_detail": normalized_detail,
                "occurred_at": occurred_at,
            }
            mutation_receipt_value = mutation_receipt(
                sequence=self.internal_coordinator.next_receipt_sequence,
                request_id=request_id,
                operation=MutationOperation.SUPERSEDE_RESPONSE,
                payload_signature=payload_signature,
                result_code=MutationResultCode.SUPERSEDED,
                affected_generations=affected_generations,
                result=result,
                completion_state=ReceiptCompletionState.COMPLETED,
                created_at=occurred_at,
            )
            candidate = self.internal_coordinator.build_candidate(
                repository_candidate,
                mutation_receipt_value,
            )
            execution = self.internal_coordinator.execute(candidate)
            result = response_mutation_result_from_execution(execution)
            return result
