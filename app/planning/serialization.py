from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.core.resource_contract import RESOURCE_CONTRACT_VERSION, ExecutionResourceContract
from app.planning.facts import AudioFacts, HardwareFacts
from app.planning.hashing import hash_mapping
from app.planning.intent import TranscriptionIntent
from app.planning.plans import (
    CpuFastPathPlan,
    DecodingPlan,
    EnrichmentPlan,
    ModelPlan,
    PersistencePlan,
    PreparationPlan,
    RepairPlan,
    ResolvedExecutionPlan,
    ResourceAdmissionPlan,
    SegmentationPlan,
)
from app.segmentation.contracts import SegmentationOwner


class ExecutionPlanIntegrityError(ValueError):
    """Raised when serialized plan content does not match its stored hash."""


def execution_plan_to_dict(plan: ResolvedExecutionPlan) -> dict[str, Any]:
    return plan.to_dict()


def execution_plan_from_dict(
    payload: Mapping[str, Any], *, verify_hash: bool = True
) -> ResolvedExecutionPlan:
    hardware_payload = dict(payload["hardware_facts"])
    hardware_payload["supported_compute_types"] = tuple(
        (str(item[0]), tuple(str(value) for value in item[1]))
        for item in hardware_payload.get("supported_compute_types", ())
    )
    hardware_payload["available_models"] = tuple(hardware_payload.get("available_models", ()))

    audio_payload = dict(payload["audio_facts"])
    audio_payload["probe_warnings"] = tuple(audio_payload.get("probe_warnings", ()))

    persistence_payload = dict(payload["persistence"])
    persistence_payload["export_formats"] = tuple(persistence_payload.get("export_formats", ()))

    segmentation_payload = dict(payload["segmentation"])
    segmentation_payload["owner"] = SegmentationOwner(segmentation_payload["owner"])
    segmentation_payload["fallback_owner"] = SegmentationOwner(
        segmentation_payload.get("fallback_owner", segmentation_payload["owner"])
    )

    resource_payload = payload.get("resource_admission")
    if isinstance(resource_payload, Mapping):
        normalized_resource = dict(resource_payload)
        normalized_resource["reasons"] = tuple(
            str(item) for item in normalized_resource.get("reasons", ())
        )
        resource_admission = ResourceAdmissionPlan(**normalized_resource)
    else:
        resource_admission = None

    cpu_fast_payload = payload.get("cpu_fast_path")
    cpu_fast_path = (
        CpuFastPathPlan(**dict(cpu_fast_payload))
        if isinstance(cpu_fast_payload, Mapping)
        else None
    )
    contract_payload = payload.get("resource_contract")
    resource_contract = None
    if contract_payload is not None:
        if not isinstance(contract_payload, Mapping):
            raise ExecutionPlanIntegrityError("Resource contract must be an object.")
        contract_values = dict(contract_payload)
        if contract_values.pop("version", None) != RESOURCE_CONTRACT_VERSION:
            raise ExecutionPlanIntegrityError("Unsupported resource contract version.")
        resource_contract = ExecutionResourceContract(**contract_values)
    if str(payload["plan_version"]) == "7" and resource_contract is None:
        raise ExecutionPlanIntegrityError("Version 7 execution plans require a resource contract.")

    plan = ResolvedExecutionPlan(
        plan_version=str(payload["plan_version"]),
        planner_version=str(payload["planner_version"]),
        input_fingerprint=str(payload["input_fingerprint"]),
        audio_facts=AudioFacts(**audio_payload),
        hardware_facts=HardwareFacts(**hardware_payload),
        intent=TranscriptionIntent(**dict(payload["intent"])),
        model=ModelPlan(**dict(payload["model"])),
        preparation=PreparationPlan(**dict(payload["preparation"])),
        segmentation=SegmentationPlan(**segmentation_payload),
        decoding=DecodingPlan(**dict(payload["decoding"])),
        repair=RepairPlan(**dict(payload["repair"])),
        enrichment=EnrichmentPlan(**dict(payload["enrichment"])),
        persistence=PersistencePlan(**persistence_payload),
        decision_reasons=tuple(str(item) for item in payload.get("decision_reasons", ())),
        warnings=tuple(str(item) for item in payload.get("warnings", ())),
        cpu_fast_path=cpu_fast_path,
        resource_admission=resource_admission,
        resource_contract=resource_contract,
        plan_hash=str(payload.get("plan_hash", "")),
    )
    if verify_hash:
        expected = hash_mapping(plan.with_hash("").without_hash())
        if cpu_fast_payload is None and plan.plan_hash != expected:
            # Read-only compatibility for v4 plans. New runs always write v5 and
            # therefore never resume across a feature-plan schema boundary.
            legacy_payload = dict(payload)
            legacy_payload.pop("plan_hash", None)
            expected = hash_mapping(legacy_payload)
        if not plan.plan_hash or plan.plan_hash != expected:
            raise ExecutionPlanIntegrityError(
                f"Execution plan hash mismatch: stored={plan.plan_hash or '<missing>'}, expected={expected}"
            )
    return plan
