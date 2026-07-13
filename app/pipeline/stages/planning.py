from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.pipeline.context import PipelineContext
from app.pipeline.errors import StageValidationError
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import PlanningArtifact


@dataclass(frozen=True, slots=True)
class PlanningInput:
    input_fingerprint: str
    audio_quality: dict[str, Any]
    requested_profile: str
    implementation_identity: str


class PlanningStage(JsonPipelineStage[PlanningInput, PlanningArtifact]):
    stage_id = "planning"
    stage_version = "2"
    stage_label = "Resolving immutable execution plan"
    dependencies = ("probe",)
    cacheable = False

    def __init__(self, resolver: Callable[[], PlanningArtifact]) -> None:
        self._resolver = resolver

    def fingerprint_payload(self, context: PipelineContext, stage_input: PlanningInput) -> Any:
        return {
            "input_fingerprint": stage_input.input_fingerprint,
            "audio_quality": stage_input.audio_quality,
            "requested_profile": stage_input.requested_profile,
            "implementation_identity": stage_input.implementation_identity,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(self, context: PipelineContext, stage_input: PlanningInput) -> PlanningArtifact:
        return self._resolver()

    def validate(self, value: PlanningArtifact) -> None:
        if not value.plan_hash or len(value.plan_hash) != 64:
            raise StageValidationError("Planning stage produced an invalid plan hash.")
        if value.plan_payload.get("plan_hash") != value.plan_hash:
            raise StageValidationError("Planning artifact and serialized plan hashes differ.")
        if not value.selected_profile:
            raise StageValidationError("Planning stage did not select a profile.")

    def encode(self, value: PlanningArtifact) -> dict[str, Any]:
        return {
            "plan_payload": value.plan_payload,
            "plan_hash": value.plan_hash,
            "plan_version": value.plan_version,
            "planner_version": value.planner_version,
            "selected_profile": value.selected_profile,
        }

    def decode(self, payload: dict[str, Any]) -> PlanningArtifact:
        return PlanningArtifact(
            plan_payload=dict(payload.get("plan_payload", {})),
            plan_hash=str(payload["plan_hash"]),
            plan_version=str(payload["plan_version"]),
            planner_version=str(payload["planner_version"]),
            selected_profile=str(payload["selected_profile"]),
        )
