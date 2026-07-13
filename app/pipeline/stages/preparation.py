from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.pipeline.context import PipelineContext
from app.pipeline.errors import StageValidationError
from app.pipeline.fingerprints import hash_file
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import PreparedAudioArtifact


@dataclass(frozen=True, slots=True)
class PreparationInput:
    input_path: Path
    input_fingerprint: str
    preparation_plan: dict[str, Any]
    implementation_identity: str


class PreparationStage(JsonPipelineStage[PreparationInput, PreparedAudioArtifact]):
    stage_id = "preparation"
    stage_version = "2"
    stage_label = "Preparing transcription audio"
    dependencies = ("planning",)

    def __init__(self, preparer: Callable[[], PreparedAudioArtifact]) -> None:
        self._preparer = preparer

    def fingerprint_payload(self, context: PipelineContext, stage_input: PreparationInput) -> Any:
        return {
            "input_fingerprint": stage_input.input_fingerprint,
            "preparation_plan": stage_input.preparation_plan,
            "implementation_identity": stage_input.implementation_identity,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(
        self,
        context: PipelineContext,
        stage_input: PreparationInput,
    ) -> PreparedAudioArtifact:
        return self._preparer()

    def validate(self, value: PreparedAudioArtifact) -> None:
        path = value.resolved_path
        if not path.is_file():
            raise StageValidationError(f"Prepared audio artifact is missing: {path}")
        if hash_file(path) != value.sha256:
            raise StageValidationError(f"Prepared audio hash differs from the stage artifact: {path}")
        if value.duration_seconds <= 0:
            raise StageValidationError("Prepared audio duration must be positive.")
        if value.sample_rate <= 0:
            raise StageValidationError("Prepared audio sample rate must be positive.")

    def encode(self, value: PreparedAudioArtifact) -> dict[str, Any]:
        return {
            "source_path": value.source_path,
            "path": value.path,
            "sha256": value.sha256,
            "duration_seconds": value.duration_seconds,
            "sample_rate": value.sample_rate,
            "channels": value.channels,
            "report": value.report,
        }

    def decode(self, payload: dict[str, Any]) -> PreparedAudioArtifact:
        return PreparedAudioArtifact(
            source_path=str(payload["source_path"]),
            path=str(payload["path"]),
            sha256=str(payload["sha256"]),
            duration_seconds=float(payload["duration_seconds"]),
            sample_rate=int(payload["sample_rate"]),
            channels=None if payload.get("channels") is None else int(payload["channels"]),
            report=None if payload.get("report") is None else dict(payload["report"]),
        )
