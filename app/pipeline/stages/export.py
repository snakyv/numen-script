from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.pipeline.context import PipelineContext
from app.pipeline.errors import StageValidationError
from app.pipeline.fingerprints import hash_file
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import ExportArtifact


@dataclass(frozen=True, slots=True)
class ExportInput:
    result_payload: dict[str, Any]
    output_directory: str
    implementation_identity: str


class ExportStage(JsonPipelineStage[ExportInput, ExportArtifact]):
    stage_id = "export"
    stage_version = "3"
    stage_label = "Exporting transcript files"
    dependencies = ("postprocessing",)

    def __init__(self, exporter: Callable[[], ExportArtifact]) -> None:
        self._exporter = exporter

    def fingerprint_payload(self, context: PipelineContext, stage_input: ExportInput) -> Any:
        return {
            "result_payload": stage_input.result_payload,
            "output_directory": stage_input.output_directory,
            "implementation_identity": stage_input.implementation_identity,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(self, context: PipelineContext, stage_input: ExportInput) -> ExportArtifact:
        return self._exporter()

    def validate(self, value: ExportArtifact) -> None:
        if not value.files:
            raise StageValidationError("Export stage did not publish any files.")
        for key, raw_path in value.files.items():
            path = Path(raw_path)
            if not path.is_file():
                raise StageValidationError(f"Exported file is missing: {key} -> {path}")
            expected_hash = value.file_hashes.get(key)
            if not expected_hash or hash_file(path) != expected_hash:
                raise StageValidationError(f"Exported file hash is invalid: {key} -> {path}")

    def encode(self, value: ExportArtifact) -> dict[str, Any]:
        return {"files": value.files, "file_hashes": value.file_hashes}

    def decode(self, payload: dict[str, Any]) -> ExportArtifact:
        return ExportArtifact(
            files={str(key): str(value) for key, value in dict(payload.get("files", {})).items()},
            file_hashes={
                str(key): str(value) for key, value in dict(payload.get("file_hashes", {})).items()
            },
        )
