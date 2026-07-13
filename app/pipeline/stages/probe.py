from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.media.file_utils import detect_media_kind
from app.media.probe import analyze_audio_quality, get_media_duration_seconds
from app.pipeline.context import PipelineContext
from app.pipeline.errors import StageValidationError
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import ProbeArtifact


@dataclass(frozen=True, slots=True)
class ProbeInput:
    input_path: Path
    input_fingerprint: str
    output_directory: Path


class ProbeStage(JsonPipelineStage[ProbeInput, ProbeArtifact]):
    stage_id = "probe"
    stage_version = "2"
    stage_label = "Inspecting input media"
    dependencies = ()

    def fingerprint_payload(self, context: PipelineContext, stage_input: ProbeInput) -> Any:
        return {
            "input_fingerprint": stage_input.input_fingerprint,
            "output_directory": str(stage_input.output_directory.resolve()),
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(self, context: PipelineContext, stage_input: ProbeInput) -> ProbeArtifact:
        context.emit(self.stage_id, "Inspecting media duration and type with FFprobe.")
        duration = get_media_duration_seconds(stage_input.input_path)
        media_kind = detect_media_kind(stage_input.input_path)
        context.emit(self.stage_id, "Analyzing audio quality and speech risk.")
        quality = analyze_audio_quality(stage_input.input_path, duration)
        return ProbeArtifact(
            media_kind=media_kind,
            duration_seconds=duration,
            audio_quality=quality.to_dict(),
            output_directory=str(stage_input.output_directory),
        )

    def validate(self, value: ProbeArtifact) -> None:
        if value.duration_seconds <= 0:
            raise StageValidationError("Probe produced a non-positive media duration.")
        if not value.media_kind:
            raise StageValidationError("Probe did not resolve the media kind.")
        if float(value.audio_quality.get("duration_seconds", 0.0) or 0.0) <= 0:
            raise StageValidationError("Probe audio-quality report has no valid duration.")

    def encode(self, value: ProbeArtifact) -> dict[str, Any]:
        return {
            "media_kind": value.media_kind,
            "duration_seconds": value.duration_seconds,
            "audio_quality": value.audio_quality,
            "output_directory": value.output_directory,
        }

    def decode(self, payload: dict[str, Any]) -> ProbeArtifact:
        return ProbeArtifact(
            media_kind=str(payload["media_kind"]),
            duration_seconds=float(payload["duration_seconds"]),
            audio_quality=dict(payload.get("audio_quality", {})),
            output_directory=str(payload["output_directory"]),
        )
