from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.core.models import TranscriptSegment
from app.pipeline.context import PipelineContext
from app.pipeline.serialization import segments_from_payload, segments_to_payload
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import DiarizationArtifact
from app.pipeline.validation import validate_segments


@dataclass(frozen=True, slots=True)
class DiarizationInput:
    segments: tuple[TranscriptSegment, ...]
    source_audio_fingerprint: str
    enabled: bool
    min_speakers: int | None
    max_speakers: int | None
    token_available: bool
    implementation_identity: str


class DiarizationStage(JsonPipelineStage[DiarizationInput, DiarizationArtifact]):
    stage_id = "diarization"
    stage_version = "2"
    stage_label = "Assigning speakers"
    dependencies = ("repair",)

    def __init__(self, runner: Callable[[], DiarizationArtifact]) -> None:
        self._runner = runner

    def fingerprint_payload(self, context: PipelineContext, stage_input: DiarizationInput) -> Any:
        return {
            "segments": [segment.to_dict() for segment in stage_input.segments],
            "source_audio_fingerprint": stage_input.source_audio_fingerprint,
            "enabled": stage_input.enabled,
            "min_speakers": stage_input.min_speakers,
            "max_speakers": stage_input.max_speakers,
            "token_available": stage_input.token_available,
            "implementation_identity": stage_input.implementation_identity,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(self, context: PipelineContext, stage_input: DiarizationInput) -> DiarizationArtifact:
        return self._runner()

    def validate(self, value: DiarizationArtifact) -> None:
        validate_segments(value.segments)
        status = str(value.report.get("status", ""))
        if status not in {"disabled", "done", "failed"}:
            raise ValueError(f"Unsupported diarization status: {status}")

    def encode(self, value: DiarizationArtifact) -> dict[str, Any]:
        return {"segments": segments_to_payload(value.segments), "report": value.report}

    def decode(self, payload: dict[str, Any]) -> DiarizationArtifact:
        return DiarizationArtifact(
            segments=segments_from_payload(list(payload.get("segments", []))),
            report=dict(payload.get("report", {})),
        )


class DiarizationExecutor:
    """Run optional diarization without leaking policy into the stage runtime."""

    def __init__(self, transcriber: Any) -> None:
        self.transcriber = transcriber

    def run(self, *, source_audio, segments: list[TranscriptSegment]) -> DiarizationArtifact:
        import time

        from app.core.exceptions import OptionalFeatureError
        from app.core.resource_manager import heavy_allocation_guard
        from app.diarization.pyannote_diarizer import PyannoteDiarizer
        from app.diarization.speaker_assignment import assign_speakers
        from app.pipeline.serialization import clone_segments

        transcriber = self.transcriber
        transcriber._ensure_plan_ready()
        assert transcriber.execution_plan is not None
        assert transcriber.runtime is not None
        source_segments = clone_segments(segments)
        if not transcriber.execution_plan.enrichment.diarization:
            return DiarizationArtifact(
                segments=source_segments,
                report={"enabled": False, "status": "disabled", "processing_seconds": 0.0},
            )

        started = time.perf_counter()
        transcriber._emit_event("diarization", "Starting speaker diarization with pyannote.")
        try:
            kwargs = {}
            contract = transcriber.execution_plan.resource_contract
            if contract is not None and contract.mode != "off":
                kwargs["allocation_check"] = lambda: transcriber._assess_enrichment_resources(
                    source_audio, "diarization"
                )
            with heavy_allocation_guard(transcriber.logger, reason="diarization stage"):
                diarizer = PyannoteDiarizer(
                    transcriber.config.hf_token,
                    logger=transcriber.logger,
                    device=transcriber.runtime.device,
                    **kwargs,
                )
                turns = diarizer.diarize(
                    source_audio,
                    min_speakers=transcriber.execution_plan.enrichment.min_speakers,
                    max_speakers=transcriber.execution_plan.enrichment.max_speakers,
                )
            assigned = assign_speakers(source_segments, turns)
            assigned = transcriber._postprocess_segments(
                assigned,
                split_sentences=False,
                refine=True,
                respect_speaker=True,
            )
            assigned_segments = sum(1 for segment in assigned if segment.speaker)
            speakers = sorted({turn.speaker for turn in turns})
            elapsed = time.perf_counter() - started
            report = {
                "enabled": True,
                "status": "done",
                "turn_count": len(turns),
                "speaker_count": len(speakers),
                "speakers": speakers,
                "assigned_segments": assigned_segments,
                "processing_seconds": round(elapsed, 4),
            }
            transcriber._emit_event(
                "diarization",
                f"Diarization completed: speakers={len(speakers)}, turns={len(turns)}, "
                f"assigned_segments={assigned_segments}.",
            )
            transcriber.logger.info(
                "Diarization completed: speakers=%d turns=%d assigned_segments=%d",
                len(speakers),
                len(turns),
                assigned_segments,
            )
            return DiarizationArtifact(segments=assigned, report=report)
        except OptionalFeatureError as exc:
            message = str(exc)
            elapsed = time.perf_counter() - started
            first_line = message.splitlines()[0] if message else "unknown diarization error"
            transcriber._emit_event("diarization", f"Diarization skipped: {first_line}")
            transcriber.logger.warning("Diarization skipped: %s", first_line)
            return DiarizationArtifact(
                segments=source_segments,
                report={
                    "enabled": True,
                    "status": "failed",
                    "error": message,
                    "turn_count": 0,
                    "speaker_count": 0,
                    "speakers": [],
                    "assigned_segments": 0,
                    "processing_seconds": round(elapsed, 4),
                },
            )
