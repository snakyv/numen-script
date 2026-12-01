from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.core.models import TranscriptSegment
from app.pipeline.context import PipelineContext
from app.pipeline.serialization import segments_from_payload, segments_to_payload
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import AlignmentArtifact
from app.pipeline.validation import validate_segments


@dataclass(frozen=True, slots=True)
class AlignmentInput:
    segments: tuple[TranscriptSegment, ...]
    source_audio_fingerprint: str
    enabled: bool
    language: str | None
    device: str
    implementation_identity: str


class AlignmentStage(JsonPipelineStage[AlignmentInput, AlignmentArtifact]):
    stage_id = "alignment"
    stage_version = "2"
    stage_label = "Aligning words"
    dependencies = ("diarization",)

    def __init__(self, runner: Callable[[], AlignmentArtifact]) -> None:
        self._runner = runner

    def fingerprint_payload(self, context: PipelineContext, stage_input: AlignmentInput) -> Any:
        return {
            "segments": [segment.to_dict() for segment in stage_input.segments],
            "source_audio_fingerprint": stage_input.source_audio_fingerprint,
            "enabled": stage_input.enabled,
            "language": stage_input.language,
            "device": stage_input.device,
            "implementation_identity": stage_input.implementation_identity,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(self, context: PipelineContext, stage_input: AlignmentInput) -> AlignmentArtifact:
        return self._runner()

    def validate(self, value: AlignmentArtifact) -> None:
        validate_segments(value.segments)
        status = str(value.report.get("status", ""))
        if status not in {"disabled", "done", "failed", "partial"}:
            raise ValueError(f"Unsupported alignment status: {status}")

    def encode(self, value: AlignmentArtifact) -> dict[str, Any]:
        return {"segments": segments_to_payload(value.segments), "report": value.report}

    def decode(self, payload: dict[str, Any]) -> AlignmentArtifact:
        return AlignmentArtifact(
            segments=segments_from_payload(list(payload.get("segments", []))),
            report=dict(payload.get("report", {})),
        )


class AlignmentExecutor:
    """Run optional WhisperX alignment as an independently cacheable stage."""

    def __init__(self, transcriber: Any) -> None:
        self.transcriber = transcriber

    def run(
        self,
        *,
        source_audio,
        segments: list[TranscriptSegment],
        language: str | None,
    ) -> AlignmentArtifact:
        import time

        from app.alignment.whisperx_aligner import WhisperXAligner, WhisperXAlignmentReport
        from app.core.exceptions import OptionalFeatureError
        from app.pipeline.serialization import clone_segments

        transcriber = self.transcriber
        transcriber._ensure_plan_ready()
        assert transcriber.execution_plan is not None
        assert transcriber.runtime is not None
        source_segments = clone_segments(segments)
        if not transcriber.execution_plan.enrichment.whisperx_alignment:
            return AlignmentArtifact(
                segments=source_segments,
                report={"enabled": False, "status": "disabled", "processing_seconds": 0.0},
            )

        started = time.perf_counter()
        transcriber._emit_event("alignment", "Starting WhisperX word alignment.")
        try:
            kwargs = {}
            contract = transcriber.execution_plan.resource_contract
            if contract is not None and contract.mode != "off":
                kwargs["allocation_check"] = lambda: transcriber._assess_enrichment_resources(
                    source_audio, "alignment"
                )
                kwargs["strict_resource_admission"] = contract.enforced
            aligner = WhisperXAligner(
                device=transcriber.runtime.device, logger=transcriber.logger, **kwargs
            )
            aligned, report_obj = aligner.align(
                source_audio,
                source_segments,
                language
                or (None if transcriber.runtime.language == "auto" else transcriber.runtime.language)
                or transcriber.runtime.language,
            )
            report = report_obj.to_dict()
            report["processing_seconds"] = round(time.perf_counter() - started, 4)
            transcriber._emit_event(
                "alignment",
                f"WhisperX alignment {report.get('status')}: "
                f"words={report.get('aligned_words', 0)}.",
            )
            return AlignmentArtifact(segments=aligned, report=report)
        except OptionalFeatureError as exc:
            report = WhisperXAlignmentReport(
                enabled=True,
                status="failed",
                error=str(exc),
                processing_seconds=time.perf_counter() - started,
            ).to_dict()
            transcriber._emit_event(
                "alignment",
                f"WhisperX alignment skipped: "
                f"{str(exc).splitlines()[0] if str(exc) else 'unknown error'}",
            )
            return AlignmentArtifact(segments=source_segments, report=report)
