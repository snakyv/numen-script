from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.pipeline.context import PipelineContext
from app.pipeline.errors import StageValidationError
from app.pipeline.fingerprints import hash_value
from app.pipeline.serialization import (
    audio_chunk_from_payload,
    segmentation_report_from_payload,
    speech_window_plan_from_payload,
)
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import SegmentationArtifact
from app.segmentation import SegmentationOwner


def _fixed_chunk_parameters(segmentation: Any, cpu_fast: Any | None) -> tuple[int, int]:
    """Bound fixed/internal-VAD fallback chunks for an admitted CPU plan."""

    chunk_seconds = int(segmentation.target_chunk_seconds)
    if cpu_fast is not None and cpu_fast.enabled:
        chunk_seconds = max(
            15,
            min(
                chunk_seconds,
                int(round(cpu_fast.superchunk_target_seconds)),
            ),
        )
    overlap_seconds = min(
        int(segmentation.overlap_seconds),
        max(0, chunk_seconds - 1),
    )
    return chunk_seconds, overlap_seconds


@dataclass(frozen=True, slots=True)
class SegmentationInput:
    prepared_audio_fingerprint: str
    duration_seconds: float
    segmentation_plan: dict[str, Any]
    selected_profile: str
    implementation_identity: str


class SegmentationStage(JsonPipelineStage[SegmentationInput, SegmentationArtifact]):
    stage_id = "segmentation"
    stage_version = "4"
    stage_label = "Detecting speech and building chunk plan"
    dependencies = ("preparation",)

    def __init__(self, segmenter: Callable[[], SegmentationArtifact]) -> None:
        self._segmenter = segmenter

    def fingerprint_payload(self, context: PipelineContext, stage_input: SegmentationInput) -> Any:
        return {
            "prepared_audio_fingerprint": stage_input.prepared_audio_fingerprint,
            "duration_seconds": stage_input.duration_seconds,
            "segmentation_plan": stage_input.segmentation_plan,
            "selected_profile": stage_input.selected_profile,
            "implementation_identity": stage_input.implementation_identity,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(
        self,
        context: PipelineContext,
        stage_input: SegmentationInput,
    ) -> SegmentationArtifact:
        return self._segmenter()

    def validate(self, value: SegmentationArtifact) -> None:
        speech_plan = speech_window_plan_from_payload(value.speech_window_plan)
        chunks = [audio_chunk_from_payload(item) for item in value.chunks]
        report = segmentation_report_from_payload(value.report)
        if value.speech_window_plan_hash != hash_value(
            {"speech_window_plan": value.speech_window_plan}
        ):
            raise StageValidationError("Speech-window plan hash is invalid.")
        if value.chunk_plan_hash != hash_value({"chunks": list(value.chunks)}):
            raise StageValidationError("Chunk plan hash is invalid.")
        if report.speech_window_plan_hash != value.speech_window_plan_hash:
            raise StageValidationError("Segmentation report references another speech-window plan.")
        if report.chunk_plan_hash != value.chunk_plan_hash:
            raise StageValidationError("Segmentation report references another chunk plan.")
        if report.chunk_count != len(chunks):
            raise StageValidationError("Segmentation report chunk count is inconsistent.")
        if report.effective_owner.value != value.effective_owner:
            raise StageValidationError("Segmentation report owner differs from the artifact owner.")
        if (
            SegmentationOwner(value.effective_owner) is SegmentationOwner.EXTERNAL_VAD
            and (not speech_plan.enabled or not speech_plan.windows)
        ):
            raise StageValidationError("External VAD owner requires speech windows.")
        for chunk in chunks:
            if chunk.segmentation_owner.value != value.effective_owner:
                raise StageValidationError("Chunk segmentation owner differs from the stage owner.")

    def encode(self, value: SegmentationArtifact) -> dict[str, Any]:
        return {
            "planned_owner": value.planned_owner,
            "effective_owner": value.effective_owner,
            "speech_window_plan_hash": value.speech_window_plan_hash,
            "chunk_plan_hash": value.chunk_plan_hash,
            "speech_window_plan": value.speech_window_plan,
            "chunks": list(value.chunks),
            "report": value.report,
            "timings": value.timings,
            "fallback_used": value.fallback_used,
            "fallback_reason": value.fallback_reason,
            "warnings": list(value.warnings),
        }

    def decode(self, payload: dict[str, Any]) -> SegmentationArtifact:
        return SegmentationArtifact(
            planned_owner=str(payload["planned_owner"]),
            effective_owner=str(payload["effective_owner"]),
            speech_window_plan_hash=str(payload["speech_window_plan_hash"]),
            chunk_plan_hash=str(payload["chunk_plan_hash"]),
            speech_window_plan=dict(payload.get("speech_window_plan", {})),
            chunks=tuple(dict(item) for item in payload.get("chunks", [])),
            report=dict(payload.get("report", {})),
            timings={
                str(key): float(value)
                for key, value in dict(payload.get("timings", {})).items()
            },
            fallback_used=bool(payload.get("fallback_used", False)),
            fallback_reason=(
                None if payload.get("fallback_reason") is None else str(payload["fallback_reason"])
            ),
            warnings=tuple(str(value) for value in payload.get("warnings", [])),
        )


class SegmentationExecutor:
    """Build the exclusive-owner speech and chunk plans for one run."""

    def __init__(self, transcriber: Any) -> None:
        self.transcriber = transcriber

    def run(
        self,
        *,
        source_audio,
        transcription_duration: float,
    ) -> SegmentationArtifact:
        import time

        from app.media.audio_source import Pcm16AudioSource
        from app.media.chunker import build_chunk_plan, build_smart_chunk_plan
        from app.planning.hashing import hash_mapping
        from app.segmentation import SegmentationReport, resolve_segmentation_owner
        from app.vad.speech_windows import detect_speech_window_plan

        transcriber = self.transcriber
        transcriber._ensure_plan_ready()
        assert transcriber.execution_plan is not None
        assert transcriber.runtime is not None
        segmentation = transcriber.execution_plan.segmentation
        planned_owner = segmentation.owner
        segmentation_warnings: list[str] = []

        vad_started = time.perf_counter()
        contract = getattr(transcriber.execution_plan, "resource_contract", None)
        audio_source = None
        if contract is not None and contract.enforced and planned_owner is SegmentationOwner.EXTERNAL_VAD:
            audio_source = Pcm16AudioSource(
                source_audio, max_slice_samples=contract.max_audio_slice_samples,
            )
        resource_assessor = getattr(transcriber, "_assess_resources", None)
        if callable(resource_assessor) and planned_owner is SegmentationOwner.EXTERNAL_VAD:
            waveform_bytes = (
                min(contract.max_audio_slice_samples, 512 * 256) * 12
                if audio_source is not None
                else int(transcription_duration * transcriber.execution_plan.preparation.target_sample_rate * 6)
            )
            resource_assessor("segmentation", incremental_ram_bytes=128 * 1024**2 + waveform_bytes)
        if planned_owner is SegmentationOwner.EXTERNAL_VAD:
            transcriber._emit_event("vad", "Starting exclusive external VAD speech-window detection.")
        else:
            transcriber._emit_event("vad", f"External VAD skipped; owner={planned_owner.value}.")
        bounded_kwargs = (
            {
                "audio_source": audio_source,
                "check_active": lambda: transcriber._check_active("streaming_vad_batch"),
            }
            if audio_source is not None
            else {}
        )
        speech_plan = detect_speech_window_plan(
            source_audio,
            transcriber.runtime,
            transcriber.execution_plan.preparation.target_sample_rate,
            total_duration_seconds=transcription_duration,
            enabled=planned_owner is SegmentationOwner.EXTERNAL_VAD,
            **bounded_kwargs,
        )
        vad_seconds = time.perf_counter() - vad_started

        ownership = resolve_segmentation_owner(
            planned_owner=planned_owner,
            fallback_owner=segmentation.fallback_owner,
            speech_plan=speech_plan,
        )
        effective_owner = ownership.effective_owner
        fallback_used = ownership.fallback_used
        fallback_reason = ownership.fallback_reason
        if fallback_used:
            segmentation_warnings.append(
                "External VAD could not provide usable speech windows; "
                "internal ASR VAD owns fallback chunks."
            )
            transcriber._record_deviation(
                stage="segmentation",
                reason=fallback_reason or "external_vad_failed",
                original_value=planned_owner.value,
                effective_value=effective_owner.value,
            )

        chunking_started = time.perf_counter()
        is_realtime_profile = transcriber.execution_plan.model.selected_profile == "realtime_quality"
        cpu_fast = transcriber.execution_plan.cpu_fast_path
        cpu_superchunks_enabled = bool(cpu_fast is not None and cpu_fast.enabled)
        chunking_mode = (
            "cpu_superchunk"
            if effective_owner is SegmentationOwner.EXTERNAL_VAD and cpu_superchunks_enabled
            else "vad_compact"
            if (
                effective_owner is SegmentationOwner.EXTERNAL_VAD
                and is_realtime_profile
                and segmentation.compact_chunking_enabled
            )
            else "vad"
        )
        max_speech_window_seconds = (
            min(
                float(cpu_fast.superchunk_max_seconds),
                float(cpu_fast.superchunk_target_seconds) * 1.2,
                float(segmentation.target_chunk_seconds),
            )
            if chunking_mode == "cpu_superchunk" and cpu_fast is not None
            else
            min(
                float(segmentation.compact_max_chunk_seconds),
                float(segmentation.target_chunk_seconds),
            )
            if chunking_mode == "vad_compact"
            else min(30.0, float(segmentation.max_chunk_seconds or 30.0))
        )
        if effective_owner is SegmentationOwner.EXTERNAL_VAD:
            transcriber._emit_event(
                "chunking",
                f"Building boundary-safe external-VAD chunks ({chunking_mode}).",
            )
            chunk_plan = build_smart_chunk_plan(
                transcription_duration,
                segmentation.target_chunk_seconds,
                segmentation.overlap_seconds,
                speech_plan=speech_plan,
                max_speech_window_seconds=max_speech_window_seconds,
                min_chunk_seconds=(
                    float(segmentation.compact_min_chunk_seconds)
                    if chunking_mode == "vad_compact"
                    else 0.75
                ),
                merge_gap_seconds=max(
                    0.4,
                    segmentation.min_silence_duration_ms / 1000.0,
                ),
                chunking_mode=chunking_mode,
                compact_merge_gap_seconds=(
                    cpu_fast.superchunk_max_gap_seconds
                    if chunking_mode == "cpu_superchunk" and cpu_fast is not None
                    else segmentation.compact_merge_gap_seconds
                ),
                compact_max_chunk_seconds=(
                    max_speech_window_seconds
                    if chunking_mode == "cpu_superchunk"
                    else segmentation.compact_max_chunk_seconds
                ),
                owner=effective_owner,
            )
        else:
            # External VAD failure must not turn a 75-second CPU plan into a
            # single 15-minute decode. Internal ASR VAD still owns these bounded
            # fallback chunks.
            fixed_chunk_seconds, fixed_overlap_seconds = _fixed_chunk_parameters(
                segmentation,
                cpu_fast,
            )
            transcriber._emit_event(
                "chunking",
                f"Building fixed chunks owned by {effective_owner.value}.",
            )
            chunk_plan = build_chunk_plan(
                transcription_duration,
                fixed_chunk_seconds,
                fixed_overlap_seconds,
                owner=effective_owner,
            )
        chunking_seconds = time.perf_counter() - chunking_started

        speech_payload = speech_plan.to_dict()
        chunk_payload = tuple(chunk.to_dict() for chunk in chunk_plan)
        speech_window_plan_hash = hash_mapping({"speech_window_plan": speech_payload})
        chunk_plan_hash = hash_mapping({"chunks": list(chunk_payload)})
        report = SegmentationReport.build(
            planned_owner=planned_owner,
            effective_owner=effective_owner,
            audio_duration_seconds=transcription_duration,
            speech_plan=speech_plan,
            chunks=chunk_plan,
            padding_seconds=segmentation.speech_padding_seconds,
            configured_overlap_seconds=segmentation.overlap_seconds,
            speech_window_plan_hash=speech_window_plan_hash,
            chunk_plan_hash=chunk_plan_hash,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            warnings=segmentation_warnings,
        )
        transcriber._emit_event(
            "chunking",
            f"Chunk plan ready: {len(chunk_plan)} chunk(s), owner={effective_owner.value}.",
        )
        return SegmentationArtifact(
            planned_owner=planned_owner.value,
            effective_owner=effective_owner.value,
            speech_window_plan_hash=speech_window_plan_hash,
            chunk_plan_hash=chunk_plan_hash,
            speech_window_plan=speech_payload,
            chunks=chunk_payload,
            report=report.to_dict(),
            timings={"vad_seconds": vad_seconds, "chunking_seconds": chunking_seconds},
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            warnings=tuple(segmentation_warnings),
        )
