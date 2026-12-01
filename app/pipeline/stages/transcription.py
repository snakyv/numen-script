from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.asr_orchestrator import ASROrchestrator
from app.core.hallucination_guard import calibrate_cpu_hallucination_flags
from app.core.micro_rescue import MicroRescueController
from app.core.models import AudioPreparationReport, PipelineStageTimings, TranscriptSegment
from app.core.resource_contract import ResourceUnavailableError
from app.export.exporters import export_txt, export_txt_with_timestamps
from app.media.audio_source import Pcm16AudioSource
from app.media.decoder import (
    DecodedAudioBuffer,
    decode_audio_for_slicing,
    decode_audio_to_float32,
    extract_audio_chunk,
    human_duration,
    remove_file_silent,
    select_language_probe_range,
)
from app.pipeline.context import PipelineContext
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError
from app.pipeline.serialization import segments_from_payload, segments_to_payload
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import TranscriptionRepairArtifact
from app.pipeline.validation import validate_segments
from app.repair import RepairCoordinator
from app.repair.report import validate_repair_report
from app.segmentation import (
    BoundaryReconciliationStats,
    SegmentationOwner,
    SegmentationReport,
    reconcile_chunk_boundaries,
)
from app.storage.checkpoints import checkpoint_path, save_checkpoint
from app.storage.manifest import ManifestStore, now_utc_iso


@dataclass(frozen=True, slots=True)
class TranscriptionRepairInput:
    prepared_audio_fingerprint: str
    chunk_plan_hash: str
    speech_window_plan_hash: str
    segmentation_owner: str
    repair_policy_version: str
    implementation_identity: str
    execution_plan_subset: dict[str, Any]
    evaluation_controls: dict[str, Any]


class TranscriptionRepairStage(
    JsonPipelineStage[TranscriptionRepairInput, TranscriptionRepairArtifact]
):
    stage_id = "repair"
    stage_version = "4"
    stage_label = "Transcribing and repairing speech chunks"
    dependencies = ("segmentation",)

    def __init__(self, runner: Callable[[], TranscriptionRepairArtifact]) -> None:
        self._runner = runner

    def fingerprint_payload(
        self,
        context: PipelineContext,
        stage_input: TranscriptionRepairInput,
    ) -> Any:
        return {
            "prepared_audio_fingerprint": stage_input.prepared_audio_fingerprint,
            "chunk_plan_hash": stage_input.chunk_plan_hash,
            "speech_window_plan_hash": stage_input.speech_window_plan_hash,
            "segmentation_owner": stage_input.segmentation_owner,
            "repair_policy_version": stage_input.repair_policy_version,
            "implementation_identity": stage_input.implementation_identity,
            "execution_plan_subset": stage_input.execution_plan_subset,
            "evaluation_controls": stage_input.evaluation_controls,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(
        self,
        context: PipelineContext,
        stage_input: TranscriptionRepairInput,
    ) -> TranscriptionRepairArtifact:
        return self._runner()

    def validate(self, value: TranscriptionRepairArtifact) -> None:
        validate_segments(value.raw_segments)
        validate_segments(value.reconciled_segments)
        validate_segments(value.repaired_segments)
        if value.speech_windows_total < 0 or value.speech_duration_total < 0:
            raise ValueError("Transcription speech counters cannot be negative.")
        if value.asr_inference_seconds_total < 0:
            raise ValueError("ASR inference duration cannot be negative.")

    def encode(self, value: TranscriptionRepairArtifact) -> dict[str, Any]:
        return {
            "raw_segments": segments_to_payload(value.raw_segments),
            "reconciled_segments": segments_to_payload(value.reconciled_segments),
            "repaired_segments": segments_to_payload(value.repaired_segments),
            "first_language": value.first_language,
            "first_language_probability": value.first_language_probability,
            "speech_windows_total": value.speech_windows_total,
            "speech_duration_total": value.speech_duration_total,
            "asr_inference_seconds_total": value.asr_inference_seconds_total,
            "chunk_telemetry": value.chunk_telemetry,
            "stage_timing_deltas": value.stage_timing_deltas,
            "retry_report": value.retry_report,
            "repair_report": value.repair_report,
            "repair_state": value.repair_state,
            "micro_rescue_report": value.micro_rescue_report,
            "speed_state": value.speed_state,
            "segmentation_report": value.segmentation_report,
            "cpu_fast_path_report": value.cpu_fast_path_report,
        }

    def decode(self, payload: dict[str, Any]) -> TranscriptionRepairArtifact:
        return TranscriptionRepairArtifact(
            raw_segments=segments_from_payload(list(payload.get("raw_segments", []))),
            reconciled_segments=segments_from_payload(list(payload.get("reconciled_segments", []))),
            repaired_segments=segments_from_payload(list(payload.get("repaired_segments", []))),
            first_language=payload.get("first_language"),
            first_language_probability=(
                None
                if payload.get("first_language_probability") is None
                else float(payload["first_language_probability"])
            ),
            speech_windows_total=int(payload.get("speech_windows_total", 0) or 0),
            speech_duration_total=float(payload.get("speech_duration_total", 0.0) or 0.0),
            asr_inference_seconds_total=float(
                payload.get("asr_inference_seconds_total", 0.0) or 0.0
            ),
            chunk_telemetry=list(payload.get("chunk_telemetry", [])),
            stage_timing_deltas={
                str(key): float(value)
                for key, value in dict(payload.get("stage_timing_deltas", {})).items()
            },
            retry_report=dict(payload.get("retry_report", {})),
            repair_report=dict(payload.get("repair_report", {})),
            repair_state=dict(payload.get("repair_state", {})),
            micro_rescue_report=(
                None
                if payload.get("micro_rescue_report") is None
                else dict(payload.get("micro_rescue_report", {}))
            ),
            speed_state=dict(payload.get("speed_state", {})),
            segmentation_report=dict(payload.get("segmentation_report", {})),
            cpu_fast_path_report=dict(payload.get("cpu_fast_path_report", {})),
        )


class TranscriptionRepairExecutor:
    """Behavior-preserving executor for the expensive ASR/repair boundary."""

    def __init__(self, transcriber: Any) -> None:
        self.transcriber = transcriber

    def run(
        self,
        *,
        input_file: Path,
        source_audio: Path,
        original_duration: float,
        transcription_duration: float,
        chunk_plan: list[Any],
        speech_plan: Any,
        segmentation_report: SegmentationReport,
        paths: Any,
        temp_root: Path,
        store: ManifestStore,
        manifest: dict[str, Any],
        start_idx: int,
        initial_segments: list[TranscriptSegment],
        initial_language: str | None,
        initial_language_probability: float | None,
        initial_speech_windows_total: int,
        initial_speech_duration_total: float,
        initial_asr_inference_seconds_total: float,
        initial_chunk_telemetry: list[dict[str, Any]],
        prepared_audio_fingerprint: str,
        model_identity: str,
        effective_owner: SegmentationOwner,
        speech_window_plan_hash: str,
        chunk_plan_hash: str,
        audio_quality: Any,
        audio_preparation: AudioPreparationReport | None,
        repair_coordinator: RepairCoordinator,
    ) -> TranscriptionRepairArtifact:
        """Execute expensive ASR and repair work behind one cacheable stage boundary."""

        transcriber = self.transcriber

        if transcriber.engine is None:
            transcriber._configure_runtime_and_engine(transcriber.config, runtime=transcriber.runtime)
        transcriber._ensure_runtime_ready()
        stage_timings = PipelineStageTimings()
        all_segments = list(initial_segments)
        first_language = initial_language
        first_language_probability = initial_language_probability
        speech_windows_total = initial_speech_windows_total
        speech_duration_total = initial_speech_duration_total
        asr_inference_seconds_total = initial_asr_inference_seconds_total
        chunk_telemetry = list(initial_chunk_telemetry)
        total_chunks = len(chunk_plan)
        if total_chunks > 0:
            transcriber._emit_event("transcribing", f"Transcribing started: total_chunks={total_chunks}.")

        asr_orchestrator = ASROrchestrator(
            engine=transcriber.engine,
            runtime=transcriber.runtime,
            config=transcriber.config,
            logger=transcriber.logger,
            base_initial_prompt=transcriber.initial_prompt,
            event_callback=transcriber._emit_event,
            execution_plan=transcriber.execution_plan,
            repair_coordinator=repair_coordinator,
        )

        cpu_fast = getattr(transcriber.execution_plan, "cpu_fast_path", None)
        cpu_fast_path_report: dict[str, Any] = {
            "version": "cpu-adaptive-fast-path-v1.1",
            "requested": bool(cpu_fast is not None and cpu_fast.requested),
            "enabled": bool(cpu_fast is not None and cpu_fast.enabled),
            "disabled_reason": None if cpu_fast is None else cpu_fast.disabled_reason,
            "planned_chunks": total_chunks,
            "primary_decode_calls": 0,
            "extra_decode_calls": 0,
            "language_detection_calls": 0,
            "language_probe": {"attempted": False},
            "audio_buffer": {"enabled": False},
        }
        if first_language and cpu_fast is not None and cpu_fast.enabled:
            asr_orchestrator.seed_language(
                first_language,
                first_language_probability,
                source="resume_checkpoint",
            )

        audio_buffer: DecodedAudioBuffer | None = None
        realtime_in_memory_enabled = (
            transcriber.execution_plan.segmentation.in_memory_chunks_enabled
            and transcriber.execution_plan.model.selected_profile == "realtime_quality"
            and total_chunks > 0
        )
        cpu_audio_buffer_enabled = bool(cpu_fast is not None and cpu_fast.enabled and total_chunks > 0)
        contract = getattr(transcriber.execution_plan, "resource_contract", None)
        bounded_audio_enabled = bool(contract is not None and contract.enforced and total_chunks > 0)
        if bounded_audio_enabled:
            sample_rate = transcriber.execution_plan.preparation.target_sample_rate
            if any(
                chunk.duration * sample_rate > contract.max_audio_slice_samples + 0.5
                for chunk in chunk_plan
            ):
                raise ResourceUnavailableError(
                    "A planned chunk exceeds EXECUTION_AUDIO_MAX_SLICE_SECONDS. "
                    "Choose an explicit shorter chunk plan; decoding will not be silently changed."
                )
        assessor = getattr(transcriber, "_assess_resources", None)
        if callable(assessor) and total_chunks:
            peak_samples = (
                min(
                    round(transcription_duration * transcriber.execution_plan.preparation.target_sample_rate),
                    contract.max_audio_slice_samples,
                )
                if bounded_audio_enabled
                else round(transcription_duration * transcriber.execution_plan.preparation.target_sample_rate)
                if realtime_in_memory_enabled or cpu_audio_buffer_enabled
                else round(max(chunk.duration for chunk in chunk_plan) * transcriber.execution_plan.preparation.target_sample_rate)
            )
            assessor(
                "repair_workspace",
                incremental_ram_bytes=512 * 1024**2 + peak_samples * 6,
                additional_disk_bytes=(
                    peak_samples * 2 if transcriber.execution_plan.model.engine == "batched" else 0
                ),
                directory=temp_root,
            )
        if realtime_in_memory_enabled or cpu_audio_buffer_enabled or bounded_audio_enabled:
            try:
                audio_decode_started = time.perf_counter()
                transcriber._emit_event("audio", "Decoding transcription audio once for reusable slicing.")
                sample_rate = transcriber.execution_plan.preparation.target_sample_rate
                if bounded_audio_enabled:
                    pcm_source = Pcm16AudioSource(
                        source_audio, max_slice_samples=contract.max_audio_slice_samples,
                    )
                    if pcm_source.info.sample_rate != sample_rate:
                        raise ResourceUnavailableError(
                            "Prepared PCM sample rate does not match the execution plan."
                        )
                    audio_buffer = DecodedAudioBuffer(
                        sample_rate=pcm_source.info.sample_rate,
                        sample_count=pcm_source.info.sample_count,
                        storage="pcm_file",
                        estimated_bytes=pcm_source.info.slice_buffer_peak_bytes,
                        available_ram_before_bytes=None,
                        pcm_source=pcm_source,
                    )
                elif cpu_audio_buffer_enabled and cpu_fast is not None:
                    audio_buffer = decode_audio_for_slicing(
                        source_audio,
                        sample_rate,
                        duration_seconds=transcription_duration,
                        temp_dir=temp_root,
                        max_in_memory_mb=cpu_fast.max_in_memory_mb,
                        min_free_ram_mb=cpu_fast.min_free_ram_mb,
                    )
                else:
                    decoded_audio = decode_audio_to_float32(source_audio, sample_rate)
                    audio_buffer = DecodedAudioBuffer(
                        sample_rate=sample_rate,
                        sample_count=int(decoded_audio.shape[0]),
                        storage="memory",
                        estimated_bytes=int(decoded_audio.nbytes),
                        available_ram_before_bytes=None,
                        samples=decoded_audio,
                    )
                stage_timings.audio_decode_seconds = time.perf_counter() - audio_decode_started
                cpu_fast_path_report["audio_buffer"] = {
                    "enabled": True,
                    **audio_buffer.to_dict(),
                }
                transcriber.logger.info(
                    "Reusable audio buffer enabled: storage=%s samples=%d sample_rate=%d",
                    audio_buffer.storage,
                    audio_buffer.sample_count,
                    sample_rate,
                )
            except (PipelineOwnershipLostError, PipelineCancelledError):
                raise
            except Exception as exc:
                if bounded_audio_enabled:
                    raise ResourceUnavailableError(
                        "Bounded audio access failed; full-file decoding is not permitted."
                    ) from exc
                audio_buffer = None
                cpu_fast_path_report["audio_buffer"] = {
                    "enabled": False,
                    "fallback_reason": type(exc).__name__,
                }
                transcriber._emit_event(
                    "audio",
                    f"Reusable audio slicing unavailable, falling back to FFmpeg chunks: {exc}",
                )
                transcriber.logger.warning(
                    "Reusable audio slicing unavailable, using FFmpeg chunk extraction: %s",
                    exc,
                )

        if (
            cpu_fast is not None
            and cpu_fast.enabled
            and cpu_fast.language_probe_enabled
            and first_language is None
            and audio_buffer is not None
            and start_idx < total_chunks
        ):
            detect_language = getattr(transcriber.engine, "detect_language", None)
            if callable(detect_language):
                probe_start, probe_duration, probe_speech = select_language_probe_range(
                    speech_plan,
                    total_duration_seconds=transcription_duration,
                    probe_seconds=cpu_fast.language_probe_seconds,
                )
                probe_report: dict[str, Any] = {
                    "attempted": True,
                    "start_seconds": probe_start,
                    "duration_seconds": probe_duration,
                    "speech_seconds": probe_speech,
                }
                try:
                    transcriber._check_active("before_language_probe")
                    probe_audio = audio_buffer.slice(
                        start_seconds=probe_start,
                        duration_seconds=probe_duration,
                    )
                    language, probability, probe_stats = detect_language(probe_audio)
                    transcriber._check_active("after_language_probe")
                    probe_seconds = float(probe_stats.get("inference_seconds", 0.0) or 0.0)
                    stage_timings.language_probe_seconds = probe_seconds
                    asr_inference_seconds_total += probe_seconds
                    accepted = asr_orchestrator.seed_language(
                        language,
                        probability,
                        source="representative_language_probe",
                    )
                    probe_report.update(
                        {
                            "detected_language": language,
                            "language_probability": probability,
                            "accepted_for_pinning": accepted,
                            "inference_seconds": round(probe_seconds, 4),
                        }
                    )
                    cpu_fast_path_report["language_detection_calls"] = 1
                    if language:
                        first_language = language
                        first_language_probability = probability
                except (PipelineOwnershipLostError, PipelineCancelledError, ResourceUnavailableError):
                    raise
                except Exception as exc:
                    probe_report["fallback_reason"] = type(exc).__name__
                    transcriber.logger.warning(
                        "CPU language probe failed; the first ASR chunk will detect language: %s",
                        exc,
                    )
                cpu_fast_path_report["language_probe"] = probe_report
            else:
                cpu_fast_path_report["language_probe"] = {
                    "attempted": False,
                    "fallback_reason": "engine_probe_unsupported",
                }

        for idx in range(start_idx, total_chunks):
            transcriber._check_active(f"before_chunk:{idx}")
            chunk = chunk_plan[idx]
            chunk_file = temp_root / f"chunk_{chunk.index:04d}.wav"
            transcriber.logger.info(
                "Chunk %d/%d start=%s duration=%s",
                idx + 1,
                len(chunk_plan),
                human_duration(chunk.start),
                human_duration(chunk.duration),
            )
            transcriber._emit_event("progress", f"Progress: {idx + 1}/{total_chunks}")
            transcriber._emit_event("transcribing", f"Transcribing chunk {idx + 1}/{total_chunks}.")
            manifest["chunks"][idx]["status"] = "running"
            transcriber._check_active(f"before_chunk_manifest:{idx}")
            store.save(manifest)

            try:
                if audio_buffer is not None and (
                    not bounded_audio_enabled
                    or transcriber.execution_plan.model.engine == "standard"
                ):
                    chunk_input = audio_buffer.slice(
                        start_seconds=chunk.start,
                        duration_seconds=chunk.duration,
                    )
                else:
                    extract_audio_chunk(
                        source_audio,
                        chunk_file,
                        chunk.start,
                        chunk.duration,
                        transcriber.execution_plan.preparation.target_sample_rate,
                        audio_enhance=False,
                        normalize_audio=False,
                        remove_silence=False,
                    )
                    chunk_input = chunk_file

                transcriber._check_active(f"before_asr:{idx}")
                speech_count, speech_duration = speech_plan.overlap_stats(chunk.start, chunk.end)
                chunk_result = asr_orchestrator.transcribe_chunk(
                    chunk_input,
                    chunk_start_seconds=chunk.start,
                    chunk_duration=chunk.duration,
                    drop_overlap_before=chunk.drop_overlap_before,
                    speech_window_count=speech_count,
                    speech_duration=speech_duration,
                    chunk_index=idx,
                    total_chunks=total_chunks,
                    source=chunk.source.value,
                    internal_vad_allowed=chunk.internal_vad_allowed,
                )
                transcriber._check_active(f"after_asr:{idx}")
                segments = transcriber._postprocess_segments(
                    chunk_result.segments,
                    split_sentences=True,
                    refine=True,
                    respect_speaker=False,
                )
                detected_language = chunk_result.detected_language
                language_probability = chunk_result.language_probability
                stats = chunk_result.stats

                asr_inference_seconds_total += float(stats.get("inference_seconds", 0.0) or 0.0)
                stage_timings.add_from_chunk_stats(stats)
                chunk_telemetry.append({"index": chunk.index, **stats})
                segmentation_report.register_chunk_stats(stats)

                if detected_language and first_language is None:
                    first_language = detected_language
                    first_language_probability = language_probability
                all_segments.extend(segments)
                speech_windows_total += speech_count
                speech_duration_total += speech_duration

                transcriber._check_active(f"before_repair_checkpoint:{idx}")
                repair_coordinator.checkpoint_chunk(f"chunk:{idx:06d}")
                repair_state = repair_coordinator.state_dict()
                checkpoint_digest = save_checkpoint(
                    checkpoint_path(paths.checkpoints_dir, chunk.index),
                    job_id=transcriber.job_id or "",
                    chunk_index=chunk.index,
                    status="done",
                    segments=segments,
                    detected_language=detected_language,
                    language_probability=language_probability,
                    speech_windows_count=speech_count,
                    speech_duration=speech_duration,
                    plan_version=transcriber.execution_plan.plan_version,
                    plan_hash=transcriber.execution_plan.plan_hash,
                    input_fingerprint=transcriber.execution_plan.input_fingerprint,
                    prepared_audio_fingerprint=prepared_audio_fingerprint,
                    model_identity=model_identity,
                    execution_id=transcriber.execution_id,
                    segmentation_owner=effective_owner.value,
                    speech_window_plan_hash=speech_window_plan_hash,
                    chunk_plan_hash=chunk_plan_hash,
                    repair_policy_version=repair_coordinator.policy_version,
                    repair_ledger_hash=repair_state["ledger_hash"],
                    repair_state_hash=repair_state["state_hash"],
                    repair_state=repair_state,
                )
                transcriber._check_active(f"before_checkpoint_commit:{idx}")
                entry = manifest["chunks"][idx]
                entry.update(
                    {
                        "status": "done",
                        "segment_count": len(segments),
                        "speech_windows_count": speech_count,
                        "speech_duration": round(speech_duration, 3),
                        "error": None,
                        "stats": stats,
                        "checkpoint_sha256": checkpoint_digest,
                        "producer_execution_id": transcriber.execution_id,
                        "committed_at_utc": now_utc_iso(),
                    }
                )
                manifest["repair_policy_version"] = repair_coordinator.policy_version
                manifest["repair_ledger_hash"] = repair_state["ledger_hash"]
                manifest["repair_state_hash"] = repair_state["state_hash"]
                manifest["repair_state"] = repair_state
                store.save(manifest)
                transcriber._check_active(f"after_checkpoint_commit:{idx}")

                partial = transcriber._build_partial_result(
                    input_file,
                    original_duration,
                    all_segments,
                    first_language,
                    first_language_probability,
                    audio_quality,
                    audio_preparation,
                    paths,
                )
                export_txt(partial, paths.partial_txt_path)
                export_txt_with_timestamps(partial, paths.partial_txt_timestamps_path)
                transcriber._emit_event(
                    "chunk_done",
                    f"Chunk done: {idx + 1}/{total_chunks}; segments={len(segments)}",
                )
            except PipelineOwnershipLostError:
                raise
            except PipelineCancelledError as exc:
                transcriber._check_ownership(f"before_chunk_cancel_commit:{idx}")
                manifest["chunks"][idx]["status"] = "cancelled"
                manifest["chunks"][idx]["error"] = str(exc)
                manifest["status"] = "cancelled"
                manifest["last_error"] = str(exc)
                store.save(manifest)
                raise
            except Exception as exc:
                transcriber._check_ownership(f"before_chunk_failure_commit:{idx}")
                manifest["chunks"][idx]["status"] = "failed"
                manifest["chunks"][idx]["error"] = str(exc)
                manifest["status"] = "failed"
                manifest["last_error"] = str(exc)
                store.save(manifest)
                raise
            finally:
                remove_file_silent(chunk_file)

        raw_segments = transcriber._deduplicate_segments(all_segments)
        postprocess_started = time.perf_counter()
        transcriber._emit_event(
            "reconciliation",
            "Reconciling chunk boundaries before semantic post-processing.",
        )
        if transcriber.evaluation_controls.boundary_reconciliation_enabled:
            reconciled_segments, reconciliation_stats = reconcile_chunk_boundaries(
                all_segments,
                audio_duration_seconds=transcription_duration,
            )
        else:
            reconciled_segments = sorted(all_segments, key=lambda item: (item.start, item.end, item.id))
            reconciliation_stats = BoundaryReconciliationStats(
                duplicate_segments_removed=0,
                prefix_words_removed=0,
                timestamp_repairs=0,
            )
            transcriber._emit_event(
                "evaluation_ablation",
                "Boundary reconciliation disabled by an injected quality-lab control.",
            )
        segmentation_report.boundary_duplicates_removed = reconciliation_stats.duplicate_segments_removed
        segmentation_report.boundary_prefix_words_removed = reconciliation_stats.prefix_words_removed
        segmentation_report.timestamp_repairs = reconciliation_stats.timestamp_repairs
        segmentation_report.validate_runtime_invariants()
        merged_segments = transcriber._postprocess_segments(
            reconciled_segments,
            split_sentences=True,
            refine=True,
            respect_speaker=False,
        )
        stage_timings.postprocess_seconds += time.perf_counter() - postprocess_started

        micro_rescue_report: dict[str, Any] | None = None
        micro_rescue_started = time.perf_counter()
        repair = transcriber.execution_plan.repair
        hallucination_candidates = []
        hallucination_calibration: dict[str, Any] | None = None
        cpu_hallucination_rescue = bool(
            cpu_fast is not None
            and cpu_fast.enabled
            and cpu_fast.hallucination_rescue_enabled
        )
        if cpu_fast is not None and cpu_fast.enabled:
            (
                merged_segments,
                hallucination_candidates,
                calibration_report,
            ) = calibrate_cpu_hallucination_flags(
                merged_segments,
                speech_plan=speech_plan,
                chunks=chunk_plan,
                max_segment_seconds=repair.micro_rescue_max_segment_seconds,
            )
            hallucination_calibration = calibration_report.to_dict()
            cpu_fast_path_report["hallucination_guard"] = hallucination_calibration

        realtime_micro_rescue = bool(
            transcriber.execution_plan.model.selected_profile == "realtime_quality"
            and repair.micro_rescue_enabled
        )
        if realtime_micro_rescue or cpu_hallucination_rescue:
            full_audio = None if audio_buffer is None else audio_buffer.full_audio
            if audio_buffer is None:
                transcriber._emit_event(
                    "micro_rescue",
                    "Micro-rescue skipped: reusable audio is not available.",
                )
                micro_rescue_report = {
                    "enabled": False,
                    "disabled_by": "reusable_audio_unavailable",
                    "attempted": 0,
                    "replaced": 0,
                    "dropped": 0,
                    "rejected": 0,
                    "items": [],
                }
                if hallucination_calibration is not None:
                    micro_rescue_report["hallucination_calibration"] = (
                        hallucination_calibration
                    )
            else:
                rescue_mode = (
                    "hallucination-safe CPU rescue"
                    if cpu_hallucination_rescue
                    else "selective language-drift micro-rescue"
                )
                transcriber._emit_event("micro_rescue", f"Running {rescue_mode}.")
                controller = MicroRescueController(
                    engine=transcriber.engine,
                    config=transcriber.config,
                    logger=transcriber.logger,
                    execution_plan=transcriber.execution_plan,
                    repair_coordinator=repair_coordinator,
                )
                language_policy_snapshot = asr_orchestrator.current_language_policy()
                merged_segments, micro_report = controller.run(
                    audio=full_audio,
                    sample_rate=transcriber.execution_plan.preparation.target_sample_rate,
                    segments=merged_segments,
                    file_language=(
                        language_policy_snapshot.get("expected_language")
                        or first_language
                        or (None if transcriber.runtime.language == "auto" else transcriber.runtime.language)
                    ),
                    language_probability=first_language_probability,
                    speed_state=asr_orchestrator.speed_state,
                    candidates_override=(
                        hallucination_candidates if cpu_hallucination_rescue else None
                    ),
                    audio_slicer=(
                        None
                        if full_audio is not None
                        else lambda start, duration: audio_buffer.slice(
                            start_seconds=start, duration_seconds=duration
                        )
                    ),
                )
                micro_report.target_language_policy["dynamic_language_policy"] = language_policy_snapshot
                resolved_micro_rescue_report = micro_report.to_dict()
                if hallucination_calibration is not None:
                    resolved_micro_rescue_report["hallucination_calibration"] = (
                        hallucination_calibration
                    )
                micro_rescue_report = resolved_micro_rescue_report
                asr_inference_seconds_total += float(
                    resolved_micro_rescue_report.get("inference_seconds", 0.0) or 0.0
                )
                transcriber._emit_event(
                    "micro_rescue",
                    "Micro-rescue done: "
                    f"attempted={resolved_micro_rescue_report.get('attempted', 0)}, "
                    f"replaced={resolved_micro_rescue_report.get('replaced', 0)}, "
                    f"dropped={resolved_micro_rescue_report.get('dropped', 0)}.",
                )
                postprocess_started = time.perf_counter()
                merged_segments = transcriber._postprocess_segments(
                    merged_segments,
                    split_sentences=True,
                    refine=True,
                    respect_speaker=False,
                )
                if cpu_fast is not None and cpu_fast.enabled:
                    merged_segments, _remaining, final_calibration = (
                        calibrate_cpu_hallucination_flags(
                            merged_segments,
                            speech_plan=speech_plan,
                            chunks=chunk_plan,
                            max_segment_seconds=repair.micro_rescue_max_segment_seconds,
                        )
                    )
                    cpu_fast_path_report["hallucination_guard_final"] = (
                        final_calibration.to_dict()
                    )
                stage_timings.postprocess_seconds += time.perf_counter() - postprocess_started
        stage_timings.micro_rescue_seconds = time.perf_counter() - micro_rescue_started
        if audio_buffer is not None:
            audio_buffer.close()

        confidence_retry_started = time.perf_counter()
        repair_report_obj = repair_coordinator.build_report()
        validate_repair_report(repair_report_obj)
        repair_report = repair_report_obj.to_dict()
        retry_report = {
            "enabled": True,
            "mode": "unified_repair_engine",
            "attempted": repair_report["extra_decode_attempts"],
            "replaced": repair_report["accepted_repairs"],
            "skipped": repair_report["budget_exhausted"],
            "retry_improvement": None,
            "policy_version": repair_report["policy_version"],
            "ledger_hash": repair_report["ledger_hash"],
        }
        primary_decode_calls = 0
        extra_decode_calls = 0
        automatic_language_calls = 0
        for telemetry in chunk_telemetry:
            orchestrator_stats = telemetry.get("orchestrator", {})
            if not isinstance(orchestrator_stats, dict):
                continue
            attempts = orchestrator_stats.get("attempts", [])
            if not isinstance(attempts, list):
                continue
            if attempts:
                primary_decode_calls += 1
                extra_decode_calls += max(0, len(attempts) - 1)
            automatic_language_calls += sum(
                1
                for attempt in attempts
                if isinstance(attempt, dict)
                and isinstance(attempt.get("stats"), dict)
                and bool(attempt["stats"].get("language_detection_requested"))
            )
        current_language_policy = getattr(
            asr_orchestrator,
            "current_language_policy",
            None,
        )
        cpu_fast_path_report.update(
            {
                "primary_decode_calls": primary_decode_calls,
                "extra_decode_calls": extra_decode_calls,
                "language_detection_calls": (
                    int(cpu_fast_path_report.get("language_detection_calls", 0) or 0)
                    + automatic_language_calls
                ),
                "language_policy": (
                    current_language_policy()
                    if callable(current_language_policy)
                    else {}
                ),
                "primary_beam_size": (
                    None if cpu_fast is None else cpu_fast.primary_beam_size
                ),
                "retry_beam_size": None if cpu_fast is None else cpu_fast.retry_beam_size,
            }
        )
        stage_timings.confidence_retry_seconds = time.perf_counter() - confidence_retry_started
        return TranscriptionRepairArtifact(
            raw_segments=raw_segments,
            reconciled_segments=reconciled_segments,
            repaired_segments=merged_segments,
            first_language=first_language,
            first_language_probability=first_language_probability,
            speech_windows_total=speech_windows_total,
            speech_duration_total=speech_duration_total,
            asr_inference_seconds_total=asr_inference_seconds_total,
            chunk_telemetry=chunk_telemetry,
            stage_timing_deltas=stage_timings.to_dict(),
            retry_report=retry_report,
            repair_report=repair_report,
            repair_state=repair_coordinator.state_dict(),
            micro_rescue_report=micro_rescue_report,
            speed_state=asr_orchestrator.speed_state.to_dict(),
            segmentation_report=segmentation_report.to_dict(),
            cpu_fast_path_report=cpu_fast_path_report,
        )
