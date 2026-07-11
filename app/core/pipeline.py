from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.alignment.whisperx_aligner import WhisperXAligner, WhisperXAlignmentReport
from app.asr.model_manager import build_asr_engine
from app.core.asr_orchestrator import ASROrchestrator
from app.core.config import AppConfig, TranscriptionStrategy
from app.core.exceptions import OptionalFeatureError
from app.core.experiments import EvaluationControls
from app.core.micro_rescue import MicroRescueController
from app.core.models import (
    ASRDecodeOptions,
    AudioPreparationReport,
    PipelineStageTimings,
    PipelineTelemetry,
    RuntimeSettings,
    TranscriptResult,
    TranscriptSegment,
)
from app.core.resource_manager import heavy_allocation_guard, release_torch_memory
from app.core.runtime import detect_runtime_resources, resolve_runtime_settings
from app.diarization.pyannote_diarizer import PyannoteDiarizer
from app.diarization.speaker_assignment import assign_speakers
from app.export.exporters import export_all, export_txt, export_txt_with_timestamps
from app.media.chunker import build_chunk_plan, build_smart_chunk_plan
from app.media.decoder import (
    decode_audio_to_float32,
    extract_audio_chunk,
    human_duration,
    remove_directory_silent,
    remove_file_silent,
    slice_audio_array,
)
from app.media.file_utils import build_output_paths, detect_media_kind, ensure_directory, sanitize_filename
from app.media.preprocessor import prepare_audio_for_transcription
from app.media.probe import analyze_audio_quality, check_ffmpeg, get_media_duration_seconds
from app.planning import ExecutionDeviation, ExecutionPlanner, ResolvedExecutionPlan, execution_plan_to_dict
from app.planning.hashing import fingerprint_file, hash_mapping
from app.postprocess.corrections import CorrectionDictionary, build_initial_prompt, load_vocabulary
from app.postprocess.quality_checker import (
    add_quality_flags,
    is_retry_candidate,
    result_quality_summary,
    segment_risk_score,
)
from app.postprocess.segment_refiner import refine_segments
from app.postprocess.sentence_splitter import split_segments_into_sentences
from app.postprocess.summarizer import build_summary
from app.postprocess.text_normalizer import normalize_segments_text
from app.repair import RepairCoordinator
from app.repair.report import validate_repair_report
from app.segmentation import (
    BoundaryReconciliationStats,
    SegmentationOwner,
    SegmentationReport,
    reconcile_chunk_boundaries,
    resolve_segmentation_owner,
)
from app.storage.checkpoints import checkpoint_path, load_checkpoint, save_checkpoint
from app.storage.manifest import ManifestStore, now_utc_iso, write_json
from app.vad.speech_windows import detect_speech_window_plan


class LocalTranscriber:
    def __init__(
        self,
        config: AppConfig,
        logger: logging.Logger,
        event_callback: Callable[[str, str], None] | None = None,
        plan_callback: Callable[[ResolvedExecutionPlan], None] | None = None,
        execution_id: str | None = None,
        cancellation_check: Callable[[], bool] | None = None,
        evaluation_controls: EvaluationControls | None = None,
    ) -> None:
        self.config = config
        self.config.validate()
        self.logger = logger
        self.event_callback = event_callback
        self.plan_callback = plan_callback
        self.execution_id = execution_id
        self.cancellation_check = cancellation_check
        self.evaluation_controls = evaluation_controls or EvaluationControls()
        self.requested_profile = config.profile
        vocabulary = load_vocabulary(config.vocabulary_files)
        self.initial_prompt = build_initial_prompt(config.initial_prompt, vocabulary)
        self.corrections = CorrectionDictionary.from_json(config.correction_dict)
        self.runtime: RuntimeSettings | None = None
        self.engine = None
        self.execution_plan: ResolvedExecutionPlan | None = None
        self.execution_deviations: list[ExecutionDeviation] = []
        self.repair_coordinator: RepairCoordinator | None = None

    def _emit_event(self, stage: str, message: str) -> None:
        """Send a lightweight pipeline event to the worker/repository boundary.

        CLI transcriptions do not pass an event callback, so this method is a
        no-op outside the web worker. Event failures are intentionally swallowed
        because telemetry must never break transcription.
        """

        if self.event_callback is None:
            return

        try:
            self.event_callback(stage, message)
        except Exception:
            self.logger.debug("Pipeline event callback failed: %s | %s", stage, message, exc_info=True)

    def _configure_runtime_and_engine(
        self,
        config: AppConfig,
        *,
        runtime: RuntimeSettings | None = None,
    ) -> None:
        """Load the ASR engine from an already resolved immutable plan."""

        self.config = config
        self.config.validate()
        self.runtime = runtime or resolve_runtime_settings(self.config, self.logger)
        self._emit_event(
            "model",
            f"Loading Faster-Whisper engine: model={self.runtime.model_size}, "
            f"device={self.runtime.device}, compute={self.runtime.compute_type}.",
        )
        self.engine = build_asr_engine(self.runtime, self.config, self.logger)
        if self.runtime.engine == "batched" and getattr(self.engine, "pipeline", None) is None:
            self._record_deviation(
                stage="model",
                reason="BatchedInferencePipeline is unavailable; Faster-Whisper uses the standard model path.",
                original_value="batched",
                effective_value="standard",
            )
        self._emit_event("model", "ASR engine is ready.")

    def _ensure_runtime_ready(self) -> None:
        if self.runtime is None or self.engine is None or self.execution_plan is None:
            raise RuntimeError("Execution plan was not resolved before ASR engine initialization.")

    def _resolve_execution_plan(
        self,
        *,
        input_file: Path,
        audio_quality: Any,
    ) -> TranscriptionStrategy | None:
        """Resolve, validate, persist, and activate one immutable execution plan."""

        self._emit_event("runtime", "Capturing worker hardware and resolving execution plan.")
        hardware = detect_runtime_resources(self.logger)
        planning = ExecutionPlanner().resolve(
            input_path=input_file,
            config=self.config,
            audio_quality=audio_quality,
            hardware_resources=hardware,
            initial_prompt=self.initial_prompt,
        )
        self.execution_plan = planning.plan
        self.config = planning.effective_config
        self.runtime = planning.runtime
        self.repair_coordinator = RepairCoordinator(
            execution_plan=self.execution_plan,
            cancellation_check=self.cancellation_check,
        )

        strategy = planning.adaptive_strategy
        if strategy is not None:
            self._emit_event(
                "runtime",
                f"Adaptive profile selected: {strategy.requested_profile} → {strategy.selected_profile}.",
            )
            self.logger.info(
                "Adaptive profile selected: requested=%s selected=%s input=%s",
                strategy.requested_profile,
                strategy.selected_profile,
                input_file.name if self.config.privacy_mode else input_file,
            )
        for reason in self.execution_plan.decision_reasons:
            self.logger.info("Execution-plan decision: %s", reason)
        for warning in self.execution_plan.warnings:
            self.logger.warning("Execution-plan warning: %s", warning)

        if self.plan_callback is not None:
            self.plan_callback(self.execution_plan)

        self._emit_event(
            "execution_plan",
            f"Execution plan resolved: version={self.execution_plan.plan_version}, "
            f"hash={self.execution_plan.plan_hash[:12]}.",
        )
        self._configure_runtime_and_engine(self.config, runtime=self.runtime)
        return strategy

    def _record_deviation(
        self,
        *,
        stage: str,
        reason: str,
        original_value: str,
        effective_value: str,
    ) -> None:
        deviation = ExecutionDeviation(
            stage=stage,
            reason=reason,
            original_value=original_value,
            effective_value=effective_value,
        )
        self.execution_deviations.append(deviation)
        self.logger.warning(
            "Execution deviation: stage=%s original=%s effective=%s reason=%s",
            stage,
            original_value,
            effective_value,
            reason,
        )

    @staticmethod
    def _deduplicate_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
        segments = sorted(segments, key=lambda s: (s.start, s.end))
        result: list[TranscriptSegment] = []
        previous_text = ""

        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            if result and abs(seg.start - result[-1].start) < 0.5 and text == previous_text:
                continue
            if result and seg.start < result[-1].end and text == previous_text:
                continue
            result.append(seg)
            previous_text = text

        for idx, seg in enumerate(result, start=1):
            seg.id = idx

        return result

    def _postprocess_segments(
        self,
        segments: list[TranscriptSegment],
        *,
        split_sentences: bool = True,
        refine: bool = True,
        respect_speaker: bool = True,
        apply_corrections: bool = True,
        apply_quality: bool = True,
    ) -> list[TranscriptSegment]:
        """Run semantic post-processing in a deterministic order.

        Order: SentenceSplitter -> SegmentRefiner -> Normalizer -> corrections
        -> quality flags. The method is intentionally centralized so chunk-level,
        retry-level, and final diarized segments use the same behavior.
        """

        processed = [segment for segment in segments if segment.text and segment.text.strip()]

        if split_sentences:
            processed = split_segments_into_sentences(processed)

        if refine:
            processed = refine_segments(processed, respect_speaker=respect_speaker)

        processed = normalize_segments_text(processed)

        if apply_corrections:
            processed = self.corrections.apply_to_segments(processed)
            processed = normalize_segments_text(processed)

        if apply_quality:
            processed = add_quality_flags(processed)

        return self._deduplicate_segments(processed)

    def _reset_output_state(self, paths) -> None:
        remove_directory_silent(paths.checkpoints_dir)
        ensure_directory(paths.checkpoints_dir)

        for path in (
            paths.manifest_path,
            paths.manifest_path.with_name("segmentation_report.json"),
            paths.manifest_path.with_name("repair_report.json"),
            paths.partial_txt_path,
            paths.partial_txt_timestamps_path,
            paths.txt_path,
            paths.txt_timestamps_path,
            paths.srt_path,
            paths.vtt_path,
            paths.ass_path,
            paths.csv_path,
            paths.json_path,
            paths.markdown_path,
            paths.html_path,
            paths.lrc_path,
            paths.docx_path,
        ):
            remove_file_silent(path)

    def _settings_payload(
        self,
        *,
        speech_windows_total: int = 0,
        speech_duration_total: float = 0.0,
        quality_summary: dict[str, Any] | None = None,
        manifest_path: Path | None = None,
        audio_preparation: AudioPreparationReport | None = None,
        retry_report: dict[str, Any] | None = None,
        pipeline_telemetry: PipelineTelemetry | None = None,
        diarization_report: dict[str, Any] | None = None,
        alignment_report: dict[str, Any] | None = None,
        segmentation_report: dict[str, Any] | None = None,
        micro_rescue_report: dict[str, Any] | None = None,
        repair_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            **self.runtime.to_dict(),
            "sample_rate": self.config.sample_rate,
            "requested_profile": self.requested_profile,
            "smart_audio_prep": self.config.smart_audio_prep,
            "neural_audio_enhance": self.config.neural_audio_enhance,
            "audio_forensics_backend": self.config.audio_forensics_backend,
            "align_words": self.config.align_words,
            "dynamic_language_policy": self.config.dynamic_language_policy,
            "language_window_size": self.config.language_window_size,
            "language_window_min_probability": self.config.language_window_min_probability,
            "model_cache_max_items": self.config.model_cache_max_items,
            "confidence_retry": self.config.confidence_retry,
            "speech_windows_total": speech_windows_total,
            "speech_duration_after_vad_total_seconds": round(speech_duration_total, 3),
            "realtime_quality_cascade": self.config.realtime_quality_cascade,
            "realtime_target_rtf": self.config.realtime_target_rtf,
            "realtime_in_memory_chunks": self.config.realtime_in_memory_chunks,
            "realtime_primary_beam_size": self.config.realtime_primary_beam_size,
            "realtime_escalation_beam_size": self.config.realtime_escalation_beam_size,
            "realtime_max_orchestrator_retries_per_chunk": self.config.realtime_max_orchestrator_retries_per_chunk,
            "realtime_max_orchestrator_retries_per_job": self.config.realtime_max_orchestrator_retries_per_job,
            "realtime_retry_only_danger": self.config.realtime_retry_only_danger,
            "realtime_confidence_retry_budget": self.config.realtime_confidence_retry_budget,
            "realtime_compact_chunking": self.config.realtime_compact_chunking,
            "realtime_micro_rescue": self.config.realtime_micro_rescue,
            "realtime_max_micro_rescues_per_job": self.config.realtime_max_micro_rescues_per_job,
            "realtime_max_micro_rescue_seconds_total": self.config.realtime_max_micro_rescue_seconds_total,
            "realtime_max_micro_rescue_segment_seconds": self.config.realtime_max_micro_rescue_segment_seconds,
            "realtime_micro_rescue_max_wall_seconds": self.config.realtime_micro_rescue_max_wall_seconds,
            "realtime_micro_rescue_beam_size": self.config.realtime_micro_rescue_beam_size,
            "realtime_micro_rescue_best_of": self.config.realtime_micro_rescue_best_of,
        }

        if quality_summary is not None:
            payload["quality_summary"] = quality_summary

        if manifest_path is not None:
            payload["manifest_path"] = str(manifest_path)

        if audio_preparation is not None:
            payload["audio_preparation"] = audio_preparation.to_dict()

        if retry_report is not None:
            payload["retry_report"] = retry_report

        if pipeline_telemetry is not None:
            payload["pipeline_metrics"] = pipeline_telemetry.to_dict()

        if diarization_report is not None:
            payload["diarization_report"] = diarization_report

        if alignment_report is not None:
            payload["alignment_report"] = alignment_report

        if segmentation_report is not None:
            payload["segmentation_report"] = segmentation_report

        if micro_rescue_report is not None:
            payload["micro_rescue"] = micro_rescue_report

        if repair_report is not None:
            payload["repair_report"] = repair_report

        if self.config.adaptive_strategy is not None:
            payload["adaptive_strategy"] = self.config.adaptive_strategy.to_dict()

        if self.execution_plan is not None:
            payload["execution_plan"] = {
                "plan_version": self.execution_plan.plan_version,
                "planner_version": self.execution_plan.planner_version,
                "plan_hash": self.execution_plan.plan_hash,
                "input_fingerprint": self.execution_plan.input_fingerprint,
                "selected_profile": self.execution_plan.model.selected_profile,
                "warnings": list(self.execution_plan.warnings),
            }
            payload["execution_deviations"] = [
                {
                    "stage": item.stage,
                    "reason": item.reason,
                    "original_value": item.original_value,
                    "effective_value": item.effective_value,
                }
                for item in self.execution_deviations
            ]

        return payload

    def _build_partial_result(
        self,
        input_file: Path,
        total_duration: float,
        segments: list[TranscriptSegment],
        detected_language: str | None,
        language_probability: float | None,
        audio_quality,
        audio_preparation: AudioPreparationReport | None,
        paths,
    ) -> TranscriptResult:
        deduped = self._deduplicate_segments(segments)
        quality_summary = result_quality_summary(deduped, audio_quality)

        return TranscriptResult(
            input_file=str(input_file),
            source_stem=input_file.stem,
            total_duration=total_duration,
            detected_language=detected_language or self.runtime.language,
            language_probability=language_probability,
            profile_name=self.runtime.profile_name,
            model_size=self.runtime.model_size,
            device=self.runtime.device,
            compute_type=self.runtime.compute_type,
            segments=deduped,
            settings=self._settings_payload(
                quality_summary=quality_summary,
                manifest_path=paths.manifest_path,
                audio_preparation=audio_preparation,
            ),
            created_at_utc=now_utc_iso(),
            audio_quality=audio_quality,
            audio_preparation=audio_preparation,
            prepared_audio_path=None if audio_preparation is None else audio_preparation.prepared_audio_path,
            browser_media_path=None if audio_preparation is None else audio_preparation.browser_media_path,
            summary=None,
            adaptive_strategy=None
            if self.config.adaptive_strategy is None
            else self.config.adaptive_strategy.to_dict(),
        )

    def _prepare_audio(
        self, input_file: Path, paths, audio_quality=None
    ) -> tuple[Path, AudioPreparationReport | None]:
        media_dir = ensure_directory(paths.base_dir / "media")
        if self.execution_plan is None:
            raise RuntimeError("Execution plan is required before audio preparation.")
        preparation = self.execution_plan.preparation

        if not preparation.smart_audio_prep:
            report = prepare_audio_for_transcription(
                input_file,
                media_dir,
                sample_rate=preparation.target_sample_rate,
                enabled=False,
                create_browser_preview=False,
                source_quality=audio_quality,
            )
            return input_file, report

        report = prepare_audio_for_transcription(
            input_file,
            media_dir,
            sample_rate=preparation.target_sample_rate,
            enabled=True,
            audio_enhance=preparation.noise_reduction,
            normalize_audio=True if not preparation.noise_reduction else preparation.normalize_audio,
            remove_silence=preparation.remove_silence,
            neural_audio_enhance=preparation.neural_noise_reduction,
            audio_forensics_backend=preparation.forensics_backend,
            create_browser_preview=preparation.create_browser_preview,
            source_quality=audio_quality,
        )

        if report.used_for_transcription and report.prepared_audio_path:
            prepared = Path(report.prepared_audio_path)
            self.logger.info("Prepared audio: %s", prepared.name if self.config.privacy_mode else prepared)
            return prepared, report

        if report.error:
            self.logger.warning("Audio preparation failed, using original media: %s", report.error)

        return input_file, report

    def _retry_candidate_segments(
        self,
        segments: list[TranscriptSegment],
        *,
        max_segments: int,
    ) -> list[TranscriptSegment]:
        candidates = [segment for segment in segments if is_retry_candidate(segment)]
        candidates.sort(key=segment_risk_score, reverse=True)
        return candidates[: max(0, max_segments)]

    def _replace_segment_with_retry(
        self,
        *,
        source_audio: Path,
        temp_root: Path,
        segment: TranscriptSegment,
        index: int,
    ) -> tuple[bool, list[TranscriptSegment], dict[str, Any]]:
        if self.execution_plan is None:
            raise RuntimeError("Execution plan is required before confidence retry.")
        repair = self.execution_plan.repair
        padding = repair.confidence_retry_padding_seconds
        retry_start = max(0.0, segment.start - padding)
        retry_end = segment.end + padding
        retry_duration = max(0.5, retry_end - retry_start)
        retry_file = temp_root / "retry" / f"retry_{index:04d}_segment_{segment.id:04d}.wav"

        original_score = segment_risk_score(segment)
        retry_beam = max(
            self.execution_plan.decoding.beam_size,
            repair.confidence_retry_beam_size or self.execution_plan.decoding.beam_size,
        )

        report = {
            "segment_id": segment.id,
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "original_score": original_score,
            "replacement_score": None,
            "replaced": False,
            "reason": "not_attempted",
        }

        try:
            extract_audio_chunk(
                source_audio,
                retry_file,
                retry_start,
                retry_duration,
                self.execution_plan.preparation.target_sample_rate,
                audio_enhance=False,
                normalize_audio=False,
                remove_silence=False,
            )

            retry_segments, _language, _probability, _stats = self.engine.transcribe_chunk(
                retry_file,
                chunk_start_seconds=retry_start,
                drop_overlap_before=0.0,
                decode_options=ASRDecodeOptions(
                    strategy_name="legacy_confidence_retry",
                    temperature=self.execution_plan.decoding.temperature,
                    beam_size=retry_beam,
                    best_of=self.execution_plan.decoding.best_of,
                    patience=self.execution_plan.decoding.patience,
                    condition_on_previous_text=False,
                    initial_prompt=self.execution_plan.decoding.initial_prompt,
                    vad_filter=False,
                    language=self.execution_plan.decoding.language,
                ),
            )

            retry_segments = normalize_segments_text(retry_segments)
            retry_segments = self.corrections.apply_to_segments(retry_segments)
            retry_segments = add_quality_flags(retry_segments)

            retry_segments = [
                candidate
                for candidate in retry_segments
                if candidate.text.strip()
                and candidate.end >= segment.start - 0.15
                and candidate.start <= segment.end + 0.15
            ]

            if not retry_segments:
                report["reason"] = "empty_retry_result"
                return False, [segment], report

            replacement_score = sum(segment_risk_score(candidate) for candidate in retry_segments)
            report["replacement_score"] = replacement_score

            min_improvement = repair.confidence_retry_min_improvement
            if replacement_score + min_improvement < original_score:
                report["replaced"] = True
                report["reason"] = "retry_improved_quality"
                report["improvement"] = original_score - replacement_score

                for candidate in retry_segments:
                    candidate.quality_flags = sorted(set(candidate.quality_flags + ["retry_improved"]))

                return True, retry_segments, report

            report["reason"] = "retry_not_better"
            return False, [segment], report

        except Exception as exc:
            report["reason"] = f"retry_failed: {exc}"
            return False, [segment], report
        finally:
            remove_file_silent(retry_file)

    def _apply_confidence_retry(
        self,
        *,
        source_audio: Path,
        temp_root: Path,
        segments: list[TranscriptSegment],
        max_segments: int | None = None,
    ) -> tuple[list[TranscriptSegment], dict[str, Any]]:
        original_risk_score_total = sum(segment_risk_score(segment) for segment in segments)

        if self.execution_plan is None:
            raise RuntimeError("Execution plan is required before confidence retry.")
        repair = self.execution_plan.repair
        effective_max_segments = (
            repair.confidence_retry_max_segments if max_segments is None else max(0, int(max_segments))
        )

        report: dict[str, Any] = {
            "enabled": repair.confidence_retry_enabled,
            "attempted": 0,
            "replaced": 0,
            "skipped": 0,
            "risk_score_before": original_risk_score_total,
            "risk_score_after": original_risk_score_total,
            "retry_improvement": 0,
            "items": [],
        }

        if not repair.confidence_retry_enabled or effective_max_segments == 0:
            return segments, report

        candidates = self._retry_candidate_segments(segments, max_segments=effective_max_segments)
        candidate_ids = {id(segment) for segment in candidates}

        if not candidates:
            report["skipped"] = len(segments)
            return segments, report

        replacements: dict[int, list[TranscriptSegment]] = {}

        for index, segment in enumerate(candidates, start=1):
            report["attempted"] += 1
            replaced, replacement, item = self._replace_segment_with_retry(
                source_audio=source_audio,
                temp_root=temp_root,
                segment=segment,
                index=index,
            )
            report["items"].append(item)

            if replaced:
                replacements[id(segment)] = replacement
                report["replaced"] += 1

        updated: list[TranscriptSegment] = []
        for segment in segments:
            key = id(segment)
            if key in replacements:
                updated.extend(replacements[key])
            else:
                updated.append(segment)
                if key not in candidate_ids:
                    report["skipped"] += 1

        updated = self._deduplicate_segments(updated)
        updated = add_quality_flags(updated)

        updated_risk_score_total = sum(segment_risk_score(segment) for segment in updated)
        report["risk_score_after"] = updated_risk_score_total
        report["retry_improvement"] = original_risk_score_total - updated_risk_score_total

        return updated, report

    def transcribe_file(self, input_file: Path) -> tuple[TranscriptResult, dict[str, Path]]:
        pipeline_started = time.perf_counter()
        stage_timings = PipelineStageTimings()
        self._emit_event("preparing", "Checking FFmpeg and preparing transcription workspace.")
        check_ffmpeg()

        probe_started = time.perf_counter()
        self._emit_event("probe", "Inspecting media duration and type with FFprobe.")
        original_duration = get_media_duration_seconds(input_file)
        media_kind = detect_media_kind(input_file)
        paths = build_output_paths(self.config.output_dir, input_file)
        temp_root = ensure_directory(self.config.temp_dir / sanitize_filename(input_file.stem))
        self._emit_event("probe", "Analyzing audio quality and speech risk before transcription.")
        audio_quality = analyze_audio_quality(input_file, original_duration)
        stage_timings.probe_seconds = time.perf_counter() - probe_started

        self._resolve_execution_plan(input_file=input_file, audio_quality=audio_quality)
        self._ensure_runtime_ready()

        audio_prep_started = time.perf_counter()
        self._emit_event("audio", "Preparing smart audio source and browser preview if needed.")
        source_audio, audio_preparation = self._prepare_audio(input_file, paths, audio_quality)
        if (
            audio_preparation is not None
            and audio_preparation.forensics_fallback_used
            and audio_preparation.forensics_backend_used
        ):
            self._record_deviation(
                stage="audio_preparation",
                reason=audio_preparation.forensics_decision_reason or "Audio preparation fallback was used.",
                original_value=self.execution_plan.preparation.forensics_backend,
                effective_value=audio_preparation.forensics_backend_used,
            )
        transcription_duration = get_media_duration_seconds(source_audio)
        prepared_audio_fingerprint = (
            self.execution_plan.input_fingerprint
            if source_audio.resolve() == input_file.resolve()
            else fingerprint_file(source_audio)
        )
        model_identity = self.execution_plan.model.identity
        stage_timings.audio_prep_seconds = time.perf_counter() - audio_prep_started

        segmentation = self.execution_plan.segmentation
        planned_owner = segmentation.owner
        effective_owner = planned_owner
        fallback_used = False
        fallback_reason: str | None = None
        segmentation_warnings: list[str] = []

        vad_started = time.perf_counter()
        if planned_owner is SegmentationOwner.EXTERNAL_VAD:
            self._emit_event("vad", "Starting exclusive external VAD speech-window detection.")
        else:
            self._emit_event("vad", f"External VAD skipped; owner={planned_owner.value}.")
        speech_plan = detect_speech_window_plan(
            source_audio,
            self.runtime,
            self.execution_plan.preparation.target_sample_rate,
            total_duration_seconds=transcription_duration,
            enabled=planned_owner is SegmentationOwner.EXTERNAL_VAD,
        )
        stage_timings.vad_seconds = time.perf_counter() - vad_started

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
                "External VAD could not provide usable speech windows; internal ASR VAD owns fallback chunks."
            )
            self._record_deviation(
                stage="segmentation",
                reason=fallback_reason or "external_vad_failed",
                original_value=planned_owner.value,
                effective_value=effective_owner.value,
            )

        chunking_started = time.perf_counter()
        is_realtime_profile = self.execution_plan.model.selected_profile == "realtime_quality"
        chunking_mode = (
            "vad_compact"
            if effective_owner is SegmentationOwner.EXTERNAL_VAD
            and is_realtime_profile
            and segmentation.compact_chunking_enabled
            else "vad"
        )
        max_speech_window_seconds = (
            min(
                float(segmentation.compact_max_chunk_seconds),
                float(segmentation.target_chunk_seconds),
            )
            if chunking_mode == "vad_compact"
            else min(30.0, float(segmentation.max_chunk_seconds or 30.0))
        )
        if effective_owner is SegmentationOwner.EXTERNAL_VAD:
            self._emit_event(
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
                    float(segmentation.compact_min_chunk_seconds) if chunking_mode == "vad_compact" else 0.75
                ),
                merge_gap_seconds=max(
                    0.4,
                    segmentation.min_silence_duration_ms / 1000.0,
                ),
                chunking_mode=chunking_mode,
                compact_merge_gap_seconds=segmentation.compact_merge_gap_seconds,
                compact_max_chunk_seconds=segmentation.compact_max_chunk_seconds,
                owner=effective_owner,
            )
        else:
            self._emit_event(
                "chunking",
                f"Building fixed chunks owned by {effective_owner.value}.",
            )
            chunk_plan = build_chunk_plan(
                transcription_duration,
                segmentation.target_chunk_seconds,
                segmentation.overlap_seconds,
                owner=effective_owner,
            )
        stage_timings.chunking_seconds = time.perf_counter() - chunking_started

        speech_window_plan_hash = hash_mapping({"speech_window_plan": speech_plan.to_dict()})
        chunk_plan_hash = hash_mapping({"chunks": [chunk.to_dict() for chunk in chunk_plan]})
        segmentation_report = SegmentationReport.build(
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
        self._emit_event(
            "chunking",
            f"Chunk plan ready: {len(chunk_plan)} chunk(s), owner={effective_owner.value}.",
        )

        safe_input_display = input_file.name if self.config.privacy_mode else str(input_file)
        self.logger.info("Input: %s", safe_input_display)
        self.logger.info(
            "Kind=%s duration=%s transcription_duration=%s chunks=%d output=%s",
            media_kind,
            human_duration(original_duration),
            human_duration(transcription_duration),
            len(chunk_plan),
            paths.base_dir,
        )

        if self.repair_coordinator is None:
            raise RuntimeError("Repair coordinator was not initialized with the execution plan.")
        repair_coordinator = self.repair_coordinator

        store = ManifestStore(paths.manifest_path)
        all_segments: list[TranscriptSegment] = []
        first_language: str | None = None
        first_language_probability: float | None = None
        speech_windows_total = 0
        speech_duration_total = 0.0
        start_idx = 0
        asr_inference_seconds_total = 0.0
        chunk_telemetry: list[dict[str, Any]] = []

        resume_manifest: dict[str, Any] | None = None
        resume_repair_state: dict[str, Any] | None = None
        if self.execution_plan.persistence.resume_enabled and paths.manifest_path.exists():
            candidate_manifest = store.load()
            previous_execution_id = candidate_manifest.get("execution_id")
            if self.execution_id is not None and previous_execution_id != self.execution_id:
                self.logger.info(
                    "Resume state belongs to another run (%s); starting fresh run %s.",
                    previous_execution_id,
                    self.execution_id,
                )
                self._emit_event("preparing", "Previous checkpoints belong to another run; starting fresh.")
            else:
                if int(candidate_manifest.get("version", 0) or 0) != ManifestStore.VERSION:
                    raise RuntimeError("Resume refused: manifest schema version is unsupported.")
                if candidate_manifest.get("plan_version") != self.execution_plan.plan_version:
                    raise RuntimeError("Resume refused: manifest execution-plan version differs.")
                if candidate_manifest.get("plan_hash") != self.execution_plan.plan_hash:
                    raise RuntimeError(
                        "Resume refused: manifest execution plan differs from the current resolved plan."
                    )
                if candidate_manifest.get("input_fingerprint") != self.execution_plan.input_fingerprint:
                    raise RuntimeError("Resume refused: input media fingerprint differs from the manifest.")
                if candidate_manifest.get("prepared_audio_fingerprint") != prepared_audio_fingerprint:
                    raise RuntimeError("Resume refused: prepared audio differs from the manifest.")
                if candidate_manifest.get("model_identity") != model_identity:
                    raise RuntimeError("Resume refused: model identity differs from the manifest.")
                if candidate_manifest.get("segmentation_owner") != effective_owner.value:
                    raise RuntimeError("Resume refused: segmentation owner differs from the manifest.")
                if candidate_manifest.get("speech_window_plan_hash") != speech_window_plan_hash:
                    raise RuntimeError("Resume refused: speech-window plan differs from the manifest.")
                if candidate_manifest.get("chunk_plan_hash") != chunk_plan_hash:
                    raise RuntimeError("Resume refused: chunk plan differs from the manifest.")
                if candidate_manifest.get("repair_policy_version") != repair_coordinator.policy_version:
                    raise RuntimeError("Resume refused: repair policy version differs from the manifest.")
                resume_manifest = candidate_manifest
                resume_repair_state = dict(candidate_manifest.get("repair_state", {}))
                if candidate_manifest.get("repair_state_hash", "") != resume_repair_state.get(
                    "state_hash", ""
                ):
                    raise RuntimeError("Resume refused: repair state identity differs from the manifest.")

        if resume_manifest is not None:
            manifest = resume_manifest
            for entry in manifest.get("chunks", []):
                if entry.get("status") != "done":
                    break
                cp = checkpoint_path(paths.checkpoints_dir, int(entry["index"]))
                if not cp.exists():
                    break
                payload = load_checkpoint(
                    cp,
                    expected_plan_version=self.execution_plan.plan_version,
                    expected_plan_hash=self.execution_plan.plan_hash,
                    expected_input_fingerprint=self.execution_plan.input_fingerprint,
                    expected_prepared_audio_fingerprint=prepared_audio_fingerprint,
                    expected_model_identity=model_identity,
                    expected_execution_id=self.execution_id,
                    expected_segmentation_owner=effective_owner.value,
                    expected_speech_window_plan_hash=speech_window_plan_hash,
                    expected_chunk_plan_hash=chunk_plan_hash,
                    expected_repair_policy_version=repair_coordinator.policy_version,
                )
                if not resume_repair_state:
                    resume_repair_state = dict(payload.get("repair_state", {}))
                for data in payload.get("segments", []):
                    all_segments.append(_segment_from_dict(data))
                speech_windows_total += int(payload.get("speech_windows_count", 0) or 0)
                speech_duration_total += float(payload.get("speech_duration", 0.0) or 0.0)
                if first_language is None and payload.get("detected_language"):
                    first_language = payload.get("detected_language")
                    first_language_probability = payload.get("language_probability")
                stats = entry.get("stats", {}) or {}
                asr_inference_seconds_total += float(stats.get("inference_seconds", 0.0) or 0.0)
                if stats:
                    chunk_telemetry.append({"index": int(entry["index"]), **stats})
                    segmentation_report.register_chunk_stats(stats)
                start_idx = int(entry["index"]) + 1
            if resume_repair_state:
                repair_coordinator.restore(resume_repair_state)
            self.logger.info("Resume: starting from chunk %d", start_idx)
            self._emit_event("preparing", f"Resume enabled: starting from chunk {start_idx + 1}.")
        else:
            self._reset_output_state(paths)
            self._emit_event("preparing", "Creating fresh manifest and checkpoint state.")
            manifest = store.create(
                input_file=input_file,
                total_duration=original_duration,
                runtime={
                    **self.runtime.to_dict(),
                    "audio_preparation": None if audio_preparation is None else audio_preparation.to_dict(),
                    "transcription_input_file": str(source_audio),
                    "adaptive_strategy": None
                    if self.config.adaptive_strategy is None
                    else self.config.adaptive_strategy.to_dict(),
                },
                execution_plan=execution_plan_to_dict(self.execution_plan),
                prepared_audio_fingerprint=prepared_audio_fingerprint,
                model_identity=model_identity,
                execution_id=self.execution_id,
                segmentation_owner=effective_owner.value,
                speech_window_plan_hash=speech_window_plan_hash,
                chunk_plan_hash=chunk_plan_hash,
                repair_policy_version=repair_coordinator.policy_version,
                repair_state=repair_coordinator.state_dict(),
                chunks=[
                    {
                        "index": c.index,
                        "start": c.start,
                        "duration": c.duration,
                        "drop_overlap_before": c.drop_overlap_before,
                        "source": c.source.value,
                        "speech_window_index": c.speech_window_index,
                        "timeline_start": c.timeline_start,
                        "timeline_end": c.timeline_end,
                        "content_start": c.content_start,
                        "content_end": c.content_end,
                        "left_padding": c.left_padding,
                        "right_padding": c.right_padding,
                        "overlap_left": c.overlap_left,
                        "overlap_right": c.overlap_right,
                        "segmentation_owner": c.segmentation_owner.value,
                        "internal_vad_allowed": c.internal_vad_allowed,
                        "source_window_ids": list(c.source_window_ids),
                        "status": "pending",
                        "segment_count": 0,
                        "speech_windows_count": 0,
                        "speech_duration": 0.0,
                        "error": None,
                        "stats": {},
                    }
                    for c in chunk_plan
                ],
            )

        def persist_repair_state(state: dict[str, Any]) -> None:
            manifest["repair_policy_version"] = repair_coordinator.policy_version
            manifest["repair_ledger_hash"] = state.get("ledger_hash", "")
            manifest["repair_state_hash"] = state.get("state_hash", "")
            manifest["repair_state"] = state
            store.save(manifest)

        repair_coordinator.set_state_callback(persist_repair_state)

        retry_report: dict[str, Any] | None = None

        total_chunks = len(chunk_plan)
        if total_chunks > 0:
            self._emit_event("transcribing", f"Transcribing started: total_chunks={total_chunks}.")

        asr_orchestrator = ASROrchestrator(
            engine=self.engine,
            runtime=self.runtime,
            config=self.config,
            logger=self.logger,
            base_initial_prompt=self.initial_prompt,
            event_callback=self._emit_event,
            execution_plan=self.execution_plan,
            repair_coordinator=repair_coordinator,
        )

        decoded_audio = None
        in_memory_chunks_enabled = (
            self.execution_plan.segmentation.in_memory_chunks_enabled
            and self.execution_plan.model.selected_profile == "realtime_quality"
            and total_chunks > 0
        )
        if in_memory_chunks_enabled:
            try:
                audio_decode_started = time.perf_counter()
                self._emit_event("audio", "Decoding transcription audio once for in-memory chunk slicing.")
                decoded_audio = decode_audio_to_float32(
                    source_audio, self.execution_plan.preparation.target_sample_rate
                )
                stage_timings.audio_decode_seconds = time.perf_counter() - audio_decode_started
                self.logger.info(
                    "Realtime in-memory chunks enabled: samples=%d sample_rate=%d",
                    int(decoded_audio.shape[0]),
                    self.execution_plan.preparation.target_sample_rate,
                )
            except Exception as exc:
                decoded_audio = None
                self._emit_event(
                    "audio", f"In-memory chunk slicing unavailable, falling back to FFmpeg chunks: {exc}"
                )
                self.logger.warning(
                    "In-memory chunk slicing unavailable, using FFmpeg chunk extraction: %s", exc
                )

        try:
            for idx in range(start_idx, total_chunks):
                chunk = chunk_plan[idx]
                chunk_file = temp_root / f"chunk_{chunk.index:04d}.wav"
                self.logger.info(
                    "Chunk %d/%d start=%s duration=%s",
                    idx + 1,
                    len(chunk_plan),
                    human_duration(chunk.start),
                    human_duration(chunk.duration),
                )
                self._emit_event("progress", f"Progress: {idx + 1}/{total_chunks}")
                self._emit_event("transcribing", f"Transcribing chunk {idx + 1}/{total_chunks}.")
                manifest["chunks"][idx]["status"] = "running"
                store.save(manifest)

                try:
                    if decoded_audio is not None:
                        chunk_input = slice_audio_array(
                            decoded_audio,
                            start_seconds=chunk.start,
                            duration_seconds=chunk.duration,
                            sample_rate=self.execution_plan.preparation.target_sample_rate,
                        )
                    else:
                        extract_audio_chunk(
                            source_audio,
                            chunk_file,
                            chunk.start,
                            chunk.duration,
                            self.execution_plan.preparation.target_sample_rate,
                            audio_enhance=False,
                            normalize_audio=False,
                            remove_silence=False,
                        )
                        chunk_input = chunk_file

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
                    segments = self._postprocess_segments(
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

                    repair_state = repair_coordinator.state_dict()
                    save_checkpoint(
                        checkpoint_path(paths.checkpoints_dir, chunk.index),
                        status="done",
                        segments=segments,
                        detected_language=detected_language,
                        language_probability=language_probability,
                        speech_windows_count=speech_count,
                        speech_duration=speech_duration,
                        plan_version=self.execution_plan.plan_version,
                        plan_hash=self.execution_plan.plan_hash,
                        input_fingerprint=self.execution_plan.input_fingerprint,
                        prepared_audio_fingerprint=prepared_audio_fingerprint,
                        model_identity=model_identity,
                        execution_id=self.execution_id,
                        segmentation_owner=effective_owner.value,
                        speech_window_plan_hash=speech_window_plan_hash,
                        chunk_plan_hash=chunk_plan_hash,
                        repair_policy_version=repair_coordinator.policy_version,
                        repair_ledger_hash=repair_state["ledger_hash"],
                        repair_state_hash=repair_state["state_hash"],
                        repair_state=repair_state,
                    )
                    entry = manifest["chunks"][idx]
                    entry.update(
                        {
                            "status": "done",
                            "segment_count": len(segments),
                            "speech_windows_count": speech_count,
                            "speech_duration": round(speech_duration, 3),
                            "error": None,
                            "stats": stats,
                        }
                    )
                    manifest["repair_policy_version"] = repair_coordinator.policy_version
                    manifest["repair_ledger_hash"] = repair_state["ledger_hash"]
                    manifest["repair_state_hash"] = repair_state["state_hash"]
                    manifest["repair_state"] = repair_state
                    store.save(manifest)
                    repair_coordinator.checkpoint_chunk(f"chunk:{idx:06d}")

                    partial = self._build_partial_result(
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
                    self._emit_event(
                        "chunk_done", f"Chunk done: {idx + 1}/{total_chunks}; segments={len(segments)}"
                    )
                except Exception as exc:
                    manifest["chunks"][idx]["status"] = "failed"
                    manifest["chunks"][idx]["error"] = str(exc)
                    manifest["status"] = "failed"
                    manifest["last_error"] = str(exc)
                    store.save(manifest)
                    raise
                finally:
                    remove_file_silent(chunk_file)

            postprocess_started = time.perf_counter()
            self._emit_event(
                "postprocess",
                "Reconciling chunk boundaries before semantic post-processing.",
            )
            if self.evaluation_controls.boundary_reconciliation_enabled:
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
                self._emit_event(
                    "evaluation_ablation",
                    "Boundary reconciliation disabled by an injected quality-lab control.",
                )
            segmentation_report.boundary_duplicates_removed = reconciliation_stats.duplicate_segments_removed
            segmentation_report.boundary_prefix_words_removed = reconciliation_stats.prefix_words_removed
            segmentation_report.timestamp_repairs = reconciliation_stats.timestamp_repairs
            segmentation_report.validate_runtime_invariants()
            merged_segments = self._postprocess_segments(
                reconciled_segments,
                split_sentences=True,
                refine=True,
                respect_speaker=False,
            )
            stage_timings.postprocess_seconds += time.perf_counter() - postprocess_started

            micro_rescue_report: dict[str, Any] | None = None
            micro_rescue_started = time.perf_counter()
            repair = self.execution_plan.repair
            if (
                self.execution_plan.model.selected_profile == "realtime_quality"
                and repair.micro_rescue_enabled
            ):
                if decoded_audio is None:
                    self._emit_event(
                        "micro_rescue", "Micro-rescue skipped: in-memory audio is not available."
                    )
                    micro_rescue_report = {
                        "enabled": False,
                        "disabled_by": "in_memory_audio_unavailable",
                        "attempted": 0,
                        "replaced": 0,
                        "dropped": 0,
                        "rejected": 0,
                        "items": [],
                    }
                else:
                    self._emit_event("micro_rescue", "Running selective language-drift micro-rescue.")
                    controller = MicroRescueController(
                        engine=self.engine,
                        config=self.config,
                        logger=self.logger,
                        execution_plan=self.execution_plan,
                        repair_coordinator=repair_coordinator,
                    )
                    language_policy_snapshot = asr_orchestrator.current_language_policy()
                    merged_segments, micro_report = controller.run(
                        audio=decoded_audio,
                        sample_rate=self.execution_plan.preparation.target_sample_rate,
                        segments=merged_segments,
                        file_language=(
                            language_policy_snapshot.get("expected_language")
                            or first_language
                            or (None if self.runtime.language == "auto" else self.runtime.language)
                        ),
                        language_probability=first_language_probability,
                        speed_state=asr_orchestrator.speed_state,
                    )
                    micro_report.target_language_policy["dynamic_language_policy"] = language_policy_snapshot
                    micro_rescue_report = micro_report.to_dict()
                    asr_inference_seconds_total += float(
                        micro_rescue_report.get("inference_seconds", 0.0) or 0.0
                    )
                    self._emit_event(
                        "micro_rescue",
                        f"Micro-rescue done: attempted={micro_rescue_report.get('attempted', 0)}, replaced={micro_rescue_report.get('replaced', 0)}, dropped={micro_rescue_report.get('dropped', 0)}.",
                    )
                    postprocess_started = time.perf_counter()
                    merged_segments = self._postprocess_segments(
                        merged_segments,
                        split_sentences=True,
                        refine=True,
                        respect_speaker=False,
                    )
                    stage_timings.postprocess_seconds += time.perf_counter() - postprocess_started
            stage_timings.micro_rescue_seconds = time.perf_counter() - micro_rescue_started

            confidence_retry_started = time.perf_counter()
            # Legacy confidence retry is no longer a production decision path.
            # Chunk retries and slice repairs have already been authorized by the
            # single global RepairCoordinator above.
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
            stage_timings.confidence_retry_seconds = time.perf_counter() - confidence_retry_started

            diarization_report: dict[str, Any] | None = None
            if self.execution_plan.enrichment.diarization:
                diarization_started = time.perf_counter()
                self._emit_event("diarization", "Starting speaker diarization with pyannote.")
                try:
                    with heavy_allocation_guard(self.logger, reason="diarization stage"):
                        diarizer = PyannoteDiarizer(self.config.hf_token, logger=self.logger)
                        turns = diarizer.diarize(
                            source_audio,
                            min_speakers=self.execution_plan.enrichment.min_speakers,
                            max_speakers=self.execution_plan.enrichment.max_speakers,
                        )
                    merged_segments = assign_speakers(merged_segments, turns)
                    merged_segments = self._postprocess_segments(
                        merged_segments,
                        split_sentences=False,
                        refine=True,
                        respect_speaker=True,
                    )
                    assigned_segments = sum(1 for segment in merged_segments if segment.speaker)
                    speakers = sorted({turn.speaker for turn in turns})
                    diarization_report = {
                        "enabled": True,
                        "status": "done",
                        "turn_count": len(turns),
                        "speaker_count": len(speakers),
                        "speakers": speakers,
                        "assigned_segments": assigned_segments,
                        "processing_seconds": round(time.perf_counter() - diarization_started, 4),
                    }
                    stage_timings.diarization_seconds = time.perf_counter() - diarization_started
                    self._emit_event(
                        "diarization",
                        f"Diarization completed: speakers={len(speakers)}, turns={len(turns)}, assigned_segments={assigned_segments}.",
                    )
                    self.logger.info(
                        "Diarization completed: speakers=%d turns=%d assigned_segments=%d",
                        len(speakers),
                        len(turns),
                        assigned_segments,
                    )
                except OptionalFeatureError as exc:
                    message = str(exc)
                    diarization_report = {
                        "enabled": True,
                        "status": "failed",
                        "error": message,
                        "turn_count": 0,
                        "speaker_count": 0,
                        "speakers": [],
                        "assigned_segments": 0,
                        "processing_seconds": round(time.perf_counter() - diarization_started, 4),
                    }
                    stage_timings.diarization_seconds = time.perf_counter() - diarization_started
                    first_line = message.splitlines()[0] if message else "unknown diarization error"
                    self._emit_event("diarization", f"Diarization skipped: {first_line}")
                    self.logger.warning("Diarization skipped: %s", first_line)

            alignment_report: dict[str, Any] | None = None
            if self.execution_plan.enrichment.whisperx_alignment:
                alignment_started = time.perf_counter()
                self._emit_event("alignment", "Starting WhisperX word alignment.")
                try:
                    aligner = WhisperXAligner(device=self.runtime.device, logger=self.logger)
                    merged_segments, align_report_obj = aligner.align(
                        source_audio,
                        merged_segments,
                        first_language
                        or (None if self.runtime.language == "auto" else self.runtime.language)
                        or self.runtime.language,
                    )
                    alignment_report = align_report_obj.to_dict()
                    stage_timings.alignment_seconds = time.perf_counter() - alignment_started
                    self._emit_event(
                        "alignment",
                        f"WhisperX alignment {alignment_report.get('status')}: words={alignment_report.get('aligned_words', 0)}.",
                    )
                except OptionalFeatureError as exc:
                    alignment_report = WhisperXAlignmentReport(
                        enabled=True,
                        status="failed",
                        error=str(exc),
                        processing_seconds=time.perf_counter() - alignment_started,
                    ).to_dict()
                    stage_timings.alignment_seconds = time.perf_counter() - alignment_started
                    self._emit_event(
                        "alignment",
                        f"WhisperX alignment skipped: {str(exc).splitlines()[0] if str(exc) else 'unknown error'}",
                    )

            summary_payload = None
            if (
                self.execution_plan.enrichment.summary
                or self.execution_plan.enrichment.chapters
                or self.execution_plan.enrichment.action_items
                or self.execution_plan.enrichment.keywords
            ):
                summary_started = time.perf_counter()
                self._emit_event("summary", "Building summary, chapters, action items, or keywords.")
                summary_payload = build_summary(
                    merged_segments,
                    need_chapters=self.execution_plan.enrichment.chapters,
                    need_actions=self.execution_plan.enrichment.action_items,
                    need_keywords=self.execution_plan.enrichment.keywords,
                )
                stage_timings.summary_seconds = time.perf_counter() - summary_started

            processing_seconds = time.perf_counter() - pipeline_started
            pipeline_telemetry = PipelineTelemetry(
                processing_seconds=round(processing_seconds, 4),
                audio_duration_seconds=round(original_duration, 4),
                transcription_duration_seconds=round(transcription_duration, 4),
                asr_inference_seconds_total=round(asr_inference_seconds_total, 4),
                rtf=round(processing_seconds / original_duration, 6) if original_duration > 0 else 0.0,
                chunk_count=len(chunk_plan),
                model_size=self.runtime.model_size,
                device=self.runtime.device,
                compute_type=self.runtime.compute_type,
                engine=self.runtime.engine,
                stage_timings=stage_timings.to_dict(),
                retry_budget=repair_coordinator.budget.to_dict(),
                speed_state=asr_orchestrator.speed_state.to_dict(),
                micro_rescue=micro_rescue_report or {},
                repair=repair_report,
                alignment=alignment_report or {},
            )

            self._emit_event("finalizing", "Calculating quality summary and final transcript payload.")
            quality_summary = result_quality_summary(
                merged_segments,
                audio_quality,
                retry_report,
                repair_report=repair_report,
            )
            result = TranscriptResult(
                input_file=str(input_file),
                source_stem=input_file.stem,
                total_duration=original_duration,
                detected_language=first_language or self.runtime.language,
                language_probability=first_language_probability,
                profile_name=self.runtime.profile_name,
                model_size=self.runtime.model_size,
                device=self.runtime.device,
                compute_type=self.runtime.compute_type,
                segments=merged_segments,
                settings=self._settings_payload(
                    speech_windows_total=speech_windows_total,
                    speech_duration_total=speech_duration_total,
                    quality_summary=quality_summary,
                    manifest_path=paths.manifest_path,
                    audio_preparation=audio_preparation,
                    retry_report=retry_report,
                    pipeline_telemetry=pipeline_telemetry,
                    diarization_report=diarization_report,
                    alignment_report=alignment_report,
                    segmentation_report=segmentation_report.to_dict(),
                    micro_rescue_report=micro_rescue_report,
                    repair_report=repair_report,
                ),
                created_at_utc=now_utc_iso(),
                audio_quality=audio_quality,
                audio_preparation=audio_preparation,
                prepared_audio_path=None
                if audio_preparation is None
                else audio_preparation.prepared_audio_path,
                browser_media_path=None
                if audio_preparation is None
                else audio_preparation.browser_media_path,
                summary=summary_payload,
                pipeline_telemetry=pipeline_telemetry,
                alignment_report=alignment_report,
                adaptive_strategy=None
                if self.config.adaptive_strategy is None
                else self.config.adaptive_strategy.to_dict(),
            )
            export_started = time.perf_counter()
            self._emit_event("exporting", "Writing transcript exports to disk.")
            saved = export_all(result, paths, self.config)
            segmentation_report_path = paths.manifest_path.with_name("segmentation_report.json")
            write_json(segmentation_report_path, segmentation_report.to_dict())
            saved["segmentation_report"] = segmentation_report_path
            repair_report_path = paths.manifest_path.with_name("repair_report.json")
            write_json(repair_report_path, repair_report)
            saved["repair_report"] = repair_report_path
            stage_timings.export_seconds = time.perf_counter() - export_started
            if audio_preparation and audio_preparation.prepared_audio_path:
                saved["prepared_audio"] = Path(audio_preparation.prepared_audio_path)
            if audio_preparation and audio_preparation.browser_media_path:
                saved["browser_media"] = Path(audio_preparation.browser_media_path)

            manifest["status"] = "done"
            manifest["last_error"] = None
            manifest["final_files"] = {k: str(v) for k, v in saved.items()}
            manifest["audio_preparation"] = None if audio_preparation is None else audio_preparation.to_dict()
            manifest["retry_report"] = retry_report
            manifest["repair_report"] = repair_report
            manifest["repair_policy_version"] = repair_coordinator.policy_version
            final_repair_state = repair_coordinator.state_dict()
            manifest["repair_ledger_hash"] = final_repair_state["ledger_hash"]
            manifest["repair_state_hash"] = final_repair_state["state_hash"]
            manifest["repair_state"] = final_repair_state
            manifest["pipeline_metrics"] = pipeline_telemetry.to_dict()
            manifest["chunk_telemetry"] = chunk_telemetry
            manifest["diarization_report"] = diarization_report
            manifest["alignment_report"] = alignment_report
            manifest["segmentation_report"] = segmentation_report.to_dict()
            manifest["micro_rescue_report"] = micro_rescue_report
            manifest["adaptive_strategy"] = (
                None if self.config.adaptive_strategy is None else self.config.adaptive_strategy.to_dict()
            )
            manifest["execution_deviations"] = [
                {
                    "stage": item.stage,
                    "reason": item.reason,
                    "original_value": item.original_value,
                    "effective_value": item.effective_value,
                }
                for item in self.execution_deviations
            ]
            store.save(manifest)
            self._emit_event("completed", "Pipeline completed and manifest saved.")
            return result, saved
        finally:
            remove_directory_silent(temp_root)
            release_torch_memory(self.logger, reason="pipeline_finished")


def _segment_from_dict(data: dict[str, Any]) -> TranscriptSegment:
    from app.core.models import TranscriptWord

    words = [
        TranscriptWord(
            start=float(w["start"]),
            end=float(w["end"]),
            word=str(w["word"]),
            probability=None if w.get("probability") is None else float(w["probability"]),
        )
        for w in data.get("words", [])
    ]
    return TranscriptSegment(
        id=int(data.get("id", 0)),
        start=float(data["start"]),
        end=float(data["end"]),
        text=str(data.get("text", "")),
        speaker=data.get("speaker"),
        avg_logprob=None if data.get("avg_logprob") is None else float(data["avg_logprob"]),
        no_speech_prob=None if data.get("no_speech_prob") is None else float(data["no_speech_prob"]),
        compression_ratio=None if data.get("compression_ratio") is None else float(data["compression_ratio"]),
        words=words,
        quality_flags=list(data.get("quality_flags", [])),
    )
