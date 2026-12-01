from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.asr.model_manager import build_asr_engine, get_global_model_manager
from app.core.config import AppConfig, TranscriptionStrategy
from app.core.exceptions import MediaError
from app.core.experiments import EvaluationControls
from app.core.models import (
    ASRDecodeOptions,
    AudioPreparationReport,
    PipelineTelemetry,
    RuntimeSettings,
    TranscriptResult,
    TranscriptSegment,
)
from app.core.resource_contract import StageRequirements, capture_resource_snapshot
from app.core.runtime import detect_runtime_resources, resolve_runtime_settings
from app.media.decoder import (
    extract_audio_chunk,
    remove_directory_silent,
    remove_file_silent,
)
from app.media.file_utils import ensure_directory
from app.media.preprocessor import is_canonical_pcm16_wav, prepare_audio_for_transcription
from app.ml.residency import get_global_model_residency
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError
from app.pipeline.recovery import RecoveryReport, RecoverySource
from app.planning import ExecutionDeviation, ExecutionPlanner, ResolvedExecutionPlan
from app.postprocess.corrections import CorrectionDictionary, build_initial_prompt, load_vocabulary
from app.postprocess.quality_checker import (
    add_quality_flags,
    is_retry_candidate,
    result_quality_summary,
    segment_risk_score,
)
from app.postprocess.segment_refiner import refine_segments
from app.postprocess.sentence_splitter import split_segments_into_sentences
from app.postprocess.text_normalizer import normalize_segments_text
from app.repair import RepairCoordinator
from app.storage.manifest import now_utc_iso


class LocalTranscriber:
    def __init__(
        self,
        config: AppConfig,
        logger: logging.Logger,
        event_callback: Callable[[str, str], None] | None = None,
        plan_callback: Callable[[ResolvedExecutionPlan], None] | None = None,
        execution_id: str | None = None,
        job_id: str | None = None,
        cancellation_check: Callable[[], bool] | None = None,
        ownership_check: Callable[[], bool] | None = None,
        recovery_source: RecoverySource | None = None,
        recovery_callback: Callable[[RecoveryReport], None] | None = None,
        evaluation_controls: EvaluationControls | None = None,
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> None:
        self.config = config
        self.config.validate()
        self.logger = logger
        self.event_callback = event_callback
        self.stage_callback = stage_callback
        self.plan_callback = plan_callback
        self.execution_id = execution_id
        self.job_id = job_id
        self.cancellation_check = cancellation_check
        self.ownership_check = ownership_check
        self.recovery_source = recovery_source
        self.recovery_callback = recovery_callback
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
        self.resource_evidence: list[dict[str, Any]] = []

    def _assess_resources(
        self,
        stage_id: str,
        *,
        incremental_ram_bytes: int,
        additional_disk_bytes: int = 0,
        directory: Path | None = None,
    ) -> None:
        plan = self.execution_plan
        contract = None if plan is None else plan.resource_contract
        if contract is None or contract.mode == "off":
            return
        self._check_active(f"resource_admission:{stage_id}")
        decision = contract.assess(
            StageRequirements(stage_id, incremental_ram_bytes, additional_disk_bytes),
            capture_resource_snapshot(directory or self.config.output_dir),
        )
        self.resource_evidence.append(decision.to_dict())
        self._emit_event(
            "resource_admission",
            f"{stage_id}: {decision.status.value} ({contract.mode}).",
        )
        if contract.enforced:
            decision.require_admitted()

    def _check_active(self, boundary: str) -> None:
        """Fence durable work before any externally visible commit boundary."""

        self._check_ownership(boundary)
        if self.cancellation_check is not None and self.cancellation_check():
            raise PipelineCancelledError(f"Transcription was cancelled at {boundary}.")

    def _assess_enrichment_resources(
        self, source_audio: Path, stage_id: str, *, minimum_sample_rate: int = 16000,
        directory: Path | None = None, whole_file_disk: bool = False,
    ) -> None:
        """Admit whole-file optional backends after their model lease is acquired.

        These backends are NOT window-safe: speaker identities and alignment
        semantics must not be changed by independently processing arbitrary slices.
        Native working memory remains an estimate, not a hard RSS guarantee.
        """
        import math
        import tempfile

        from app.core.resource_contract import ResourceUnavailableError
        from app.media.probe import inspect_media

        contract = None if self.execution_plan is None else self.execution_plan.resource_contract
        if contract is None or contract.mode == "off":
            return
        try:
            payload = inspect_media(source_audio)
            duration = float(payload["format"]["duration"])
            streams = [
                stream for stream in payload["streams"] if stream.get("codec_type") == "audio"
            ]
            sample_rate = max(minimum_sample_rate, int(streams[0]["sample_rate"]))
            channels = max(1, int(streams[0]["channels"]))
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("invalid audio duration")
            samples = math.ceil(duration * sample_rate * channels)
        except Exception as exc:
            if contract.enforced:
                raise ResourceUnavailableError(
                    f"{stage_id}: cannot establish a whole-file allocation estimate."
                ) from exc
            self.resource_evidence.append({
                "stage_id": stage_id, "status": "unknown",
                "reason": "whole_file_allocation_estimate_unavailable",
            })
            self._emit_event("resource_admission", f"{stage_id}: unknown (shadow).")
            return
        self._assess_resources(
            stage_id, incremental_ram_bytes=512 * 1024**2 + samples * 24,
            additional_disk_bytes=(samples * 8 if whole_file_disk else math.ceil(duration * 16000) * 2) + 4096,
            directory=directory or Path(tempfile.gettempdir()),
        )

    def _check_ownership(self, boundary: str) -> None:
        """Check only the lease fence, including while handling cancellation."""

        if self.ownership_check is not None and not self.ownership_check():
            raise PipelineOwnershipLostError(f"Worker lost run ownership at {boundary}.")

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

    def _release_asr_engine(self, *, reason: str) -> None:
        """End the ASR lease before another heavyweight stage is admitted."""

        engine = self.engine
        self.engine = None
        if engine is None:
            return
        close = getattr(engine, "close", None)
        if callable(close):
            close()
        self.logger.info("Released ASR model lease: reason=%s", reason)

    def close(self) -> None:
        """Idempotently release native runtime references owned by this job."""

        self._release_asr_engine(reason="transcriber_close")

    def _ensure_plan_ready(self) -> None:
        if self.runtime is None or self.execution_plan is None:
            raise RuntimeError("Execution plan was not resolved before pipeline execution.")

    def _ensure_runtime_ready(self) -> None:
        self._ensure_plan_ready()
        if self.engine is None:
            raise RuntimeError("ASR engine was not initialized before transcription.")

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
        get_global_model_manager().configure_from_app(self.config, self.logger)
        self.repair_coordinator = RepairCoordinator(
            execution_plan=self.execution_plan,
            cancellation_check=lambda: bool(
                (self.cancellation_check is not None and self.cancellation_check())
                or (self.ownership_check is not None and not self.ownership_check())
            ),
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
            paths.base_dir / "raw_transcript.json",
            paths.base_dir / "reconciled_transcript.json",
            paths.base_dir / "repaired_transcript.json",
            paths.base_dir / "assembled_transcript.json",
            paths.base_dir / "final_transcript.json",
            paths.base_dir / "subtitle_cues.json",
            paths.base_dir / "artifact_lineage.json",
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
        pipeline_stage_metrics: dict[str, Any] | None = None,
        pipeline_manifest_path: Path | None = None,
    ) -> dict[str, Any]:
        self._ensure_plan_ready()
        assert self.runtime is not None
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
            "model_residency": get_global_model_residency().snapshot().to_dict(),
            "execution_resource_evidence": list(self.resource_evidence),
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

        if pipeline_stage_metrics is not None:
            payload["pipeline_stage_metrics"] = pipeline_stage_metrics

        if pipeline_manifest_path is not None:
            payload["pipeline_manifest_path"] = str(pipeline_manifest_path)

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
        self._ensure_plan_ready()
        assert self.runtime is not None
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
        contract = self.execution_plan.resource_contract
        require_pcm = bool(contract is not None and contract.enforced)

        if not preparation.smart_audio_prep:
            technical_decode = require_pcm and not is_canonical_pcm16_wav(
                input_file, sample_rate=preparation.target_sample_rate,
            )
            report = prepare_audio_for_transcription(
                input_file,
                media_dir,
                sample_rate=preparation.target_sample_rate,
                enabled=technical_decode,
                normalize_audio=False,
                create_browser_preview=False,
                source_quality=audio_quality,
            )
            if technical_decode:
                if not report.used_for_transcription or not report.prepared_audio_path:
                    raise MediaError("Required PCM16 preparation failed; original compressed media will not be used.")
                prepared = Path(report.prepared_audio_path)
                if not is_canonical_pcm16_wav(prepared, sample_rate=preparation.target_sample_rate):
                    raise MediaError("Audio preparation did not produce the required mono PCM16 sample rate.")
                return prepared, report
            return input_file, report

        neural_kwargs = {}
        if contract is not None and contract.mode != "off":
            def neural_allocation_check(phase: str, sample_rate: int) -> None:
                if phase == "waveform":
                    self._assess_enrichment_resources(
                        input_file, "neural_preparation_waveform",
                        minimum_sample_rate=sample_rate, directory=media_dir, whole_file_disk=True,
                    )
                else:
                    self._assess_resources(
                        f"neural_preparation_{phase}",
                        incremental_ram_bytes=512 * 1024**2,
                        directory=media_dir,
                    )
            neural_kwargs["allocation_check"] = neural_allocation_check
            neural_kwargs["strict_resource_admission"] = contract.enforced

        report = prepare_audio_for_transcription(
            input_file,
            media_dir,
            sample_rate=preparation.target_sample_rate,
            enabled=True,
            audio_enhance=preparation.noise_reduction,
            normalize_audio=preparation.normalize_audio,
            remove_silence=preparation.remove_silence,
            neural_audio_enhance=preparation.neural_noise_reduction,
            audio_forensics_backend=preparation.forensics_backend,
            create_browser_preview=preparation.create_browser_preview,
            source_quality=audio_quality,
            **neural_kwargs,
        )

        if report.used_for_transcription and report.prepared_audio_path:
            prepared = Path(report.prepared_audio_path)
            if require_pcm and not is_canonical_pcm16_wav(prepared, sample_rate=preparation.target_sample_rate):
                raise MediaError("Audio preparation did not produce the required mono PCM16 sample rate.")
            self.logger.info("Prepared audio: %s", prepared.name if self.config.privacy_mode else prepared)
            return prepared, report

        if require_pcm:
            raise MediaError("Required PCM16 preparation failed; original media will not be used.")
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

        self._ensure_runtime_ready()
        assert self.engine is not None
        assert self.execution_plan is not None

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
        """Run the typed stage pipeline through the stable public API."""

        from app.pipeline.runner import TypedPipelineRunner

        return TypedPipelineRunner(self).run(input_file)
