from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from app.asr.resource_policy import ResourceAdmissionPolicy, apply_resource_runtime
from app.core.config import AppConfig, TranscriptionStrategy
from app.core.models import AudioQualityReport, HardwareResources, RuntimeSettings
from app.core.profile_selector import AdaptiveProfileSelector
from app.core.resource_contract import ExecutionResourceContract
from app.core.runtime import resolve_runtime_settings
from app.planning.facts import AudioFacts, HardwareFacts
from app.planning.hashing import fingerprint_file, hash_mapping
from app.planning.intent import TranscriptionIntent
from app.planning.plans import (
    PLAN_VERSION,
    PLANNER_VERSION,
    CpuFastPathPlan,
    DecodingPlan,
    EnrichmentPlan,
    ModelPlan,
    PersistencePlan,
    PreparationPlan,
    RepairPlan,
    ResolvedExecutionPlan,
    ResourceAdmissionPlan,
    SegmentationPlan,
)
from app.planning.validation import validate_execution_plan
from app.segmentation.contracts import SegmentationOwner


@dataclass(frozen=True, slots=True)
class PlanningResult:
    plan: ResolvedExecutionPlan
    effective_config: AppConfig
    runtime: RuntimeSettings
    adaptive_strategy: TranscriptionStrategy | None
    hardware_resources: HardwareResources


class ExecutionPlanner:
    """Resolve all pre-execution decisions into one immutable plan.

    The planner intentionally reuses the current AdaptiveProfileSelector and
    runtime resolver. This preserves Stage 2 behavior while creating a single,
    serializable source of truth for later VAD and repair-policy cleanup.
    """

    def __init__(self, selector: AdaptiveProfileSelector | None = None) -> None:
        self.selector = selector or AdaptiveProfileSelector()

    def resolve(
        self,
        *,
        input_path: Path,
        config: AppConfig,
        audio_quality: AudioQualityReport,
        hardware_resources: HardwareResources,
        initial_prompt: str | None,
    ) -> PlanningResult:
        requested_profile = config.profile
        strategy: TranscriptionStrategy | None = None
        effective_config = config
        reasons: tuple[str, ...]

        if config.profile == "auto":
            strategy = self.selector.select(
                config=config,
                audio_quality=audio_quality,
                hardware=hardware_resources,
            )
            effective_config = strategy.apply_to(config)
            reasons = strategy.reasons
        else:
            reasons = (f"Explicit profile '{config.profile}' selected by the caller.",)

        runtime = resolve_runtime_settings(
            effective_config,
            resources=hardware_resources,
        )
        runtime = replace(runtime, initial_prompt=initial_prompt)
        resource_decision = ResourceAdmissionPolicy.from_config(effective_config).admit(
            runtime,
            hardware=hardware_resources,
            config=effective_config,
        )
        runtime = resource_decision.effective_runtime
        effective_config = apply_resource_runtime(effective_config, runtime)
        reasons = (*reasons, *resource_decision.reasons)
        audio_facts = AudioFacts.from_quality_report(input_path, audio_quality)
        hardware_facts = HardwareFacts.from_resources(hardware_resources)
        intent = TranscriptionIntent.from_config(config)
        max_chunk_repairs = max(
            0,
            effective_config.realtime_max_orchestrator_retries_per_job,
        )
        max_slice_repairs = max(
            0,
            effective_config.realtime_max_micro_rescues_per_job,
        )
        max_language_retries = 1
        max_total_repair_attempts = (
            max_chunk_repairs + max_slice_repairs + max_language_retries
        )
        max_extra_decode_seconds = max(
            0.0,
            effective_config.realtime_max_micro_rescue_seconds_total
            + runtime.chunk_length_seconds * (max_chunk_repairs + max_language_retries),
        )
        max_repair_wall_seconds = max(
            effective_config.realtime_micro_rescue_max_wall_seconds,
            min(
                3600.0,
                max_extra_decode_seconds
                * max(0.1, effective_config.realtime_target_rtf)
                * max(1.0, effective_config.realtime_rtf_governor_multiplier),
            ),
        )

        # External VAD owns normal speech-window segmentation. Faster-Whisper
        # internal VAD is reserved exclusively for a runtime fallback when the
        # external detector cannot produce a usable plan.
        if runtime.vad_filter:
            owner = SegmentationOwner.EXTERNAL_VAD
            fallback_owner = SegmentationOwner.INTERNAL_ASR_VAD
            external_vad_enabled = True
            internal_vad_enabled = False
        else:
            owner = SegmentationOwner.FIXED_CHUNKS
            fallback_owner = SegmentationOwner.FIXED_CHUNKS
            external_vad_enabled = False
            internal_vad_enabled = False

        cpu_fast_requested = bool(effective_config.cpu_adaptive_fast_path)
        cpu_fast_disabled_reason: str | None = None
        if not cpu_fast_requested:
            cpu_fast_disabled_reason = "feature_flag_disabled"
        elif runtime.device != "cpu":
            cpu_fast_disabled_reason = "non_cpu_runtime"
        elif runtime.engine != "standard":
            # Array inputs intentionally use WhisperModel rather than the
            # version-dependent batched wrapper, so claiming a batched plan here
            # would make execution evidence inaccurate.
            cpu_fast_disabled_reason = "standard_engine_required"
        elif runtime.profile_name == "realtime_quality":
            cpu_fast_disabled_reason = "realtime_quality_has_dedicated_fast_path"
        cpu_fast_enabled = cpu_fast_disabled_reason is None
        if cpu_fast_requested:
            reasons = (
                *reasons,
                (
                    "CPU Adaptive Fast Path v1.1 admitted."
                    if cpu_fast_enabled
                    else f"CPU Adaptive Fast Path v1.1 not admitted: {cpu_fast_disabled_reason}."
                ),
            )
        candidate = ResolvedExecutionPlan(
            plan_version=PLAN_VERSION,
            planner_version=PLANNER_VERSION,
            input_fingerprint=fingerprint_file(input_path),
            audio_facts=audio_facts,
            hardware_facts=hardware_facts,
            intent=intent,
            model=ModelPlan(
                requested_profile=requested_profile,
                selected_profile=runtime.profile_name,
                model_name=runtime.model_size,
                device=runtime.device,
                compute_type=runtime.compute_type,
                engine=runtime.engine,
                batch_size=runtime.batch_size,
                cpu_threads=effective_config.cpu_threads,
                num_workers=effective_config.num_workers,
            ),
            preparation=PreparationPlan(
                decode_required=True,
                smart_audio_prep=effective_config.smart_audio_prep,
                normalize_audio=effective_config.normalize_audio,
                noise_reduction=effective_config.audio_enhance,
                neural_noise_reduction=effective_config.neural_audio_enhance,
                remove_silence=effective_config.remove_silence,
                target_sample_rate=effective_config.sample_rate,
                target_channels=1,
                forensics_backend=effective_config.audio_forensics_backend,
                create_browser_preview=effective_config.create_browser_preview,
            ),
            segmentation=SegmentationPlan(
                owner=owner,
                fallback_owner=fallback_owner,
                external_vad_enabled=external_vad_enabled,
                internal_asr_vad_enabled=internal_vad_enabled,
                target_chunk_seconds=runtime.chunk_length_seconds,
                max_chunk_seconds=runtime.vad_max_speech_duration_s,
                overlap_seconds=runtime.chunk_overlap_seconds,
                speech_padding_seconds=runtime.vad_speech_pad_ms / 1000.0,
                vad_threshold=runtime.vad_threshold,
                min_speech_duration_ms=runtime.vad_min_speech_duration_ms,
                min_silence_duration_ms=runtime.vad_min_silence_duration_ms,
                compact_chunking_enabled=effective_config.realtime_compact_chunking,
                compact_merge_gap_seconds=effective_config.realtime_compact_merge_gap_seconds,
                compact_max_chunk_seconds=effective_config.realtime_compact_max_chunk_seconds,
                compact_min_chunk_seconds=effective_config.realtime_compact_min_chunk_seconds,
                in_memory_chunks_enabled=effective_config.realtime_in_memory_chunks,
            ),
            decoding=DecodingPlan(
                language=runtime.language,
                beam_size=runtime.beam_size,
                best_of=runtime.best_of,
                patience=runtime.patience,
                temperature=runtime.temperature,
                condition_on_previous_text=runtime.condition_on_previous_text,
                word_timestamps=runtime.word_timestamps,
                initial_prompt_policy="vocabulary_and_user_prompt" if initial_prompt else "none",
                initial_prompt=initial_prompt,
                dynamic_language_policy=effective_config.dynamic_language_policy,
                language_window_size=effective_config.language_window_size,
                language_window_min_probability=effective_config.language_window_min_probability,
            ),
            repair=RepairPlan(
                repair_policy_version="repair-policy-v3",
                confidence_retry_enabled=effective_config.confidence_retry,
                confidence_retry_max_segments=effective_config.confidence_retry_max_segments,
                confidence_retry_padding_seconds=effective_config.confidence_retry_padding_seconds,
                confidence_retry_min_improvement=effective_config.confidence_retry_min_improvement,
                confidence_retry_beam_size=effective_config.confidence_retry_beam_size,
                realtime_confidence_retry_budget=effective_config.realtime_confidence_retry_budget,
                quality_cascade_enabled=effective_config.realtime_quality_cascade,
                target_rtf=effective_config.realtime_target_rtf,
                throttle_after_chunks=effective_config.realtime_throttle_after_chunks,
                rtf_governor_multiplier=effective_config.realtime_rtf_governor_multiplier,
                primary_beam_size=effective_config.realtime_primary_beam_size,
                primary_best_of=effective_config.realtime_primary_best_of,
                escalation_beam_size=effective_config.realtime_escalation_beam_size,
                escalation_best_of=effective_config.realtime_escalation_best_of,
                max_chunk_retries_per_chunk=effective_config.realtime_max_orchestrator_retries_per_chunk,
                max_chunk_retries_per_job=max_chunk_repairs,
                max_language_retries=max_language_retries,
                max_total_repair_attempts=max_total_repair_attempts,
                retry_only_danger=effective_config.realtime_retry_only_danger,
                micro_rescue_enabled=effective_config.realtime_micro_rescue,
                max_slice_repairs=max_slice_repairs,
                max_extra_decode_seconds=max_extra_decode_seconds,
                micro_rescue_max_segment_seconds=effective_config.realtime_max_micro_rescue_segment_seconds,
                max_repair_wall_seconds=max_repair_wall_seconds,
                micro_rescue_padding_before_seconds=effective_config.realtime_micro_rescue_padding_before_seconds,
                micro_rescue_padding_after_seconds=effective_config.realtime_micro_rescue_padding_after_seconds,
                micro_rescue_beam_size=effective_config.realtime_micro_rescue_beam_size,
                micro_rescue_best_of=effective_config.realtime_micro_rescue_best_of,
                micro_rescue_temperature=effective_config.realtime_micro_rescue_temperature,
                micro_rescue_min_score_improvement=effective_config.realtime_micro_rescue_min_score_improvement,
            ),
            enrichment=EnrichmentPlan(
                whisperx_alignment=effective_config.align_words,
                diarization=effective_config.diarize,
                speaker_assignment=effective_config.diarize,
                min_speakers=effective_config.min_speakers,
                max_speakers=effective_config.max_speakers,
                summary=effective_config.summary,
                chapters=effective_config.chapters,
                action_items=effective_config.action_items,
                keywords=effective_config.keywords,
            ),
            persistence=PersistencePlan(
                resume_enabled=effective_config.resume,
                checkpoint_interval_chunks=1,
                export_formats=_export_formats(effective_config),
                save_plan_artifact=True,
                save_metrics=True,
            ),
            decision_reasons=tuple(reasons),
            warnings=(),
            cpu_fast_path=CpuFastPathPlan(
                requested=cpu_fast_requested,
                enabled=cpu_fast_enabled,
                disabled_reason=cpu_fast_disabled_reason,
                primary_beam_size=effective_config.cpu_fast_primary_beam_size,
                retry_beam_size=effective_config.cpu_fast_retry_beam_size,
                retry_best_of=effective_config.cpu_fast_retry_best_of,
                superchunk_target_seconds=effective_config.cpu_superchunk_target_seconds,
                superchunk_max_seconds=effective_config.cpu_superchunk_max_seconds,
                superchunk_max_gap_seconds=effective_config.cpu_superchunk_max_gap_seconds,
                language_probe_enabled=(
                    cpu_fast_enabled
                    and effective_config.cpu_language_probe_enabled
                    and runtime.language == "auto"
                ),
                language_probe_seconds=effective_config.cpu_language_probe_seconds,
                language_probe_min_probability=(
                    effective_config.cpu_language_probe_min_probability
                ),
                language_pinning_enabled=(
                    cpu_fast_enabled
                    and effective_config.cpu_language_pinning_enabled
                    and runtime.language == "auto"
                ),
                max_in_memory_mb=effective_config.cpu_fast_max_in_memory_mb,
                min_free_ram_mb=effective_config.cpu_fast_min_free_ram_mb,
                hallucination_rescue_enabled=(
                    cpu_fast_enabled
                    and effective_config.cpu_fast_hallucination_rescue_enabled
                ),
            ),
            resource_admission=ResourceAdmissionPlan(
                policy_version=resource_decision.policy_version,
                status=resource_decision.status.value,
                requested_model_name=resource_decision.requested_runtime.model_size,
                requested_device=resource_decision.requested_runtime.device,
                requested_compute_type=resource_decision.requested_runtime.compute_type,
                requested_engine=resource_decision.requested_runtime.engine,
                requested_batch_size=resource_decision.requested_runtime.batch_size,
                effective_model_name=runtime.model_size,
                effective_device=runtime.device,
                effective_compute_type=runtime.compute_type,
                effective_engine=runtime.engine,
                effective_batch_size=runtime.batch_size,
                total_vram_mb=resource_decision.total_vram_mb,
                free_vram_mb=resource_decision.free_vram_mb,
                estimated_required_vram_mb=resource_decision.estimate.required_vram_mb,
                reasons=resource_decision.reasons,
            ),
            resource_contract=ExecutionResourceContract(
                reserve_ram_bytes=effective_config.execution_ram_reserve_mb * 1024**2,
                reserve_disk_bytes=effective_config.execution_disk_reserve_mb * 1024**2,
                max_audio_slice_samples=round(
                    effective_config.execution_audio_max_slice_seconds
                    * effective_config.sample_rate
                ),
                stage_deadline_seconds=effective_config.execution_stage_deadline_seconds,
                mode=effective_config.execution_resource_mode,
            ),
        )
        validation = validate_execution_plan(candidate)
        candidate = replace(candidate, warnings=validation.warnings)
        plan_hash = hash_mapping(candidate.with_hash("").without_hash())
        plan = candidate.with_hash(plan_hash)
        # Validate the final form as a defensive invariant after hash assignment.
        validate_execution_plan(plan)
        return PlanningResult(
            plan=plan,
            effective_config=effective_config,
            runtime=runtime,
            adaptive_strategy=strategy,
            hardware_resources=hardware_resources,
        )


def _export_formats(config: AppConfig) -> tuple[str, ...]:
    mapping = (
        ("txt", config.export_txt),
        ("txt_timestamps", config.export_txt_timestamps),
        ("srt", config.export_srt),
        ("vtt", config.export_vtt),
        ("ass", config.export_ass),
        ("csv", config.export_csv),
        ("json", config.export_json),
        ("markdown", config.export_markdown),
        ("html", config.export_html),
        ("lrc", config.export_lrc),
        ("docx", config.export_docx),
    )
    return tuple(name for name, enabled in mapping if enabled)
