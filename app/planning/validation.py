from __future__ import annotations

from dataclasses import dataclass

from app.planning.plans import ResolvedExecutionPlan
from app.segmentation.contracts import SegmentationOwner


class ExecutionPlanValidationError(ValueError):
    """Raised when a resolved plan cannot be executed safely."""


@dataclass(frozen=True, slots=True)
class PlanValidationResult:
    warnings: tuple[str, ...] = ()


def validate_execution_plan(plan: ResolvedExecutionPlan) -> PlanValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    if plan.plan_version == "7" and plan.resource_contract is None:
        errors.append("Version 7 plans require an execution resource contract.")

    if plan.model.device == "cuda" and not plan.hardware_facts.cuda_available:
        errors.append("CUDA execution was selected but the hardware snapshot reports no CUDA device.")

    resource = plan.resource_admission
    if resource is not None:
        effective_identity = (
            resource.effective_model_name,
            resource.effective_device,
            resource.effective_compute_type,
            resource.effective_engine,
            resource.effective_batch_size,
        )
        model_identity = (
            plan.model.model_name,
            plan.model.device,
            plan.model.compute_type,
            plan.model.engine,
            plan.model.batch_size,
        )
        if effective_identity != model_identity:
            errors.append("Resource admission evidence does not match the effective model plan.")
        if (
            resource.estimated_required_vram_mb is not None
            and resource.estimated_required_vram_mb < 0
        ):
            errors.append("estimated_required_vram_mb must not be negative.")

    if plan.model.batch_size < 1:
        errors.append("batch_size must be at least 1.")
    if plan.model.engine != "batched" and plan.model.batch_size > 1:
        errors.append("batch_size > 1 requires the batched engine.")

    if plan.segmentation.target_chunk_seconds <= 0:
        errors.append("target_chunk_seconds must be positive.")
    if plan.segmentation.overlap_seconds < 0:
        errors.append("overlap_seconds must not be negative.")
    if plan.segmentation.overlap_seconds >= plan.segmentation.target_chunk_seconds:
        errors.append("overlap_seconds must be smaller than target_chunk_seconds.")

    if plan.segmentation.compact_merge_gap_seconds < 0:
        errors.append("compact_merge_gap_seconds must not be negative.")
    if plan.segmentation.compact_max_chunk_seconds <= 0:
        errors.append("compact_max_chunk_seconds must be positive.")
    if plan.segmentation.compact_min_chunk_seconds <= 0:
        errors.append("compact_min_chunk_seconds must be positive.")
    if plan.segmentation.compact_min_chunk_seconds > plan.segmentation.compact_max_chunk_seconds:
        errors.append("compact_min_chunk_seconds must not exceed compact_max_chunk_seconds.")

    segmentation = plan.segmentation
    if segmentation.external_vad_enabled and segmentation.internal_asr_vad_enabled:
        errors.append("External VAD and internal ASR VAD cannot be enabled simultaneously.")

    if segmentation.owner is SegmentationOwner.EXTERNAL_VAD:
        if not segmentation.external_vad_enabled or segmentation.internal_asr_vad_enabled:
            errors.append("external_vad owner requires external VAD only.")
    elif segmentation.owner is SegmentationOwner.INTERNAL_ASR_VAD:
        if segmentation.external_vad_enabled or not segmentation.internal_asr_vad_enabled:
            errors.append("internal_asr_vad owner requires internal ASR VAD only.")
    elif segmentation.owner is SegmentationOwner.FIXED_CHUNKS and (
        segmentation.external_vad_enabled or segmentation.internal_asr_vad_enabled
    ):
        errors.append("fixed_chunks owner cannot enable either VAD.")

    if (
        segmentation.owner is SegmentationOwner.EXTERNAL_VAD
        and segmentation.fallback_owner is not SegmentationOwner.INTERNAL_ASR_VAD
    ):
        errors.append("External VAD plans must fall back to internal_asr_vad.")
    if (
        segmentation.owner is not SegmentationOwner.EXTERNAL_VAD
        and segmentation.fallback_owner is not segmentation.owner
    ):
        errors.append("Non-external segmentation plans must keep the same fallback owner.")

    if plan.enrichment.whisperx_alignment and not plan.decoding.word_timestamps:
        warnings.append(
            "compatibility.alignment_without_primary_words: WhisperX will create word timing after text decoding."
        )

    non_negative_values = {
        "confidence_retry_max_segments": plan.repair.confidence_retry_max_segments,
        "confidence_retry_padding_seconds": plan.repair.confidence_retry_padding_seconds,
        "confidence_retry_min_improvement": plan.repair.confidence_retry_min_improvement,
        "realtime_confidence_retry_budget": plan.repair.realtime_confidence_retry_budget,
        "target_rtf": plan.repair.target_rtf,
        "throttle_after_chunks": plan.repair.throttle_after_chunks,
        "rtf_governor_multiplier": plan.repair.rtf_governor_multiplier,
        "primary_beam_size": plan.repair.primary_beam_size,
        "primary_best_of": plan.repair.primary_best_of,
        "escalation_beam_size": plan.repair.escalation_beam_size,
        "escalation_best_of": plan.repair.escalation_best_of,
        "max_chunk_retries_per_chunk": plan.repair.max_chunk_retries_per_chunk,
        "max_chunk_retries_per_job": plan.repair.max_chunk_retries_per_job,
        "max_language_retries": plan.repair.max_language_retries,
        "max_total_repair_attempts": plan.repair.max_total_repair_attempts,
        "max_slice_repairs": plan.repair.max_slice_repairs,
        "max_extra_decode_seconds": plan.repair.max_extra_decode_seconds,
        "micro_rescue_max_segment_seconds": plan.repair.micro_rescue_max_segment_seconds,
        "max_repair_wall_seconds": plan.repair.max_repair_wall_seconds,
        "micro_rescue_padding_before_seconds": plan.repair.micro_rescue_padding_before_seconds,
        "micro_rescue_padding_after_seconds": plan.repair.micro_rescue_padding_after_seconds,
        "micro_rescue_beam_size": plan.repair.micro_rescue_beam_size,
        "micro_rescue_best_of": plan.repair.micro_rescue_best_of,
        "micro_rescue_temperature": plan.repair.micro_rescue_temperature,
        "micro_rescue_min_score_improvement": plan.repair.micro_rescue_min_score_improvement,
    }
    for name, value in non_negative_values.items():
        if value < 0:
            errors.append(f"{name} must not be negative.")

    if not plan.repair.repair_policy_version:
        errors.append("repair_policy_version must not be empty.")
    if plan.repair.max_total_repair_attempts < (
        plan.repair.max_chunk_retries_per_job
        + plan.repair.max_slice_repairs
        + plan.repair.max_language_retries
    ):
        warnings.append(
            "repair.total_budget_is_stricter_than_component_budgets: some planned repairs may be blocked."
        )
    if plan.repair.max_total_repair_attempts > 0 and plan.repair.max_extra_decode_seconds <= 0:
        errors.append("max_extra_decode_seconds must be positive when repair attempts are enabled.")
    if plan.repair.max_total_repair_attempts > 0 and plan.repair.max_repair_wall_seconds <= 0:
        errors.append("max_repair_wall_seconds must be positive when repair attempts are enabled.")

    if plan.repair.confidence_retry_beam_size is not None and plan.repair.confidence_retry_beam_size < 1:
        errors.append("confidence_retry_beam_size must be at least 1 when configured.")
    if plan.decoding.language_window_size < 1:
        errors.append("language_window_size must be at least 1.")
    if not 0.0 <= plan.decoding.language_window_min_probability <= 1.0:
        errors.append("language_window_min_probability must be between 0 and 1.")

    cpu_fast = plan.cpu_fast_path
    if cpu_fast is not None:
        if cpu_fast.enabled and not cpu_fast.requested:
            errors.append("CPU fast path cannot be enabled unless it was requested.")
        if cpu_fast.enabled and plan.model.device != "cpu":
            errors.append("CPU fast path requires a CPU model plan.")
        if cpu_fast.enabled and plan.model.engine != "standard":
            errors.append("CPU fast path requires the standard ASR engine.")
        if cpu_fast.enabled and plan.model.selected_profile == "realtime_quality":
            errors.append("CPU fast path cannot replace the realtime_quality pipeline.")
        if cpu_fast.hallucination_rescue_enabled and not cpu_fast.enabled:
            errors.append("CPU hallucination rescue requires the CPU fast path.")
        if cpu_fast.primary_beam_size < 1 or cpu_fast.retry_beam_size < 1:
            errors.append("CPU fast-path beam sizes must be at least 1.")
        if cpu_fast.retry_best_of < 1:
            errors.append("CPU fast-path retry_best_of must be at least 1.")
        if not 15.0 <= cpu_fast.superchunk_target_seconds <= cpu_fast.superchunk_max_seconds:
            errors.append("CPU superchunk target must be >= 15 and <= its maximum.")
        if cpu_fast.superchunk_max_seconds > 300.0:
            errors.append("CPU superchunk maximum must not exceed 300 seconds.")
        if not 0.0 <= cpu_fast.superchunk_max_gap_seconds <= 30.0:
            errors.append("CPU superchunk gap must be in range [0, 30].")
        if not 5.0 <= cpu_fast.language_probe_seconds <= 30.0:
            errors.append("CPU language probe duration must be in range [5, 30].")
        if not 0.0 <= cpu_fast.language_probe_min_probability <= 1.0:
            errors.append("CPU language probe probability must be in range [0, 1].")
        if cpu_fast.max_in_memory_mb < 16 or cpu_fast.min_free_ram_mb < 256:
            errors.append("CPU fast-path RAM limits are below their safe minimums.")

    supported = plan.hardware_facts.compute_types_for(plan.model.device)
    if supported and plan.model.compute_type not in {*supported, "auto", "default"}:
        errors.append(
            f"compute_type={plan.model.compute_type!r} is not supported on {plan.model.device}; "
            f"supported={supported}."
        )

    if errors:
        raise ExecutionPlanValidationError("Invalid execution plan: " + " ".join(errors))
    return PlanValidationResult(warnings=tuple(warnings))
