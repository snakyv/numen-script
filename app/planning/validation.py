from __future__ import annotations

from dataclasses import dataclass

from app.planning.plans import ResolvedExecutionPlan


class ExecutionPlanValidationError(ValueError):
    """Raised when a resolved plan cannot be executed safely."""


@dataclass(frozen=True, slots=True)
class PlanValidationResult:
    warnings: tuple[str, ...] = ()


def validate_execution_plan(plan: ResolvedExecutionPlan) -> PlanValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    if plan.model.device == "cuda" and not plan.hardware_facts.cuda_available:
        errors.append("CUDA execution was selected but the hardware snapshot reports no CUDA device.")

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

    if plan.segmentation.external_vad_enabled and plan.segmentation.internal_asr_vad_enabled:
        warnings.append(
            "compatibility.double_vad: external speech-window VAD and Faster-Whisper VAD are both enabled; "
            "Stage 4 will establish a single segmentation owner."
        )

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

    if plan.repair.confidence_retry_beam_size is not None and plan.repair.confidence_retry_beam_size < 1:
        errors.append("confidence_retry_beam_size must be at least 1 when configured.")
    if plan.decoding.language_window_size < 1:
        errors.append("language_window_size must be at least 1.")
    if not 0.0 <= plan.decoding.language_window_min_probability <= 1.0:
        errors.append("language_window_min_probability must be between 0 and 1.")

    supported = plan.hardware_facts.compute_types_for(plan.model.device)
    if supported and plan.model.compute_type not in {*supported, "auto", "default"}:
        errors.append(
            f"compute_type={plan.model.compute_type!r} is not supported on {plan.model.device}; "
            f"supported={supported}."
        )

    if errors:
        raise ExecutionPlanValidationError("Invalid execution plan: " + " ".join(errors))
    return PlanValidationResult(warnings=tuple(warnings))
