from __future__ import annotations

from app.repair.contracts import (
    RepairAction,
    RepairCandidate,
    RepairInstruction,
    RepairOutcome,
    RepairReason,
)


class RepairPolicy:
    VERSION = "repair-policy-v1"

    def build_chunk_instructions(
        self,
        candidate: RepairCandidate,
        *,
        max_chunk_repairs: int,
        internal_vad_allowed: bool,
        retry_beam_size: int,
        retry_best_of: int,
        initial_prompt: str | None,
    ) -> tuple[RepairInstruction, ...]:
        if candidate.outcome in {
            RepairOutcome.ACCEPTED,
            RepairOutcome.CONFIRMED_SILENCE,
            RepairOutcome.CANCELLED,
            RepairOutcome.FAILED,
        }:
            return ()

        reasons = set(_ordered_reasons(candidate))
        instructions: list[RepairInstruction] = []
        if (
            RepairReason.LANGUAGE_UNCERTAINTY in reasons
            and candidate.evidence.expected_language
            and candidate.evidence.expected_language != "auto"
        ):
            instructions.append(
                RepairInstruction(
                    chunk_id=candidate.chunk_id,
                    action=RepairAction.LANGUAGE_RETRY,
                    reason=RepairReason.LANGUAGE_UNCERTAINTY,
                    strategy_name="language_locked_retry",
                    parent_candidate_id=candidate.candidate_id,
                    audio_start=candidate.audio_start,
                    audio_end=candidate.audio_end,
                    temperature=0.0,
                    beam_size=max(1, retry_beam_size),
                    best_of=max(1, retry_best_of),
                    patience=1.0,
                    condition_on_previous_text=False,
                    initial_prompt=initial_prompt,
                    vad_filter=internal_vad_allowed,
                    language=candidate.evidence.expected_language,
                )
            )

        chunk_reason = _chunk_reason(reasons)
        if chunk_reason is not None and len(instructions) < max_chunk_repairs:
            strategy = (
                "anti_loop_retry"
                if chunk_reason is RepairReason.REPETITION
                else "quality_escalation_precise"
            )
            instructions.append(
                RepairInstruction(
                    chunk_id=candidate.chunk_id,
                    action=RepairAction.CHUNK_RETRY,
                    reason=chunk_reason,
                    strategy_name=strategy,
                    parent_candidate_id=candidate.candidate_id,
                    audio_start=candidate.audio_start,
                    audio_end=candidate.audio_end,
                    temperature=0.2 if chunk_reason is RepairReason.REPETITION else 0.0,
                    beam_size=max(1, retry_beam_size),
                    best_of=max(1, retry_best_of),
                    patience=1.0,
                    condition_on_previous_text=False,
                    initial_prompt="" if chunk_reason is RepairReason.REPETITION else initial_prompt,
                    vad_filter=internal_vad_allowed,
                )
            )

        if len(instructions) < max_chunk_repairs and chunk_reason is not None:
            instructions.append(
                RepairInstruction(
                    chunk_id=candidate.chunk_id,
                    action=RepairAction.CHUNK_RETRY,
                    reason=chunk_reason,
                    strategy_name="anti_loop_temperature",
                    parent_candidate_id=candidate.candidate_id,
                    audio_start=candidate.audio_start,
                    audio_end=candidate.audio_end,
                    temperature=0.2,
                    beam_size=max(1, retry_beam_size),
                    best_of=max(1, retry_best_of),
                    patience=1.0,
                    condition_on_previous_text=False,
                    initial_prompt="",
                    vad_filter=internal_vad_allowed,
                )
            )
        return tuple(instructions[:max_chunk_repairs])

    @staticmethod
    def slice_reason(candidate: RepairCandidate) -> RepairReason | None:
        reasons = set(_ordered_reasons(candidate))
        if RepairReason.LOCALIZED_DEFECT in reasons:
            return RepairReason.LOCALIZED_DEFECT
        if RepairReason.LANGUAGE_UNCERTAINTY in reasons:
            return RepairReason.LANGUAGE_UNCERTAINTY
        if RepairReason.LOW_CONFIDENCE in reasons:
            return RepairReason.LOW_CONFIDENCE
        if RepairReason.HALLUCINATION_PATTERN in reasons:
            return RepairReason.HALLUCINATION_PATTERN
        return None


def _ordered_reasons(candidate: RepairCandidate) -> tuple[RepairReason, ...]:
    flags = set(candidate.evidence.quality_flags)
    reasons: list[RepairReason] = []
    if candidate.reason is not RepairReason.NONE:
        reasons.append(candidate.reason)
    if "language_drift_risk" in flags or "unexpected_script" in flags:
        reasons.append(RepairReason.LANGUAGE_UNCERTAINTY)
    if "micro_rescue_candidate" in flags:
        reasons.append(RepairReason.LOCALIZED_DEFECT)
    if candidate.evidence.repetition_ratio >= 0.18:
        reasons.append(RepairReason.REPETITION)
    if candidate.evidence.hallucination_flags:
        reasons.append(RepairReason.HALLUCINATION_PATTERN)
    if candidate.evidence.avg_logprob is not None and candidate.evidence.avg_logprob < -0.95:
        reasons.append(RepairReason.LOW_CONFIDENCE)
    if candidate.evidence.speech_expected and not candidate.evidence.text_present:
        reasons.append(RepairReason.EMPTY_WITH_EXPECTED_SPEECH)
    return tuple(dict.fromkeys(reasons))


def _chunk_reason(reasons: set[RepairReason]) -> RepairReason | None:
    for reason in (
        RepairReason.REPETITION,
        RepairReason.HALLUCINATION_PATTERN,
        RepairReason.EMPTY_WITH_EXPECTED_SPEECH,
        RepairReason.LOW_CONFIDENCE,
    ):
        if reason in reasons:
            return reason
    return None
