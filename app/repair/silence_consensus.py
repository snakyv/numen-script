from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from app.repair.contracts import RepairAction, RepairCandidate, RepairOutcome, RepairSelection
from app.repair.equivalence import CandidateEquivalence, classify_candidate_difference


@dataclass(frozen=True, slots=True)
class SilenceConsensusContext:
    """Independent acoustic context for a localized hallucination retry.

    The retry candidate alone cannot prove silence: Whisper may deterministically
    emit the same memorized phrase for both beam sizes.  This context carries the
    external VAD and detector evidence that is intentionally absent from the ASR
    candidate ranking contract.
    """

    detector_version: str
    risk_score: int
    vad_overlap_seconds: float | None
    vad_overlap_ratio: float | None
    chunk_tail_distance_seconds: float | None
    known_pattern: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SilenceConsensusVerdict:
    confirmed: bool
    explanation: str
    candidate_equivalence: str
    signals: tuple[str, ...] = ()
    context: SilenceConsensusContext | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "confirmed": self.confirmed,
            "explanation": self.explanation,
            "candidate_equivalence": self.candidate_equivalence,
            "signals": list(self.signals),
            "context": None if self.context is None else self.context.to_dict(),
        }


_CONSENSUS_EQUIVALENCE = {
    CandidateEquivalence.EXACT,
    CandidateEquivalence.TEXT_EQUIVALENT,
    CandidateEquivalence.PUNCTUATION_ONLY,
    CandidateEquivalence.NUMERICAL_FORMAT_ONLY,
}


def evaluate_silence_consensus(
    *,
    primary: RepairCandidate,
    retry: RepairCandidate,
    context: SilenceConsensusContext,
) -> SilenceConsensusVerdict:
    """Confirm silence only when independent evidence forms a strict consensus.

    This deliberately does not act as a generic phrase blacklist.  Text is
    removed only when all of the following agree: the dedicated hallucination
    guard, local external VAD, the primary decoder and an independently paid
    localized retry.  Any missing or contradictory signal leaves the original
    candidate reviewable.
    """

    difference = classify_candidate_difference(_candidate_text(primary), _candidate_text(retry))
    failures: list[str] = []

    if primary.action is not RepairAction.BASELINE_EVALUATION:
        failures.append("primary_is_not_localized_baseline")
    if retry.action is not RepairAction.SLICE_REPAIR:
        failures.append("retry_is_not_localized_slice")
    if retry.parent_candidate_id != primary.candidate_id:
        failures.append("retry_parent_mismatch")
    if context.known_pattern is None:
        failures.append("known_pattern_missing")
    if context.risk_score < 16:
        failures.append("detector_risk_below_consensus_threshold")
    if context.vad_overlap_ratio is None or context.vad_overlap_ratio > 0.05:
        failures.append("external_vad_does_not_confirm_silence")
    if context.vad_overlap_seconds is None or context.vad_overlap_seconds > 0.12:
        failures.append("external_vad_overlap_is_material")
    if context.chunk_tail_distance_seconds is None or context.chunk_tail_distance_seconds > 2.5:
        failures.append("candidate_is_not_at_decode_tail")
    if difference.equivalence not in _CONSENSUS_EQUIVALENCE:
        failures.append("retry_text_is_materially_different")

    before = primary.evidence
    after = retry.evidence
    if before.speech_expected or after.speech_expected:
        failures.append("speech_is_expected")
    if not before.text_present or not after.text_present:
        failures.append("textual_consensus_is_incomplete")
    if not before.hallucination_flags or not after.hallucination_flags:
        failures.append("decoder_hallucination_evidence_is_incomplete")
    if not _high_no_speech(before.no_speech_probability):
        failures.append("primary_no_speech_is_weak")
    if not _high_no_speech(after.no_speech_probability):
        failures.append("retry_no_speech_is_weak")
    if not _weak_log_probability(before.avg_logprob):
        failures.append("primary_log_probability_is_strong")
    if not _weak_log_probability(after.avg_logprob):
        failures.append("retry_log_probability_is_strong")
    if (
        before.no_speech_probability is not None
        and after.no_speech_probability is not None
        and after.no_speech_probability < before.no_speech_probability - 0.03
    ):
        failures.append("retry_materially_reduced_no_speech_probability")
    if (
        before.avg_logprob is not None
        and after.avg_logprob is not None
        and after.avg_logprob > before.avg_logprob + 0.08
    ):
        failures.append("retry_materially_improved_log_probability")

    if failures:
        return SilenceConsensusVerdict(
            confirmed=False,
            explanation="Silence consensus rejected: " + ", ".join(failures) + ".",
            candidate_equivalence=difference.equivalence.value,
            context=context,
        )

    signals = (
        "known_hallucination_pattern",
        "external_vad_silence",
        "primary_high_no_speech",
        "retry_high_no_speech",
        "equivalent_independent_retry",
        "weak_decoder_probability_consensus",
    )
    return SilenceConsensusVerdict(
        confirmed=True,
        explanation=(
            "Localized retry independently reproduced the same known hallucination while "
            "external VAD and both decoder passes agreed on silence."
        ),
        candidate_equivalence=difference.equivalence.value,
        signals=signals,
        context=context,
    )


def consensus_selection(
    *,
    retry: RepairCandidate,
    verdict: SilenceConsensusVerdict,
    candidates: tuple[RepairCandidate, ...],
) -> RepairSelection:
    if not verdict.confirmed:
        raise ValueError("A rejected silence consensus cannot become a terminal selection.")
    return RepairSelection(
        # The paid retry remains the selected evidence artifact.  Its raw text is
        # intentionally preserved for audit/replay while final_outcome instructs
        # the publisher to abstain from emitting that text.
        selected=retry,
        candidates=candidates,
        final_outcome=RepairOutcome.CONFIRMED_SILENCE,
        explanation=verdict.explanation,
        candidate_equivalence=verdict.candidate_equivalence,
        material_improvement=True,
        improvement_signals=verdict.signals,
    )


def _candidate_text(candidate: RepairCandidate) -> str:
    return " ".join(segment.text.strip() for segment in candidate.segments if segment.text.strip())


def _high_no_speech(value: float | None) -> bool:
    return value is not None and value >= 0.75


def _weak_log_probability(value: float | None) -> bool:
    return value is not None and value <= -0.70
