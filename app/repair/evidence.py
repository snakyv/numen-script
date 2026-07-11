from __future__ import annotations

import re
from collections import Counter

from app.core.models import (
    ChunkQualityAudioFeatures,
    QualityDecision,
    QualityDecisionStatus,
    TranscriptSegment,
)
from app.repair.contracts import RepairEvidence, RepairOutcome, RepairReason

_HALLUCINATION_FLAGS = {
    "possible_no_speech_hallucination",
    "high_compression_ratio",
    "repetition_loop",
    "repeated_ngram",
    "silence_drop_candidate",
    "language_drift_risk",
}
_TIMESTAMP_FLAGS = {
    "timestamp_anomaly",
    "invalid_timestamp",
    "non_monotonic_timestamp",
}
_BOUNDARY_FLAGS = {
    "boundary_duplicate",
    "boundary_truncation",
    "boundary_overlap_conflict",
}
_LOW_CONFIDENCE_FLAGS = {
    "low_confidence",
    "very_low_confidence",
    "weak_confidence",
    "orchestrator_danger",
}
_LANGUAGE_FLAGS = {
    "language_drift_risk",
    "unexpected_script",
    "language_uncertainty",
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[\wА-Яа-яЁёІіЇїЄєҐґ]+", text.lower())


def _repetition_ratio(tokens: list[str]) -> float:
    if len(tokens) < 2:
        return 0.0
    counts = Counter(tokens)
    repeated = sum(max(0, count - 1) for count in counts.values())
    unigram_ratio = repeated / max(1, len(tokens))
    trigrams = [tuple(tokens[index : index + 3]) for index in range(max(0, len(tokens) - 2))]
    if not trigrams:
        return round(unigram_ratio, 6)
    trigram_ratio = (len(trigrams) - len(set(trigrams))) / max(1, len(trigrams))
    return round(max(unigram_ratio, trigram_ratio), 6)


def build_repair_evidence(
    segments: list[TranscriptSegment] | tuple[TranscriptSegment, ...],
    decision: QualityDecision,
    features: ChunkQualityAudioFeatures,
) -> RepairEvidence:
    text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
    tokens = _tokenize(text)
    quality_flags = sorted(
        {
            flag
            for segment in segments
            for flag in segment.quality_flags
        }
        | set(decision.flags)
    )
    speech_expected = features.speech_window_count > 0 or features.speech_duration >= 0.18
    hallucination_flags = tuple(sorted(flag for flag in quality_flags if flag in _HALLUCINATION_FLAGS))
    timestamp_flags = tuple(sorted(flag for flag in quality_flags if flag in _TIMESTAMP_FLAGS))
    boundary_flags = tuple(sorted(flag for flag in quality_flags if flag in _BOUNDARY_FLAGS))
    repetition_ratio = max(
        float(decision.repetition_score or 0.0),
        float(decision.ngram_repetition_score or 0.0),
        _repetition_ratio(tokens),
    )
    return RepairEvidence(
        speech_expected=speech_expected,
        text_present=bool(text),
        avg_logprob=decision.avg_logprob,
        no_speech_probability=decision.no_speech_prob,
        compression_ratio=decision.compression_ratio,
        repetition_ratio=round(repetition_ratio, 6),
        language_probability=decision.language_probability,
        token_count=len(tokens),
        duration_seconds=max(0.0, features.chunk_duration),
        quality_score=max(0, min(100, int(decision.score))),
        expected_language=features.expected_language,
        detected_language=decision.detected_language or features.detected_language,
        hallucination_flags=hallucination_flags,
        timestamp_flags=timestamp_flags,
        boundary_flags=boundary_flags,
        quality_flags=tuple(quality_flags),
    )


def infer_repair_reasons(
    evidence: RepairEvidence,
    decision: QualityDecision | None = None,
) -> tuple[RepairReason, ...]:
    reasons: list[RepairReason] = []
    flags = set(evidence.quality_flags)

    if decision is not None and str(decision.status) == QualityDecisionStatus.SILENCE_DROP.value:
        reasons.append(RepairReason.CONFIRMED_SILENCE)
    if evidence.no_speech_probability is not None and evidence.no_speech_probability >= 0.62:
        reasons.append(RepairReason.HIGH_NO_SPEECH_PROBABILITY)
    if not evidence.text_present and evidence.speech_expected:
        reasons.append(RepairReason.EMPTY_WITH_EXPECTED_SPEECH)
    if evidence.repetition_ratio >= 0.18 or flags & {"repetition_loop", "repeated_ngram"}:
        reasons.append(RepairReason.REPETITION)
    if evidence.hallucination_flags:
        reasons.append(RepairReason.HALLUCINATION_PATTERN)
    if (
        flags & _LANGUAGE_FLAGS
        or (
            evidence.expected_language
            and evidence.detected_language
            and evidence.detected_language not in {evidence.expected_language, "auto"}
        )
        or (
            evidence.language_probability is not None
            and evidence.language_probability < 0.58
            and evidence.text_present
        )
    ):
        reasons.append(RepairReason.LANGUAGE_UNCERTAINTY)
    if evidence.timestamp_flags:
        reasons.append(RepairReason.TIMESTAMP_ANOMALY)
    if evidence.boundary_flags:
        reasons.append(RepairReason.BOUNDARY_DEFECT)
    if flags & _LOW_CONFIDENCE_FLAGS or (
        evidence.avg_logprob is not None and evidence.avg_logprob < -0.95
    ):
        reasons.append(RepairReason.LOW_CONFIDENCE)
    if flags & {"micro_rescue_candidate", "language_drift_risk"}:
        reasons.append(RepairReason.LOCALIZED_DEFECT)

    if not reasons:
        reasons.append(RepairReason.NONE)
    return tuple(dict.fromkeys(reasons))


def classify_repair_outcome(
    evidence: RepairEvidence,
    decision: QualityDecision | None = None,
) -> RepairOutcome:
    reasons = infer_repair_reasons(evidence, decision)
    explicit_silence = bool(
        decision is not None
        and str(decision.status) == QualityDecisionStatus.SILENCE_DROP.value
    )
    segmentation_silence = not evidence.speech_expected
    asr_silence = bool(
        not evidence.text_present
        and evidence.no_speech_probability is not None
        and evidence.no_speech_probability >= 0.75
    )

    # Confirmed silence requires agreement across independent subsystems:
    # segmentation + ASR, or an explicit quality-gate silence decision + ASR.
    # Empty text and no_speech_probability alone are correlated outputs from
    # the same decoder and therefore do not constitute independent evidence.
    if (segmentation_silence and (not evidence.text_present or asr_silence)) or (
        explicit_silence and (not evidence.text_present or asr_silence)
    ):
        return RepairOutcome.CONFIRMED_SILENCE
    if RepairReason.LANGUAGE_UNCERTAINTY in reasons:
        return RepairOutcome.NEEDS_LANGUAGE_RETRY
    if RepairReason.LOCALIZED_DEFECT in reasons:
        return RepairOutcome.NEEDS_SLICE_REPAIR
    if any(
        reason in reasons
        for reason in (
            RepairReason.LOW_CONFIDENCE,
            RepairReason.REPETITION,
            RepairReason.HALLUCINATION_PATTERN,
            RepairReason.EMPTY_WITH_EXPECTED_SPEECH,
            RepairReason.HIGH_NO_SPEECH_PROBABILITY,
        )
    ):
        return RepairOutcome.NEEDS_CHUNK_REPAIR
    if any(reason in reasons for reason in (RepairReason.TIMESTAMP_ANOMALY, RepairReason.BOUNDARY_DEFECT)):
        return RepairOutcome.REVIEW_REQUIRED
    if decision is not None and str(decision.status) in {
        QualityDecisionStatus.REVIEW_ONLY.value,
        QualityDecisionStatus.MICRO_RESCUE_CANDIDATE.value,
    }:
        return RepairOutcome.REVIEW_REQUIRED
    return RepairOutcome.ACCEPTED
