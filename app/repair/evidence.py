from __future__ import annotations

from app.core.models import (
    ChunkQualityAudioFeatures,
    QualityDecision,
    QualityDecisionStatus,
    TranscriptSegment,
)
from app.repair.contracts import (
    RepairEvidence,
    RepairEvidenceCategory,
    RepairOutcome,
    RepairReason,
)
from app.repair.repetition import RepetitionKind, analyze_repetition

EVIDENCE_VERSION = "repair-evidence-v2"

_HALLUCINATION_FLAGS = {
    "possible_no_speech_hallucination",
    "high_compression_ratio",
    "silence_drop_candidate",
}
_REPETITION_FLAGS = {"repetition_loop", "repeated_ngram"}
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


def build_repair_evidence(
    segments: list[TranscriptSegment] | tuple[TranscriptSegment, ...],
    decision: QualityDecision,
    features: ChunkQualityAudioFeatures,
) -> RepairEvidence:
    text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
    quality_flags = sorted(
        {flag for segment in segments for flag in segment.quality_flags}
        | set(decision.flags)
    )
    speech_expected = features.speech_window_count > 0 or features.speech_duration >= 0.18
    hallucination_flags = tuple(
        sorted(flag for flag in quality_flags if flag in _HALLUCINATION_FLAGS)
    )
    timestamp_flags = tuple(sorted(flag for flag in quality_flags if flag in _TIMESTAMP_FLAGS))
    boundary_flags = tuple(sorted(flag for flag in quality_flags if flag in _BOUNDARY_FLAGS))
    repetition = analyze_repetition(
        text,
        compression_ratio=decision.compression_ratio,
        avg_logprob=decision.avg_logprob,
        timestamp_flags=timestamp_flags,
        legacy_flags=tuple(flag for flag in quality_flags if flag in _REPETITION_FLAGS),
    )

    categories = _evidence_categories(
        speech_expected=speech_expected,
        text_present=bool(text),
        decision=decision,
        repetition_kind=repetition.kind,
        hallucination_flags=hallucination_flags,
        timestamp_flags=timestamp_flags,
        boundary_flags=boundary_flags,
        quality_flags=tuple(quality_flags),
        expected_language=features.expected_language,
        detected_language=decision.detected_language or features.detected_language,
    )
    independent_signals = _independent_signal_count(
        categories=categories,
        decision=decision,
        repetition_kind=repetition.kind,
    )

    legacy_ratio = max(
        float(decision.repetition_score or 0.0),
        float(decision.ngram_repetition_score or 0.0),
        repetition.unigram_repetition_ratio,
        repetition.repeated_ngram_ratio,
    )
    supporting = tuple(
        dict.fromkeys(
            (*repetition.supporting_signals, *_general_supporting_signals(decision, categories))
        )
    )
    opposing = tuple(
        dict.fromkeys((*repetition.opposing_signals, *_general_opposing_signals(decision)))
    )

    return RepairEvidence(
        speech_expected=speech_expected,
        text_present=bool(text),
        avg_logprob=decision.avg_logprob,
        no_speech_probability=decision.no_speech_prob,
        compression_ratio=decision.compression_ratio,
        repetition_ratio=round(legacy_ratio, 6),
        language_probability=decision.language_probability,
        token_count=repetition.token_count,
        duration_seconds=max(0.0, features.chunk_duration),
        quality_score=max(0, min(100, int(decision.score))),
        expected_language=features.expected_language,
        detected_language=decision.detected_language or features.detected_language,
        hallucination_flags=hallucination_flags,
        timestamp_flags=timestamp_flags,
        boundary_flags=boundary_flags,
        quality_flags=tuple(quality_flags),
        evidence_version=EVIDENCE_VERSION,
        categories=tuple(category.value for category in categories),
        decoder_loop_score=repetition.decoder_loop_score,
        natural_repetition_score=repetition.natural_repetition_score,
        unigram_repetition_ratio=repetition.unigram_repetition_ratio,
        repeated_ngram_ratio=repetition.repeated_ngram_ratio,
        repeated_span_ratio=repetition.repeated_span_ratio,
        context_progression_ratio=repetition.context_progression_ratio,
        lexical_diversity=repetition.lexical_diversity,
        max_cycle_repetitions=repetition.max_cycle_repetitions,
        cycle_token_count=repetition.cycle_token_count,
        repeated_cycle=repetition.repeated_cycle,
        independent_signal_count=independent_signals,
        supporting_signals=supporting,
        opposing_signals=opposing,
    )


def infer_repair_reasons(
    evidence: RepairEvidence,
    decision: QualityDecision | None = None,
) -> tuple[RepairReason, ...]:
    categories = {str(item) for item in evidence.categories}
    reasons: list[RepairReason] = []

    if RepairEvidenceCategory.CONFIRMED_SILENCE.value in categories:
        reasons.append(RepairReason.CONFIRMED_SILENCE)
    if RepairEvidenceCategory.POSSIBLE_DELETION.value in categories:
        reasons.append(RepairReason.EMPTY_WITH_EXPECTED_SPEECH)
    if RepairEvidenceCategory.DECODER_LOOP.value in categories:
        reasons.append(RepairReason.REPETITION)
    elif RepairEvidenceCategory.NATURAL_REPETITION.value in categories:
        reasons.append(RepairReason.NATURAL_REPETITION)
    if RepairEvidenceCategory.HALLUCINATION_RISK.value in categories:
        reasons.append(RepairReason.HALLUCINATION_PATTERN)
    if RepairEvidenceCategory.LANGUAGE_INSTABILITY.value in categories:
        reasons.append(RepairReason.LANGUAGE_UNCERTAINTY)
    if evidence.timestamp_flags:
        reasons.append(RepairReason.TIMESTAMP_ANOMALY)
    if RepairEvidenceCategory.BOUNDARY_DAMAGE.value in categories:
        reasons.append(RepairReason.BOUNDARY_DEFECT)
    if RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY.value in categories:
        reasons.append(RepairReason.LOW_CONFIDENCE)
    if set(evidence.quality_flags) & {"micro_rescue_candidate", "language_drift_risk"}:
        reasons.append(RepairReason.LOCALIZED_DEFECT)
    if (
        RepairEvidenceCategory.INSUFFICIENT_EVIDENCE.value in categories
        and not reasons
    ):
        reasons.append(RepairReason.INSUFFICIENT_EVIDENCE)

    if not reasons:
        reasons.append(RepairReason.NONE)
    return tuple(dict.fromkeys(reasons))


def classify_repair_outcome(
    evidence: RepairEvidence,
    decision: QualityDecision | None = None,
) -> RepairOutcome:
    reasons = infer_repair_reasons(evidence, decision)
    categories = {str(item) for item in evidence.categories}

    if RepairEvidenceCategory.CONFIRMED_SILENCE.value in categories:
        return RepairOutcome.CONFIRMED_SILENCE
    if RepairReason.LANGUAGE_UNCERTAINTY in reasons:
        return RepairOutcome.NEEDS_LANGUAGE_RETRY
    if RepairReason.LOCALIZED_DEFECT in reasons:
        return RepairOutcome.NEEDS_SLICE_REPAIR
    if RepairEvidenceCategory.DECODER_LOOP.value in categories:
        return RepairOutcome.NEEDS_CHUNK_REPAIR
    if RepairEvidenceCategory.POSSIBLE_DELETION.value in categories:
        return RepairOutcome.NEEDS_CHUNK_REPAIR
    if RepairEvidenceCategory.HALLUCINATION_RISK.value in categories:
        return RepairOutcome.NEEDS_CHUNK_REPAIR
    if RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY.value in categories:
        if evidence.independent_signal_count >= 2 or (
            evidence.avg_logprob is not None and evidence.avg_logprob <= -1.25
        ):
            return RepairOutcome.NEEDS_CHUNK_REPAIR
        return RepairOutcome.REVIEW_REQUIRED
    if evidence.timestamp_flags or RepairEvidenceCategory.BOUNDARY_DAMAGE.value in categories:
        return RepairOutcome.REVIEW_REQUIRED
    if decision is not None and str(decision.status) in {
        QualityDecisionStatus.REVIEW_ONLY.value,
        QualityDecisionStatus.MICRO_RESCUE_CANDIDATE.value,
    }:
        return RepairOutcome.REVIEW_REQUIRED
    # Natural rhetorical repetition and legacy retry flags without independent
    # acoustic evidence are safe to keep. The primary text remains auditable in
    # the report and shadow decision, but no extra decode is authorized.
    return RepairOutcome.ACCEPTED


def _evidence_categories(
    *,
    speech_expected: bool,
    text_present: bool,
    decision: QualityDecision,
    repetition_kind: RepetitionKind,
    hallucination_flags: tuple[str, ...],
    timestamp_flags: tuple[str, ...],
    boundary_flags: tuple[str, ...],
    quality_flags: tuple[str, ...],
    expected_language: str | None,
    detected_language: str | None,
) -> tuple[RepairEvidenceCategory, ...]:
    categories: list[RepairEvidenceCategory] = []
    flags = set(quality_flags)
    explicit_silence = str(decision.status) == QualityDecisionStatus.SILENCE_DROP.value
    asr_silence = bool(
        not text_present
        and decision.no_speech_prob is not None
        and decision.no_speech_prob >= 0.75
    )
    if (not speech_expected and (not text_present or asr_silence)) or (
        explicit_silence and (not text_present or asr_silence)
    ):
        categories.append(RepairEvidenceCategory.CONFIRMED_SILENCE)
    elif speech_expected and not text_present:
        categories.append(RepairEvidenceCategory.POSSIBLE_DELETION)

    if repetition_kind is RepetitionKind.DECODER_LOOP:
        categories.append(RepairEvidenceCategory.DECODER_LOOP)
    elif repetition_kind is RepetitionKind.NATURAL_REPETITION:
        categories.append(RepairEvidenceCategory.NATURAL_REPETITION)

    low_confidence_signals = 0
    if flags & _LOW_CONFIDENCE_FLAGS:
        low_confidence_signals += 1
    if decision.avg_logprob is not None and decision.avg_logprob <= -0.95:
        low_confidence_signals += 1
    if decision.score < 55:
        low_confidence_signals += 1
    if low_confidence_signals:
        categories.append(RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY)

    hallucination_signals = 0
    if hallucination_flags:
        hallucination_signals += 1
    if decision.compression_ratio is not None and decision.compression_ratio >= 2.35:
        hallucination_signals += 1
    if (
        text_present
        and decision.no_speech_prob is not None
        and decision.no_speech_prob >= 0.72
    ):
        hallucination_signals += 1
    if hallucination_signals >= 2:
        categories.append(RepairEvidenceCategory.HALLUCINATION_RISK)

    if (
        flags & _LANGUAGE_FLAGS
        or (
            expected_language
            and detected_language
            and detected_language not in {expected_language, "auto"}
        )
        or (
            decision.language_probability is not None
            and decision.language_probability < 0.58
            and text_present
        )
    ):
        categories.append(RepairEvidenceCategory.LANGUAGE_INSTABILITY)
    if boundary_flags or timestamp_flags:
        categories.append(RepairEvidenceCategory.BOUNDARY_DAMAGE)

    if (
        str(decision.status) == QualityDecisionStatus.NEEDS_RETRY.value
        and not categories
    ):
        categories.append(RepairEvidenceCategory.INSUFFICIENT_EVIDENCE)
    return tuple(dict.fromkeys(categories))


def _independent_signal_count(
    *,
    categories: tuple[RepairEvidenceCategory, ...],
    decision: QualityDecision,
    repetition_kind: RepetitionKind,
) -> int:
    groups = set()
    values = set(categories)
    if RepairEvidenceCategory.DECODER_LOOP in values:
        groups.add("structural_repetition")
    if RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY in values:
        groups.add("acoustic_confidence")
    if RepairEvidenceCategory.POSSIBLE_DELETION in values:
        groups.add("speech_coverage")
    if RepairEvidenceCategory.HALLUCINATION_RISK in values:
        groups.add("hallucination")
    if RepairEvidenceCategory.LANGUAGE_INSTABILITY in values:
        groups.add("language")
    if RepairEvidenceCategory.BOUNDARY_DAMAGE in values:
        groups.add("timeline")
    if RepairEvidenceCategory.CONFIRMED_SILENCE in values:
        groups.add("silence_agreement")
    if decision.compression_ratio is not None and decision.compression_ratio >= 2.35:
        groups.add("compression")
    if repetition_kind is RepetitionKind.DECODER_LOOP:
        groups.add("cycle_periodicity")
    return len(groups)


def _general_supporting_signals(
    decision: QualityDecision,
    categories: tuple[RepairEvidenceCategory, ...],
) -> tuple[str, ...]:
    signals: list[str] = []
    values = set(categories)
    if RepairEvidenceCategory.POSSIBLE_DELETION in values:
        signals.append("speech_expected_but_text_missing")
    if RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY in values:
        signals.append("acoustic_confidence_below_policy")
    if RepairEvidenceCategory.HALLUCINATION_RISK in values:
        signals.append("multiple_hallucination_signals")
    if RepairEvidenceCategory.LANGUAGE_INSTABILITY in values:
        signals.append("language_instability")
    if RepairEvidenceCategory.BOUNDARY_DAMAGE in values:
        signals.append("timeline_or_boundary_damage")
    if RepairEvidenceCategory.CONFIRMED_SILENCE in values:
        signals.append("independent_silence_agreement")
    return tuple(signals)


def _general_opposing_signals(decision: QualityDecision) -> tuple[str, ...]:
    signals: list[str] = []
    if decision.avg_logprob is not None and decision.avg_logprob > -0.60:
        signals.append("strong_primary_log_probability")
    if decision.compression_ratio is not None and decision.compression_ratio < 1.80:
        signals.append("normal_primary_compression")
    if decision.language_probability is not None and decision.language_probability >= 0.85:
        signals.append("stable_language_probability")
    if decision.score >= 90:
        signals.append("high_quality_gate_score")
    return tuple(signals)
