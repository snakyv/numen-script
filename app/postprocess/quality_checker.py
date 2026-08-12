from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from app.core.models import (
    AudioQualityReport,
    ChunkQualityAudioFeatures,
    MicroRescueCandidate,
    QualityDecision,
    QualityDecisionStatus,
    QualityGateSeverity,
    QualityIssue,
    QualityIssueSeverity,
    TargetLanguagePolicy,
    TranscriptSegment,
)
from app.repair.contracts import TranscriptQualityState

HALLUCINATION_FLAGS = {
    "possible_no_speech_hallucination",
    "high_compression_ratio",
    "too_much_text_for_duration",
    "repetition_risk",
    "ngram_repetition_risk",
    "language_drift_risk",
    "context_poisoning_risk",
    "silence_drop_candidate",
    "micro_rescue_candidate",
    "cpu_hallucination_rescue_candidate",
    "micro_rescue_dropped_hallucination",
}

LOW_CONFIDENCE_FLAGS = {
    "low_confidence",
    "low_word_confidence",
}

WARNING_FLAGS = {
    "low_confidence",
    "low_word_confidence",
    "possible_no_speech_hallucination",
    "high_compression_ratio",
    "too_much_text_for_duration",
    "length_duration_mismatch",
    "repetition_risk",
    "ngram_repetition_risk",
    "language_drift_risk",
    "context_poisoning_risk",
    "very_short_segment",
    "very_long_segment",
    "orchestrator_retry_used",
    "orchestrator_retry_not_better",
    "orchestrator_danger",
    "micro_rescue_candidate",
    "cpu_hallucination_rescue_candidate",
    "micro_rescue_rejected",
}

RETRY_FLAGS = {
    "low_confidence",
    "low_word_confidence",
    "possible_no_speech_hallucination",
    "high_compression_ratio",
    "too_much_text_for_duration",
    "length_duration_mismatch",
    "repetition_risk",
    "ngram_repetition_risk",
    "language_drift_risk",
    "context_poisoning_risk",
    "orchestrator_danger",
    "micro_rescue_candidate",
    "cpu_hallucination_rescue_candidate",
    "micro_rescue_rejected",
}

_WORD_RE = re.compile(r"[\wА-Яа-яЁёІіЇїЄєҐґ]+", re.UNICODE)
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁёІіЇїЄєҐґ]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")

_LANG_SCRIPT_HINTS: dict[str, set[str]] = {
    "ru": {"cyrillic"},
    "uk": {"cyrillic"},
    "bg": {"cyrillic"},
    "sr": {"cyrillic", "latin"},
    "pl": {"latin"},
    "en": {"latin"},
    "es": {"latin"},
    "fr": {"latin"},
    "de": {"latin"},
    "it": {"latin"},
    "pt": {"latin"},
    "nl": {"latin"},
    "ja": {"cjk"},
    "zh": {"cjk"},
    "ko": {"cjk"},
    "ar": {"arabic"},
}


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _repetition_score(text: str) -> float:
    words = _tokens(text)

    if len(words) < 8:
        return 0.0

    counts = Counter(words)
    return counts.most_common(1)[0][1] / len(words)


def _ngram_repetition_score(text: str, *, n: int = 3) -> float:
    words = _tokens(text)
    if len(words) < n * 3:
        return 0.0

    ngrams = [tuple(words[idx : idx + n]) for idx in range(0, len(words) - n + 1)]
    if not ngrams:
        return 0.0

    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(ngrams)


def _mean_word_probability(segment: TranscriptSegment) -> float | None:
    probabilities = [word.probability for word in segment.words if word.probability is not None]
    if not probabilities:
        return None
    return sum(probabilities) / len(probabilities)


def _chars_per_second(segment: TranscriptSegment) -> float:
    return len(segment.text or "") / max(segment.duration, 0.1)


def _word_count(text: str) -> int:
    return len(_tokens(text))


def _aggregate_text(segments: Iterable[TranscriptSegment]) -> str:
    return " ".join(segment.text.strip() for segment in segments if segment.text and segment.text.strip()).strip()


def _weighted_avg(values: Iterable[tuple[float | None, float]]) -> float | None:
    total_weight = 0.0
    total = 0.0
    for value, weight in values:
        if value is None:
            continue
        safe_weight = max(0.05, float(weight))
        total += float(value) * safe_weight
        total_weight += safe_weight
    if total_weight <= 0:
        return None
    return total / total_weight


def _max_optional(values: Iterable[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None]
    return max(valid) if valid else None


def _dominant_script(text: str) -> str | None:
    counts = {
        "cyrillic": len(_CYRILLIC_RE.findall(text)),
        "latin": len(_LATIN_RE.findall(text)),
        "cjk": len(_CJK_RE.findall(text)),
        "arabic": len(_ARABIC_RE.findall(text)),
    }
    script, count = max(counts.items(), key=lambda item: item[1])
    return script if count >= 4 else None




def dominant_script(text: str) -> str | None:
    """Return the dominant writing system for language-policy checks."""

    return _dominant_script(text)


def expected_scripts_for_language(language: str | None) -> tuple[str, ...]:
    """Return expected scripts for a Whisper language code."""

    if not language:
        return ()
    return tuple(sorted(_LANG_SCRIPT_HINTS.get(language.lower().strip(), set())))


def build_target_language_policy(
    file_language: str | None,
    language_probability: float | None,
    *,
    strict: bool = False,
) -> TargetLanguagePolicy:
    """Create a soft file-level language policy for micro-rescue.

    The policy is disabled for `auto`/unknown languages or languages without a
    script hint. This avoids over-correcting genuinely multilingual files.
    """

    normalized = (file_language or "").lower().strip() or None
    if normalized == "auto":
        normalized = None
    scripts = expected_scripts_for_language(normalized)
    return TargetLanguagePolicy(
        file_language=normalized,
        language_probability=language_probability,
        expected_scripts=scripts,
        min_language_probability=0.68,
        strict=strict,
    )


def _script_mismatch(text: str, policy: TargetLanguagePolicy) -> tuple[bool, str | None]:
    script = dominant_script(text)
    if not script or not policy.expected_scripts:
        return False, script
    return script not in set(policy.expected_scripts), script


def evaluate_micro_rescue_candidate(
    segment: TranscriptSegment,
    policy: TargetLanguagePolicy,
    *,
    max_segment_seconds: float = 4.5,
) -> MicroRescueCandidate | None:
    """Return a surgical rescue candidate for suspicious short language drift.

    This intentionally combines multiple weak signals. A short English phrase in
    a Russian file is REVIEW_ONLY when it is a common utterance; it becomes a
    micro-rescue candidate only when script drift is paired with weak confidence,
    elevated no-speech probability, or prior orchestrator language-drift flags.
    """

    text = (segment.text or "").strip()
    if not text or not policy.enabled:
        return None
    if segment.duration <= 0 or segment.duration > max_segment_seconds:
        return None

    mismatch, script = _script_mismatch(text, policy)
    if not mismatch:
        return None

    # Common short code-switching phrases are protected. Other short foreign-
    # script fragments remain eligible because these are exactly where Whisper
    # often hallucinates language drift on noise/silence.
    if _looks_like_common_short_utterance(text):
        return None

    flags = set(segment.quality_flags)
    avg_logprob = segment.avg_logprob
    no_speech_prob = segment.no_speech_prob

    reasons: list[str] = [
        f"dominant_script={script} does not match expected={list(policy.expected_scripts)}",
    ]
    risk_score = 5

    if avg_logprob is not None and avg_logprob < -0.85:
        reasons.append(f"avg_logprob={avg_logprob:.3f} is weak for a short foreign-script segment")
        risk_score += 4
    if no_speech_prob is not None and no_speech_prob > 0.25:
        reasons.append(f"no_speech_prob={no_speech_prob:.3f} is elevated")
        risk_score += 3
    if "language_drift_risk" in flags or "orchestrator_review" in flags:
        reasons.append("upstream quality gate already flagged language drift/review")
        risk_score += 4
    if len(_tokens(text)) <= 4:
        reasons.append("very short segment: cheap surgical rescue is safe")
        risk_score += 2

    # Do not spend micro-rescue on mild, confident code switching.
    if risk_score < 9:
        return None

    return MicroRescueCandidate(
        segment_id=segment.id,
        start=segment.start,
        end=segment.end,
        text=text,
        reasons=reasons,
        risk_score=risk_score,
        dominant_script=script,
        detected_language=None,
        language_probability=policy.language_probability,
    )


def _language_drift_issue(text: str, features: ChunkQualityAudioFeatures) -> QualityIssue | None:
    detected = (features.detected_language or "").lower().strip()
    expected = (features.expected_language or "").lower().strip()
    previous = (features.previous_language or "").lower().strip()
    probability = features.language_probability

    if not text.strip():
        return None

    # If the model itself reports unstable language on a non-empty chunk, treat it
    # as a retry signal rather than as a hard failure. Language IDs can be noisy on
    # short utterances, so we require either low probability or disagreement with
    # a known expected/previous language.
    if expected and expected != "auto" and detected and detected != expected and (probability is None or probability < 0.62):
        return QualityIssue(
            code="language_drift_risk",
            severity=QualityIssueSeverity.WARNING,
            message=f"Detected language drift: expected={expected}, detected={detected}, probability={probability}.",
            score_delta=18,
        )

    if previous and detected and detected != previous and (probability is None or probability < 0.55):
        return QualityIssue(
            code="language_drift_risk",
            severity=QualityIssueSeverity.WARNING,
            message=f"Language changed from previous clean chunk: previous={previous}, detected={detected}.",
            score_delta=14,
        )

    dominant_script = _dominant_script(text)
    explicit_scripts = set(features.expected_scripts or ())
    expected_scripts = explicit_scripts or _LANG_SCRIPT_HINTS.get(expected) or _LANG_SCRIPT_HINTS.get(previous) or set()
    if dominant_script and expected_scripts and dominant_script not in expected_scripts:
        return QualityIssue(
            code="language_drift_risk",
            severity=QualityIssueSeverity.WARNING,
            message=(
                f"Dominant script changed to {dominant_script}; expected one of {sorted(expected_scripts)}"
                + (f" via {features.language_policy_source}." if features.language_policy_source else ".")
            ),
            score_delta=14,
        )

    return None


def segment_risk_score(segment: TranscriptSegment) -> int:
    """Lower is better. Used by retry replacement and orchestration ranking."""
    flags = set(segment.quality_flags)
    score = 0

    for flag in flags:
        if flag in HALLUCINATION_FLAGS:
            score += 9
        elif flag in LOW_CONFIDENCE_FLAGS:
            score += 5
        elif flag in WARNING_FLAGS:
            score += 3
        else:
            score += 1

    if segment.avg_logprob is not None and segment.avg_logprob < -1.0:
        score += int(abs(segment.avg_logprob + 1.0) * 3)

    if segment.no_speech_prob is not None and segment.no_speech_prob > 0.75:
        score += int((segment.no_speech_prob - 0.75) * 20)

    if segment.compression_ratio is not None and segment.compression_ratio > 2.4:
        score += int((segment.compression_ratio - 2.4) * 5)

    if _ngram_repetition_score(segment.text) > 0.22:
        score += 8

    return score


def is_retry_candidate(segment: TranscriptSegment) -> bool:
    if not segment.text.strip():
        return False

    if segment.duration < 0.45:
        return False

    return any(flag in RETRY_FLAGS for flag in segment.quality_flags)


def _looks_like_short_real_speech(text: str) -> bool:
    """Protect common short utterances from over-eager realtime retries."""

    words = _tokens(text)
    if not words or len(words) > 5:
        return False
    normalized = " ".join(words)
    common = {
        "thank you",
        "thanks",
        "all right",
        "alright",
        "ok",
        "okay",
        "yes",
        "no",
        "hello",
        "hi",
        "ну да",
        "да",
        "нет",
        "ладно",
        "хорошо",
        "спасибо",
        "ага",
        "угу",
    }
    if normalized in common:
        return True
    # Short real phrases often have sane density and no repetition.
    return len(words) <= 4 and _repetition_score(text) < 0.34 and _ngram_repetition_score(text) == 0.0




def _looks_like_common_short_utterance(text: str) -> bool:
    words = _tokens(text)
    normalized = " ".join(words)
    return normalized in {
        "thank you",
        "thanks",
        "all right",
        "alright",
        "ok",
        "okay",
        "yes",
        "no",
        "hello",
        "hi",
        "ну да",
        "да",
        "нет",
        "ладно",
        "хорошо",
        "спасибо",
        "ага",
        "угу",
    }


def evaluate_chunk_quality(
    segments: list[TranscriptSegment],
    audio_features: ChunkQualityAudioFeatures,
) -> QualityDecision:
    """Severity-aware realtime quality gate.

    This gate is intentionally conservative about expensive retries. It separates
    review-worthy warnings from danger-level hallucination signals so
    realtime_quality can stay fast: REVIEW_ONLY is accepted with flags, while
    NEEDS_RETRY spends budget only when the combined evidence is strong.
    """

    text = _aggregate_text(segments)
    total_duration = max(0.001, sum(segment.duration for segment in segments) or audio_features.chunk_duration)
    word_count = _word_count(text)
    chars_per_second = len(text) / max(total_duration, 0.1)
    words_per_second = word_count / max(total_duration, 0.1)
    avg_logprob = _weighted_avg((segment.avg_logprob, segment.duration) for segment in segments)
    no_speech_prob = _max_optional(segment.no_speech_prob for segment in segments)
    compression_ratio = _max_optional(segment.compression_ratio for segment in segments)
    repetition_score = _repetition_score(text)
    ngram_repetition_score = _ngram_repetition_score(text)
    short_real_speech = _looks_like_short_real_speech(text)

    issues: list[QualityIssue] = []

    def add_issue(code: str, severity: QualityIssueSeverity, message: str, score_delta: int) -> None:
        issues.append(QualityIssue(code=code, severity=severity, message=message, score_delta=score_delta))

    if not segments or not text.strip():
        if audio_features.speech_ratio < 0.02:
            add_issue("empty_silence", QualityIssueSeverity.INFO, "No text decoded from a near-silent chunk.", 0)
            return QualityDecision(
                status=QualityDecisionStatus.PASS,
                severity=QualityGateSeverity.PASS,
                score=100,
                reasons=["empty_near_silence"],
                flags=[],
                issues=issues,
                detected_language=audio_features.detected_language,
                language_probability=audio_features.language_probability,
            )
        add_issue("empty_decode", QualityIssueSeverity.WARNING, "Chunk has VAD speech activity but ASR returned no text.", 10)

    # Confidence signals. A single weak signal is REVIEW_ONLY; combinations move to danger.
    if avg_logprob is not None and avg_logprob < -1.15:
        add_issue("low_confidence", QualityIssueSeverity.WARNING, f"avg_logprob={avg_logprob:.3f} is low.", 12)
    elif avg_logprob is not None and avg_logprob < -0.95:
        add_issue("borderline_confidence", QualityIssueSeverity.INFO, f"avg_logprob={avg_logprob:.3f} is borderline.", 4)

    if no_speech_prob is not None:
        if no_speech_prob > 0.82 and audio_features.speech_ratio < 0.18 and not short_real_speech:
            add_issue(
                "possible_no_speech_hallucination",
                QualityIssueSeverity.DANGER,
                f"no_speech_prob={no_speech_prob:.3f} with low speech_ratio={audio_features.speech_ratio:.3f}.",
                28,
            )
        elif no_speech_prob > 0.62 and not short_real_speech:
            add_issue(
                "possible_no_speech_hallucination",
                QualityIssueSeverity.WARNING,
                f"no_speech_prob={no_speech_prob:.3f} is elevated.",
                10,
            )

    if avg_logprob is not None and no_speech_prob is not None:
        if avg_logprob < -1.0 and no_speech_prob > 0.68 and not short_real_speech:
            add_issue(
                "low_confidence_on_probable_silence",
                QualityIssueSeverity.DANGER,
                f"Low confidence on probable silence: avg_logprob={avg_logprob:.3f}, no_speech_prob={no_speech_prob:.3f}.",
                30,
            )
        elif avg_logprob < -0.85 and no_speech_prob > 0.55 and audio_features.speech_ratio < 0.28 and not short_real_speech:
            add_issue(
                "borderline_silence_hallucination",
                QualityIssueSeverity.WARNING,
                "Weak ASR confidence and elevated silence probability on a short/quiet chunk.",
                12,
            )

    if compression_ratio is not None:
        if compression_ratio > 2.6:
            add_issue("high_compression_ratio", QualityIssueSeverity.DANGER, f"compression_ratio={compression_ratio:.3f} is very high.", 24)
        elif compression_ratio > 2.25:
            add_issue("high_compression_ratio", QualityIssueSeverity.WARNING, f"compression_ratio={compression_ratio:.3f} is elevated.", 12)

    if repetition_score > 0.42:
        add_issue("repetition_risk", QualityIssueSeverity.DANGER, f"Single-token repetition score={repetition_score:.3f}.", 24)
    elif repetition_score > 0.34:
        add_issue("repetition_risk", QualityIssueSeverity.WARNING, f"Single-token repetition score={repetition_score:.3f}.", 12)

    if ngram_repetition_score > 0.30:
        add_issue("ngram_repetition_risk", QualityIssueSeverity.DANGER, f"Repeated 3-gram score={ngram_repetition_score:.3f}.", 26)
    elif ngram_repetition_score > 0.20:
        add_issue("ngram_repetition_risk", QualityIssueSeverity.WARNING, f"Repeated 3-gram score={ngram_repetition_score:.3f}.", 12)

    if words_per_second > 9.0 or chars_per_second > 62:
        add_issue(
            "length_duration_mismatch",
            QualityIssueSeverity.DANGER,
            f"Text density is implausible: {words_per_second:.2f} words/s, {chars_per_second:.2f} chars/s.",
            26,
        )
    elif (words_per_second > 6.7 or chars_per_second > 44) and not short_real_speech:
        add_issue(
            "length_duration_mismatch",
            QualityIssueSeverity.WARNING,
            f"Text density is high: {words_per_second:.2f} words/s, {chars_per_second:.2f} chars/s.",
            12,
        )

    if 0 < audio_features.speech_ratio < 0.045 and word_count >= 6:
        add_issue("silence_drop_candidate", QualityIssueSeverity.DANGER, f"Chunk is almost silent but generated {word_count} words.", 32)

    language_issue = _language_drift_issue(text, audio_features)
    micro_rescue_candidate = False
    if language_issue is not None:
        # Short common phrases are often code-switching or UI/game speech. Keep
        # them review-only unless combined with strong silence/confidence signals.
        if short_real_speech and language_issue.severity == QualityIssueSeverity.WARNING:
            language_issue.score_delta = min(language_issue.score_delta, 6)
        issues.append(language_issue)

        policy = build_target_language_policy(
            audio_features.expected_language or audio_features.previous_language,
            audio_features.language_probability,
        )
        if audio_features.expected_scripts:
            policy.expected_scripts = tuple(audio_features.expected_scripts)
        mismatch, _script = _script_mismatch(text, policy)
        if (
            policy.enabled
            and mismatch
            and total_duration <= 4.5
            and not short_real_speech
            and (
                (avg_logprob is not None and avg_logprob < -0.85)
                or (no_speech_prob is not None and no_speech_prob > 0.25)
                or (audio_features.language_probability is None or audio_features.language_probability < 0.68)
            )
        ):
            micro_rescue_candidate = True
            add_issue(
                "micro_rescue_candidate",
                QualityIssueSeverity.WARNING,
                "Short language-drift segment selected for realtime micro-rescue.",
                6,
            )

    danger_count = sum(1 for issue in issues if issue.severity == QualityIssueSeverity.DANGER)
    warning_count = sum(1 for issue in issues if issue.severity == QualityIssueSeverity.WARNING)
    score = max(0, 100 - sum(issue.score_delta for issue in issues))
    flags = sorted({issue.code for issue in issues if issue.severity != QualityIssueSeverity.INFO})

    silence_drop = (
        bool(text)
        and audio_features.speech_ratio < 0.045
        and not short_real_speech
        and (
            (no_speech_prob is not None and no_speech_prob > 0.82)
            or any(issue.code == "silence_drop_candidate" for issue in issues)
        )
        and (avg_logprob is None or avg_logprob < -0.85)
    )

    # Strong combined danger: not every warning should spend beam-search budget.
    combined_danger = (
        danger_count > 0
        or score < 68
        or (
            warning_count >= 2
            and not short_real_speech
            and (
                (no_speech_prob is not None and no_speech_prob > 0.55)
                or (avg_logprob is not None and avg_logprob < -0.95)
            )
        )
    )

    if silence_drop:
        status = QualityDecisionStatus.SILENCE_DROP
        severity = QualityGateSeverity.SILENCE_DROP
    elif micro_rescue_candidate and not combined_danger:
        status = QualityDecisionStatus.MICRO_RESCUE_CANDIDATE
        severity = QualityGateSeverity.MICRO_RESCUE_CANDIDATE
    elif combined_danger:
        status = QualityDecisionStatus.NEEDS_RETRY
        severity = QualityGateSeverity.NEEDS_RETRY
    elif warning_count > 0 or score < 88:
        status = QualityDecisionStatus.REVIEW_ONLY
        severity = QualityGateSeverity.REVIEW_ONLY
    else:
        status = QualityDecisionStatus.PASS
        severity = QualityGateSeverity.PASS

    return QualityDecision(
        status=status,
        severity=severity,
        score=score,
        reasons=[issue.message for issue in issues],
        flags=flags,
        issues=issues,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        compression_ratio=compression_ratio,
        detected_language=audio_features.detected_language,
        language_probability=audio_features.language_probability,
        word_count=word_count,
        words_per_second=words_per_second,
        chars_per_second=chars_per_second,
        repetition_score=repetition_score,
        ngram_repetition_score=ngram_repetition_score,
        retry_recommended=status == QualityDecisionStatus.NEEDS_RETRY,
        silence_drop=silence_drop,
        danger_retry=status == QualityDecisionStatus.NEEDS_RETRY,
        review_only=status in {QualityDecisionStatus.REVIEW_ONLY, QualityDecisionStatus.MICRO_RESCUE_CANDIDATE},
    )

def _classify_risk_level(score: int) -> str:
    if score >= 90:
        return "excellent"

    if score >= 78:
        return "good"

    if score >= 62:
        return "medium"

    return "needs_review"


def _audio_quality_summary(audio_quality: AudioQualityReport | None) -> dict[str, Any]:
    if audio_quality is None:
        return {
            "audio_risk_level": "unknown",
            "speech_ratio": None,
            "silence_ratio": None,
            "audio_recommendations": [],
        }

    return {
        "audio_risk_level": audio_quality.risk_level,
        "speech_ratio": audio_quality.speech_ratio,
        "silence_ratio": audio_quality.silence_ratio,
        "mean_volume_db": audio_quality.mean_volume_db,
        "peak_volume_db": audio_quality.peak_volume_db,
        "clipping_risk": audio_quality.clipping_risk,
        "low_volume_risk": audio_quality.low_volume_risk,
        "audio_recommendations": audio_quality.recommendations,
    }


def _review_recommendation(score: int, summary: dict[str, Any]) -> str:
    hallucinations = int(summary.get("possible_hallucinations", 0) or 0)
    low_confidence = int(summary.get("low_confidence_segments", 0) or 0)
    flagged = int(summary.get("flagged_segments", 0) or 0)
    audio_risk = summary.get("audio_risk_level")

    if hallucinations > 0:
        return "Review red segments first: possible hallucination patterns were detected."

    if low_confidence > 0:
        return "Review warning segments: some phrases have low recognition confidence."

    if audio_risk in {"high", "needs_review"}:
        return "Audio quality may affect accuracy. Check the waveform and flagged areas carefully."

    if flagged > 0:
        return "Transcript is usable, but highlighted segments should be checked."

    if score >= 90:
        return "Transcript looks clean. Only a quick human review is recommended."

    return "Transcript quality is acceptable, but a manual pass is still recommended."


def add_quality_flags(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    for segment in segments:
        flags: list[str] = []
        text = segment.text or ""

        if segment.avg_logprob is not None and segment.avg_logprob < -1.0:
            flags.append("low_confidence")

        if segment.no_speech_prob is not None and segment.no_speech_prob > 0.75:
            flags.append("possible_no_speech_hallucination")

        if segment.compression_ratio is not None and segment.compression_ratio > 2.4:
            flags.append("high_compression_ratio")

        if _chars_per_second(segment) > 35:
            flags.append("too_much_text_for_duration")

        if _repetition_score(text) > 0.35:
            flags.append("repetition_risk")

        if _ngram_repetition_score(text) > 0.22:
            flags.append("ngram_repetition_risk")

        if 0 < segment.duration < 0.35 and len(text.strip()) > 15:
            flags.append("very_short_segment")

        if segment.duration > 45 and len(text.strip()) < 25:
            flags.append("very_long_segment")

        mean_word_probability = _mean_word_probability(segment)

        if mean_word_probability is not None and mean_word_probability < 0.45:
            flags.append("low_word_confidence")

        segment.quality_flags = sorted(set(segment.quality_flags + flags))

    return segments


def result_quality_summary(
    segments: list[TranscriptSegment],
    audio_quality: AudioQualityReport | None = None,
    retry_report: dict[str, Any] | None = None,
    *,
    repair_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total_segments = len(segments)
    flag_counts: dict[str, int] = {}

    flagged_segments = 0
    low_confidence_segments = 0
    possible_hallucinations = 0
    review_priority_segments: list[dict[str, Any]] = []

    for segment in segments:
        unique_flags = sorted(set(segment.quality_flags))
        risk_score = segment_risk_score(segment)

        if unique_flags:
            flagged_segments += 1
            review_priority_segments.append(
                {
                    "id": segment.id,
                    "start": round(segment.start, 3),
                    "end": round(segment.end, 3),
                    "text_preview": segment.text.strip()[:120],
                    "speaker": segment.speaker,
                    "flags": unique_flags,
                    "risk_score": risk_score,
                }
            )

        if any(flag in LOW_CONFIDENCE_FLAGS for flag in unique_flags):
            low_confidence_segments += 1

        if any(flag in HALLUCINATION_FLAGS for flag in unique_flags):
            possible_hallucinations += 1

        for flag in unique_flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

    review_priority_segments.sort(key=lambda item: item["risk_score"], reverse=True)

    primary_candidates = int((repair_report or {}).get("primary_candidates", 0) or 0)
    confirmed_silence_chunks = int((repair_report or {}).get("confirmed_silence", 0) or 0)
    confirmed_silence = bool(
        total_segments == 0
        and primary_candidates > 0
        and confirmed_silence_chunks == primary_candidates
        and int((repair_report or {}).get("review_required", 0) or 0) == 0
        and int((repair_report or {}).get("budget_exhausted", 0) or 0) == 0
    )
    if total_segments == 0:
        if confirmed_silence:
            score = 100
            quality_state = TranscriptQualityState.NO_SPEECH_CONFIRMED
        else:
            score = 0
            quality_state = TranscriptQualityState.REVIEW_REQUIRED
    else:
        low_confidence_ratio = low_confidence_segments / total_segments
        hallucination_ratio = possible_hallucinations / total_segments
        generic_flagged = max(
            0,
            flagged_segments - low_confidence_segments - possible_hallucinations,
        )
        generic_ratio = generic_flagged / total_segments
        penalty = (
            low_confidence_ratio * 25.0
            + hallucination_ratio * 55.0
            + generic_ratio * 12.0
        )
        score = max(0, min(100, round(100 - penalty)))
        if possible_hallucinations > 0 or hallucination_ratio >= 0.05:
            quality_state = TranscriptQualityState.REVIEW_REQUIRED
        elif flagged_segments > 0:
            quality_state = TranscriptQualityState.PARTIAL
        else:
            quality_state = TranscriptQualityState.COMPLETED

    summary: dict[str, Any] = {
        "score": score,
        "quality_state": quality_state.value,
        "risk_level": _classify_risk_level(score),
        "total_segments": total_segments,
        "flagged_segments": flagged_segments,
        "low_confidence_segments": low_confidence_segments,
        "possible_hallucinations": possible_hallucinations,
        "flagged_segment_ratio": round(flagged_segments / total_segments, 4) if total_segments else 0.0,
        "low_confidence_ratio": round(low_confidence_segments / total_segments, 4) if total_segments else 0.0,
        "hallucination_ratio": round(possible_hallucinations / total_segments, 4) if total_segments else 0.0,
        "quality_flags": flag_counts,
        "review_priority_segments": review_priority_segments[:20],
    }

    summary.update(_audio_quality_summary(audio_quality))

    if repair_report is not None:
        summary["repair_report"] = repair_report
        summary["repair_policy_version"] = repair_report.get("policy_version")
        summary["repair_ledger_hash"] = repair_report.get("ledger_hash")

    if retry_report is not None:
        summary["retry_report"] = retry_report
        summary["retry_improvement"] = retry_report.get("retry_improvement")
        summary["retry_replaced_segments"] = retry_report.get("replaced", 0)

    summary["review_recommendation"] = _review_recommendation(score, summary)

    return summary
