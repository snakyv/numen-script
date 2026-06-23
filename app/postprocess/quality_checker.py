from __future__ import annotations

import re
from collections import Counter
from typing import Any

from app.core.models import AudioQualityReport, TranscriptSegment


HALLUCINATION_FLAGS = {
    "possible_no_speech_hallucination",
    "high_compression_ratio",
    "too_much_text_for_duration",
    "repetition_risk",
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
    "repetition_risk",
    "very_short_segment",
    "very_long_segment",
}

RETRY_FLAGS = {
    "low_confidence",
    "low_word_confidence",
    "possible_no_speech_hallucination",
    "high_compression_ratio",
    "too_much_text_for_duration",
    "repetition_risk",
}


def _repetition_score(text: str) -> float:
    words = re.findall(r"[\wА-Яа-яЁёІіЇїЄєҐґ]+", text.lower())

    if len(words) < 8:
        return 0.0

    counts = Counter(words)

    return counts.most_common(1)[0][1] / len(words)


def _mean_word_probability(segment: TranscriptSegment) -> float | None:
    probabilities = [
        word.probability
        for word in segment.words
        if word.probability is not None
    ]

    if not probabilities:
        return None

    return sum(probabilities) / len(probabilities)


def _chars_per_second(segment: TranscriptSegment) -> float:
    return len(segment.text or "") / max(segment.duration, 0.1)


def segment_risk_score(segment: TranscriptSegment) -> int:
    """Lower is better. Used by confidence-based retry replacement logic."""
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

    return score


def is_retry_candidate(segment: TranscriptSegment) -> bool:
    if not segment.text.strip():
        return False

    if segment.duration < 0.45:
        return False

    return any(flag in RETRY_FLAGS for flag in segment.quality_flags)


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

    if total_segments == 0:
        score = 100
    else:
        warning_penalty = low_confidence_segments * 4
        hallucination_penalty = possible_hallucinations * 9
        generic_penalty = max(0, flagged_segments - low_confidence_segments - possible_hallucinations) * 2
        score = max(0, min(100, round(100 - warning_penalty - hallucination_penalty - generic_penalty)))

    summary: dict[str, Any] = {
        "score": score,
        "risk_level": _classify_risk_level(score),
        "total_segments": total_segments,
        "flagged_segments": flagged_segments,
        "low_confidence_segments": low_confidence_segments,
        "possible_hallucinations": possible_hallucinations,
        "quality_flags": flag_counts,
        "review_priority_segments": review_priority_segments[:20],
    }

    summary.update(_audio_quality_summary(audio_quality))

    if retry_report is not None:
        summary["retry_report"] = retry_report
        summary["retry_improvement"] = retry_report.get("retry_improvement")
        summary["retry_replaced_segments"] = retry_report.get("replaced", 0)

    summary["review_recommendation"] = _review_recommendation(score, summary)

    return summary
