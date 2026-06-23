from __future__ import annotations

import re
from collections import Counter
from typing import Any

from app.core.models import TranscriptSegment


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


def _classify_risk_level(score: int) -> str:
    if score >= 90:
        return "excellent"

    if score >= 78:
        return "good"

    if score >= 62:
        return "medium"

    return "needs_review"


def _review_recommendation(score: int, summary: dict[str, int]) -> str:
    hallucinations = summary.get("possible_hallucinations", 0)
    low_confidence = summary.get("low_confidence_segments", 0)
    flagged = summary.get("flagged_segments", 0)

    if hallucinations > 0:
        return "Review red segments first: possible hallucination patterns were detected."

    if low_confidence > 0:
        return "Review warning segments: some phrases have low recognition confidence."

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


def result_quality_summary(segments: list[TranscriptSegment]) -> dict[str, Any]:
    total_segments = len(segments)
    flag_counts: dict[str, int] = {}

    flagged_segments = 0
    low_confidence_segments = 0
    possible_hallucinations = 0

    for segment in segments:
        unique_flags = sorted(set(segment.quality_flags))

        if unique_flags:
            flagged_segments += 1

        if any(flag in LOW_CONFIDENCE_FLAGS for flag in unique_flags):
            low_confidence_segments += 1

        if any(flag in HALLUCINATION_FLAGS for flag in unique_flags):
            possible_hallucinations += 1

        for flag in unique_flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

    if total_segments == 0:
        score = 100
    else:
        warning_penalty = low_confidence_segments * 4
        hallucination_penalty = possible_hallucinations * 9
        generic_penalty = max(0, flagged_segments - low_confidence_segments - possible_hallucinations) * 2
        score = max(0, min(100, round(100 - warning_penalty - hallucination_penalty - generic_penalty)))

    summary = {
        "score": score,
        "risk_level": _classify_risk_level(score),
        "total_segments": total_segments,
        "flagged_segments": flagged_segments,
        "low_confidence_segments": low_confidence_segments,
        "possible_hallucinations": possible_hallucinations,
        "quality_flags": flag_counts,
    }

    summary["review_recommendation"] = _review_recommendation(score, summary)

    return summary