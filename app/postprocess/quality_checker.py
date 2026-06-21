from __future__ import annotations

import re
from collections import Counter

from app.core.models import TranscriptSegment


def _repetition_score(text: str) -> float:
    words = re.findall(r"[\wА-Яа-яЁёІіЇїЄєҐґ]+", text.lower())
    if len(words) < 8:
        return 0.0
    counts = Counter(words)
    return counts.most_common(1)[0][1] / len(words)


def add_quality_flags(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    for segment in segments:
        flags: list[str] = []
        if segment.avg_logprob is not None and segment.avg_logprob < -1.0:
            flags.append("low_confidence")
        if segment.no_speech_prob is not None and segment.no_speech_prob > 0.75:
            flags.append("possible_no_speech_hallucination")
        if segment.compression_ratio is not None and segment.compression_ratio > 2.4:
            flags.append("high_compression_ratio")
        chars_per_second = len(segment.text) / max(segment.duration, 0.1)
        if chars_per_second > 35:
            flags.append("too_much_text_for_duration")
        if _repetition_score(segment.text) > 0.35:
            flags.append("repetition_risk")
        segment.quality_flags = sorted(set(segment.quality_flags + flags))
    return segments


def result_quality_summary(segments: list[TranscriptSegment]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for segment in segments:
        for flag in segment.quality_flags:
            summary[flag] = summary.get(flag, 0) + 1
    return summary
