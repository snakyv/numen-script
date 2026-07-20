from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from app.evaluation.timing_invariants import validate_timing_sequence

_NUMBER_RE = re.compile(r"(?:\d+(?:[.,:/-]\d+)*)", re.UNICODE)
_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WORD_RE = re.compile(r"\b[^\W\d_]\w*\b", re.UNICODE)


class TimedText(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def text(self) -> str: ...


@dataclass(frozen=True, slots=True)
class IntervalDetectionMetrics:
    precision: float | None
    recall: float | None
    f1: float | None
    true_positive_seconds: float
    false_alarm_seconds: float
    missed_seconds: float
    reference_seconds: float
    hypothesis_seconds: float
    speech_deletion_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TokenCategoryMetrics:
    precision: float | None
    recall: float | None
    f1: float | None
    true_positives: int
    reference_count: int
    hypothesis_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SubtitleDiagnostics:
    cue_count: int
    reading_speed_violation_count: int
    reading_speed_violation_rate: float | None
    timing_violation_count: int
    maximum_characters_per_second: float | None
    p95_characters_per_second: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merged_intervals(
    items: Sequence[TimedText] | Iterable[TimedText],
    *,
    duration_seconds: float | None,
) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for item in items:
        start = max(0.0, float(item.start))
        end = float(item.end)
        if duration_seconds is not None:
            end = min(end, float(duration_seconds))
        if end > start:
            intervals.append((start, end))
    intervals.sort()
    merged: list[tuple[float, float]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _duration(intervals: Sequence[tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def _intersection_duration(
    left: Sequence[tuple[float, float]],
    right: Sequence[tuple[float, float]],
) -> float:
    left_index = right_index = 0
    total = 0.0
    while left_index < len(left) and right_index < len(right):
        left_start, left_end = left[left_index]
        right_start, right_end = right[right_index]
        total += max(0.0, min(left_end, right_end) - max(left_start, right_start))
        if left_end <= right_end:
            left_index += 1
        else:
            right_index += 1
    return total


def calculate_interval_detection_metrics(
    references: Sequence[TimedText] | Iterable[TimedText],
    hypotheses: Sequence[TimedText] | Iterable[TimedText],
    *,
    duration_seconds: float | None = None,
) -> IntervalDetectionMetrics:
    reference_intervals = _merged_intervals(references, duration_seconds=duration_seconds)
    hypothesis_intervals = _merged_intervals(hypotheses, duration_seconds=duration_seconds)
    reference_seconds = _duration(reference_intervals)
    hypothesis_seconds = _duration(hypothesis_intervals)
    true_positive = _intersection_duration(reference_intervals, hypothesis_intervals)
    false_alarm = max(0.0, hypothesis_seconds - true_positive)
    missed = max(0.0, reference_seconds - true_positive)
    precision = true_positive / hypothesis_seconds if hypothesis_seconds > 0.0 else None
    recall = true_positive / reference_seconds if reference_seconds > 0.0 else None
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0.0
        else None
    )
    return IntervalDetectionMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positive_seconds=true_positive,
        false_alarm_seconds=false_alarm,
        missed_seconds=missed,
        reference_seconds=reference_seconds,
        hypothesis_seconds=hypothesis_seconds,
        speech_deletion_rate=(missed / reference_seconds if reference_seconds > 0.0 else None),
    )


def _category_metrics(reference: Iterable[str], hypothesis: Iterable[str]) -> TokenCategoryMetrics:
    reference_counter = Counter(reference)
    hypothesis_counter = Counter(hypothesis)
    true_positives = sum((reference_counter & hypothesis_counter).values())
    reference_count = sum(reference_counter.values())
    hypothesis_count = sum(hypothesis_counter.values())
    precision = true_positives / hypothesis_count if hypothesis_count else None
    recall = true_positives / reference_count if reference_count else None
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0.0
        else None
    )
    return TokenCategoryMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=true_positives,
        reference_count=reference_count,
        hypothesis_count=hypothesis_count,
    )


def calculate_token_category_metrics(
    reference: str,
    hypothesis: str,
    *,
    extractor: Callable[[str], Iterable[str]],
) -> TokenCategoryMetrics:
    return _category_metrics(extractor(reference), extractor(hypothesis))


def calculate_number_metrics(reference: str, hypothesis: str) -> TokenCategoryMetrics:
    return calculate_token_category_metrics(
        reference,
        hypothesis,
        extractor=lambda text: (item.casefold() for item in _NUMBER_RE.findall(text)),
    )


def calculate_punctuation_metrics(reference: str, hypothesis: str) -> TokenCategoryMetrics:
    return calculate_token_category_metrics(
        reference,
        hypothesis,
        extractor=_PUNCTUATION_RE.findall,
    )


def calculate_capitalization_metrics(reference: str, hypothesis: str) -> TokenCategoryMetrics:
    def capitalized(text: str) -> Iterable[str]:
        return (word.casefold() for word in _WORD_RE.findall(text) if word[:1].isupper())

    return calculate_token_category_metrics(reference, hypothesis, extractor=capitalized)


def _quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * probability)))
    return float(ordered[index])


def calculate_subtitle_diagnostics(
    cues: Sequence[TimedText] | Iterable[TimedText],
    *,
    max_characters_per_second: float = 20.0,
) -> SubtitleDiagnostics:
    values = tuple(cues)
    speeds: list[float] = []
    violation_count = 0
    for cue in values:
        duration = float(cue.end) - float(cue.start)
        if duration <= 0.0:
            continue
        speed = len(str(cue.text).replace("\n", "")) / duration
        speeds.append(speed)
        if speed > max_characters_per_second:
            violation_count += 1
    timing = validate_timing_sequence(values, path="subtitle_cues", allow_overlap=False)
    return SubtitleDiagnostics(
        cue_count=len(values),
        reading_speed_violation_count=violation_count,
        reading_speed_violation_rate=(violation_count / len(values) if values else None),
        timing_violation_count=timing.violation_count,
        maximum_characters_per_second=max(speeds) if speeds else None,
        p95_characters_per_second=_quantile(speeds, 0.95),
    )


__all__ = [
    "IntervalDetectionMetrics",
    "SubtitleDiagnostics",
    "TokenCategoryMetrics",
    "calculate_capitalization_metrics",
    "calculate_interval_detection_metrics",
    "calculate_number_metrics",
    "calculate_punctuation_metrics",
    "calculate_subtitle_diagnostics",
    "calculate_token_category_metrics",
]
