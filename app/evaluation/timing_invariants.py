from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol


class TimedInterval(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...


@dataclass(frozen=True, slots=True)
class TimingInvariantIssue:
    code: str
    path: str
    message: str
    index: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TimingInvariantSummary:
    item_count: int
    invalid_number_count: int
    negative_count: int
    zero_duration_count: int
    outside_duration_count: int
    non_monotonic_count: int
    overlap_count: int
    outside_parent_count: int
    issues: tuple[TimingInvariantIssue, ...]

    @property
    def violation_count(self) -> int:
        return len(self.issues)

    @property
    def valid(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["violation_count"] = self.violation_count
        payload["valid"] = self.valid
        payload["issues"] = [item.to_dict() for item in self.issues]
        return payload


def _issue(code: str, path: str, index: int, message: str) -> TimingInvariantIssue:
    return TimingInvariantIssue(code=code, path=f"{path}[{index}]", message=message, index=index)


def validate_timing_sequence(
    items: Sequence[TimedInterval] | Iterable[TimedInterval],
    *,
    path: str,
    duration_seconds: float | None = None,
    parent_interval: tuple[float, float] | None = None,
    allow_overlap: bool = False,
    allow_zero_duration: bool = False,
    tolerance_seconds: float = 1e-6,
) -> TimingInvariantSummary:
    """Validate one ordered interval stream without mutating or re-sorting it."""

    values = tuple(items)
    issues: list[TimingInvariantIssue] = []
    counts = {
        "invalid_number_count": 0,
        "negative_count": 0,
        "zero_duration_count": 0,
        "outside_duration_count": 0,
        "non_monotonic_count": 0,
        "overlap_count": 0,
        "outside_parent_count": 0,
    }
    previous_start: float | None = None
    previous_end: float | None = None
    for index, item in enumerate(values):
        try:
            start = float(item.start)
            end = float(item.end)
        except (AttributeError, TypeError, ValueError):
            counts["invalid_number_count"] += 1
            issues.append(_issue("invalid_number", path, index, "Start/end must be numeric."))
            continue
        if not math.isfinite(start) or not math.isfinite(end):
            counts["invalid_number_count"] += 1
            issues.append(_issue("invalid_number", path, index, "Start/end must be finite."))
            continue
        if start < -tolerance_seconds:
            counts["negative_count"] += 1
            issues.append(_issue("negative_start", path, index, f"Start {start:g} is negative."))
        if end < start - tolerance_seconds or (not allow_zero_duration and end <= start + tolerance_seconds):
            counts["zero_duration_count"] += 1
            issues.append(
                _issue(
                    "non_positive_duration",
                    path,
                    index,
                    f"Interval {start:g}..{end:g} has non-positive duration.",
                )
            )
        if duration_seconds is not None and end > float(duration_seconds) + tolerance_seconds:
            counts["outside_duration_count"] += 1
            issues.append(
                _issue(
                    "outside_duration",
                    path,
                    index,
                    f"End {end:g} exceeds duration {float(duration_seconds):g}.",
                )
            )
        if parent_interval is not None:
            parent_start, parent_end = parent_interval
            if start < parent_start - tolerance_seconds or end > parent_end + tolerance_seconds:
                counts["outside_parent_count"] += 1
                issues.append(
                    _issue(
                        "outside_parent",
                        path,
                        index,
                        f"Interval {start:g}..{end:g} is outside parent "
                        f"{parent_start:g}..{parent_end:g}.",
                    )
                )
        if previous_start is not None and start < previous_start - tolerance_seconds:
            counts["non_monotonic_count"] += 1
            issues.append(
                _issue(
                    "non_monotonic",
                    path,
                    index,
                    f"Start {start:g} precedes previous start {previous_start:g}.",
                )
            )
        if not allow_overlap and previous_end is not None and start < previous_end - tolerance_seconds:
            counts["overlap_count"] += 1
            issues.append(
                _issue(
                    "overlap",
                    path,
                    index,
                    f"Start {start:g} overlaps previous end {previous_end:g}.",
                )
            )
        previous_start = start
        previous_end = end if previous_end is None else max(previous_end, end)

    return TimingInvariantSummary(
        item_count=len(values),
        issues=tuple(issues),
        **counts,
    )


def validate_nested_words(
    segments: Sequence[Any] | Iterable[Any],
    *,
    path: str = "segments",
    words_getter: Callable[[Any], Iterable[TimedInterval]] = lambda item: item.words,
    tolerance_seconds: float = 1e-6,
) -> TimingInvariantSummary:
    """Validate word order and containment independently inside each segment."""

    values = tuple(segments)
    summaries: list[TimingInvariantSummary] = []
    for index, segment in enumerate(values):
        summaries.append(
            validate_timing_sequence(
                tuple(words_getter(segment)),
                path=f"{path}[{index}].words",
                parent_interval=(float(segment.start), float(segment.end)),
                allow_overlap=False,
                tolerance_seconds=tolerance_seconds,
            )
        )
    return combine_timing_summaries(summaries)


def combine_timing_summaries(
    summaries: Sequence[TimingInvariantSummary] | Iterable[TimingInvariantSummary],
) -> TimingInvariantSummary:
    values = tuple(summaries)
    return TimingInvariantSummary(
        item_count=sum(item.item_count for item in values),
        invalid_number_count=sum(item.invalid_number_count for item in values),
        negative_count=sum(item.negative_count for item in values),
        zero_duration_count=sum(item.zero_duration_count for item in values),
        outside_duration_count=sum(item.outside_duration_count for item in values),
        non_monotonic_count=sum(item.non_monotonic_count for item in values),
        overlap_count=sum(item.overlap_count for item in values),
        outside_parent_count=sum(item.outside_parent_count for item in values),
        issues=tuple(issue for item in values for issue in item.issues),
    )


__all__ = [
    "TimedInterval",
    "TimingInvariantIssue",
    "TimingInvariantSummary",
    "combine_timing_summaries",
    "validate_nested_words",
    "validate_timing_sequence",
]
