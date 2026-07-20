from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from statistics import fmean, median
from typing import Any, Protocol, TypeVar

from app.evaluation.timing_invariants import (
    combine_timing_summaries,
    validate_nested_words,
    validate_timing_sequence,
)


class TimedWord(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def word(self) -> str: ...


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class AlignmentMetrics:
    word_timestamp_mae_seconds: float | None
    segment_timestamp_mae_seconds: float | None
    word_coverage: float | None
    matched_words: int
    reference_words: int
    word_timestamp_median_seconds: float | None = None
    word_timestamp_p90_seconds: float | None = None
    word_timestamp_p95_seconds: float | None = None
    word_timestamp_p99_seconds: float | None = None
    segment_coverage: float | None = None
    matched_segments: int = 0
    reference_segments: int = 0
    reference_timing_violation_count: int = 0
    hypothesis_timing_violation_count: int = 0
    timing_invariant_violation_count: int = 0
    reference_timing_invariants: dict[str, Any] | None = None
    hypothesis_timing_invariants: dict[str, Any] | None = None
    match_algorithm: str = "sequence_constrained_lcs_min_timestamp_cost_v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_word(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def _quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(item) for item in values)
    if len(ordered) == 1:
        return ordered[0]
    position = min(1.0, max(0.0, probability)) * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _sequence_matches(
    references: Sequence[T],
    hypotheses: Sequence[T],
    *,
    token: Callable[[T], str],
) -> list[tuple[int, int]]:
    """Return a maximum-cardinality, one-to-one monotonic exact-token match.

    Ties between valid LCS paths are resolved by the smallest total timestamp
    distance.  This prevents repeated tokens from jumping backwards in time.
    The direction matrix is one byte per cell while the dynamic-programming
    score uses only two rows.
    """

    reference_tokens = [token(item) for item in references]
    hypothesis_tokens = [token(item) for item in hypotheses]
    rows = len(references)
    columns = len(hypotheses)
    directions = bytearray((rows + 1) * (columns + 1))
    previous_lengths = [0] * (columns + 1)
    previous_costs = [0.0] * (columns + 1)

    for row in range(1, rows + 1):
        lengths = [0] * (columns + 1)
        costs = [0.0] * (columns + 1)
        directions[row * (columns + 1)] = 2  # up
        for column in range(1, columns + 1):
            candidates: list[tuple[int, float, int]] = [
                (previous_lengths[column], previous_costs[column], 2),
                (lengths[column - 1], costs[column - 1], 3),
            ]
            if reference_tokens[row - 1] and reference_tokens[row - 1] == hypothesis_tokens[column - 1]:
                reference = references[row - 1]
                hypothesis = hypotheses[column - 1]
                timestamp_cost = abs(float(reference.start) - float(hypothesis.start)) + abs(
                    float(reference.end) - float(hypothesis.end)
                )
                candidates.append(
                    (
                        previous_lengths[column - 1] + 1,
                        previous_costs[column - 1] + timestamp_cost,
                        1,
                    )
                )
            length, cost, direction = max(
                candidates,
                key=lambda item: (item[0], -item[1], 1 if item[2] == 1 else 0, -item[2]),
            )
            lengths[column] = length
            costs[column] = cost
            directions[row * (columns + 1) + column] = direction
        previous_lengths = lengths
        previous_costs = costs

    matches: list[tuple[int, int]] = []
    row = rows
    column = columns
    while row > 0 and column > 0:
        direction = directions[row * (columns + 1) + column]
        if direction == 1:
            matches.append((row - 1, column - 1))
            row -= 1
            column -= 1
        elif direction == 2:
            row -= 1
        else:
            column -= 1
    matches.reverse()
    return matches


def _timing_summary(words: Sequence[Any], segments: Sequence[Any], *, prefix: str) -> dict[str, Any]:
    summaries = []
    if segments:
        summaries.append(
            validate_timing_sequence(
                segments,
                path=f"{prefix}_segments",
                allow_overlap=True,
            )
        )
        summaries.append(validate_nested_words(segments, path=f"{prefix}_segments"))
    else:
        summaries.append(
            validate_timing_sequence(
                words,
                path=f"{prefix}_words",
                allow_overlap=False,
            )
        )
    return combine_timing_summaries(summaries).to_dict()


def calculate_alignment_metrics(
    reference_words: Sequence[TimedWord],
    hypothesis_words: Sequence[TimedWord],
    *,
    reference_segments: Sequence[Any] = (),
    hypothesis_segments: Sequence[Any] = (),
) -> AlignmentMetrics:
    word_matches = _sequence_matches(
        reference_words,
        hypothesis_words,
        token=lambda item: _normalize_word(item.word),
    )
    word_errors: list[float] = []
    for reference_index, hypothesis_index in word_matches:
        reference = reference_words[reference_index]
        hypothesis = hypothesis_words[hypothesis_index]
        word_errors.extend(
            (
                abs(float(reference.start) - float(hypothesis.start)),
                abs(float(reference.end) - float(hypothesis.end)),
            )
        )

    segment_matches = _sequence_matches(
        reference_segments,
        hypothesis_segments,
        token=lambda item: _normalize_word(str(item.text)),
    )
    segment_errors: list[float] = []
    for reference_index, hypothesis_index in segment_matches:
        reference = reference_segments[reference_index]
        hypothesis = hypothesis_segments[hypothesis_index]
        segment_errors.extend(
            (
                abs(float(reference.start) - float(hypothesis.start)),
                abs(float(reference.end) - float(hypothesis.end)),
            )
        )

    reference_invariants = _timing_summary(
        reference_words,
        reference_segments,
        prefix="reference",
    )
    hypothesis_invariants = _timing_summary(
        hypothesis_words,
        hypothesis_segments,
        prefix="hypothesis",
    )
    reference_violations = int(reference_invariants["violation_count"])
    hypothesis_violations = int(hypothesis_invariants["violation_count"])
    return AlignmentMetrics(
        word_timestamp_mae_seconds=fmean(word_errors) if word_errors else None,
        segment_timestamp_mae_seconds=fmean(segment_errors) if segment_errors else None,
        word_coverage=(len(word_matches) / len(reference_words) if reference_words else None),
        matched_words=len(word_matches),
        reference_words=len(reference_words),
        word_timestamp_median_seconds=median(word_errors) if word_errors else None,
        word_timestamp_p90_seconds=_quantile(word_errors, 0.90),
        word_timestamp_p95_seconds=_quantile(word_errors, 0.95),
        word_timestamp_p99_seconds=_quantile(word_errors, 0.99),
        segment_coverage=(len(segment_matches) / len(reference_segments) if reference_segments else None),
        matched_segments=len(segment_matches),
        reference_segments=len(reference_segments),
        reference_timing_violation_count=reference_violations,
        hypothesis_timing_violation_count=hypothesis_violations,
        timing_invariant_violation_count=reference_violations + hypothesis_violations,
        reference_timing_invariants=reference_invariants,
        hypothesis_timing_invariants=hypothesis_invariants,
    )


__all__ = ["AlignmentMetrics", "TimedWord", "calculate_alignment_metrics"]
