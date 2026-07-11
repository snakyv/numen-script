from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any, Protocol


class TimedWord(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def word(self) -> str: ...


@dataclass(frozen=True, slots=True)
class AlignmentMetrics:
    word_timestamp_mae_seconds: float | None
    segment_timestamp_mae_seconds: float | None
    word_coverage: float | None
    matched_words: int
    reference_words: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_word(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def calculate_alignment_metrics(
    reference_words: Sequence[TimedWord],
    hypothesis_words: Sequence[TimedWord],
    *,
    reference_segments: Sequence[Any] = (),
    hypothesis_segments: Sequence[Any] = (),
) -> AlignmentMetrics:
    available = set(range(len(hypothesis_words)))
    word_errors: list[float] = []
    matched = 0
    for reference in reference_words:
        token = _normalize_word(reference.word)
        candidates: list[tuple[float, int]] = []
        for index in available:
            hypothesis = hypothesis_words[index]
            if _normalize_word(hypothesis.word) != token:
                continue
            distance = abs(float(reference.start) - float(hypothesis.start)) + abs(
                float(reference.end) - float(hypothesis.end)
            )
            candidates.append((distance, index))
        if not candidates:
            continue
        _, index = min(candidates)
        available.remove(index)
        hypothesis = hypothesis_words[index]
        word_errors.extend(
            [
                abs(float(reference.start) - float(hypothesis.start)),
                abs(float(reference.end) - float(hypothesis.end)),
            ]
        )
        matched += 1

    segment_errors: list[float] = []
    for reference, hypothesis in zip(reference_segments, hypothesis_segments, strict=False):
        segment_errors.extend(
            [
                abs(float(reference.start) - float(hypothesis.start)),
                abs(float(reference.end) - float(hypothesis.end)),
            ]
        )
    return AlignmentMetrics(
        word_timestamp_mae_seconds=fmean(word_errors) if word_errors else None,
        segment_timestamp_mae_seconds=fmean(segment_errors) if segment_errors else None,
        word_coverage=(matched / len(reference_words) if reference_words else None),
        matched_words=matched,
        reference_words=len(reference_words),
    )
