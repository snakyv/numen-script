from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from app.evaluation.metrics import calculate_error_rates, word_count


class TimedHypothesis(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def text(self) -> str: ...


class TimedReferenceWord(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def word(self) -> str: ...


@dataclass(frozen=True, slots=True)
class TimedReferenceHallucinationMetrics:
    unsupported_words_per_audio_minute: float | None
    unsupported_words: int
    evaluated_segments: int
    segments_with_unsupported_words: int
    reference_word_count: int
    audio_duration_seconds: float
    timing_margin_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calculate_timed_reference_hallucination_metrics(
    hypotheses: Sequence[TimedHypothesis],
    reference_words: Sequence[TimedReferenceWord],
    *,
    audio_duration_seconds: float,
    timing_margin_seconds: float = 0.25,
) -> TimedReferenceHallucinationMetrics:
    """Count hypothesis tokens unsupported by nearby human-timed words.

    A timed local alignment is used instead of treating annotation gaps as
    silence.  The deliberately small margin absorbs rounding drift without
    borrowing unrelated speech across short pauses; deletions and substitutions
    are excluded because this metric is an A/B hallucination signal, not a
    second WER implementation.
    """

    duration = max(0.0, float(audio_duration_seconds))
    margin = max(0.0, float(timing_margin_seconds))
    ordered_words = tuple(sorted(reference_words, key=lambda item: (item.start, item.end)))
    unsupported = 0
    affected_segments = 0
    evaluated_segments = 0

    for hypothesis in hypotheses:
        text = hypothesis.text.strip()
        if not text:
            continue
        evaluated_segments += 1
        local_start = float(hypothesis.start) - margin
        local_end = float(hypothesis.end) + margin
        local_reference = " ".join(
            item.word.strip()
            for item in ordered_words
            if float(item.end) >= local_start and float(item.start) <= local_end and item.word.strip()
        )
        insertions = (
            calculate_error_rates(local_reference, text).insertions
            if local_reference.strip()
            else word_count(text)
        )
        unsupported += insertions
        affected_segments += int(insertions > 0)

    return TimedReferenceHallucinationMetrics(
        unsupported_words_per_audio_minute=(
            unsupported / (duration / 60.0) if duration > 0.0 and ordered_words else None
        ),
        unsupported_words=unsupported,
        evaluated_segments=evaluated_segments,
        segments_with_unsupported_words=affected_segments,
        reference_word_count=len(ordered_words),
        audio_duration_seconds=round(duration, 6),
        timing_margin_seconds=round(margin, 6),
    )
