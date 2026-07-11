from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from app.evaluation.metrics import word_count


class TimedText(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def text(self) -> str: ...


class TimedRegion(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...


@dataclass(frozen=True, slots=True)
class SilenceMetrics:
    hallucinated_words_per_silence_minute: float
    false_silence_rate: float | None
    speech_deletion_seconds: float
    silence_duration_seconds: float
    hallucinated_words: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _overlap(start: float, end: float, region: TimedRegion) -> float:
    return max(0.0, min(end, float(region.end)) - max(start, float(region.start)))


def calculate_silence_metrics(
    hypotheses: Sequence[TimedText],
    silence_regions: Sequence[TimedRegion],
    *,
    speech_regions_marked_silent: Sequence[TimedRegion] = (),
) -> SilenceMetrics:
    silence_seconds = sum(max(0.0, float(item.end) - float(item.start)) for item in silence_regions)
    hallucinated_words = 0
    for hypothesis in hypotheses:
        duration = max(1e-9, float(hypothesis.end) - float(hypothesis.start))
        silence_overlap = sum(
            _overlap(float(hypothesis.start), float(hypothesis.end), region)
            for region in silence_regions
        )
        if silence_overlap / duration >= 0.5:
            hallucinated_words += word_count(hypothesis.text)
    deletion_seconds = sum(
        max(0.0, float(item.end) - float(item.start)) for item in speech_regions_marked_silent
    )
    total_marked = len(speech_regions_marked_silent)
    return SilenceMetrics(
        hallucinated_words_per_silence_minute=(
            hallucinated_words / (silence_seconds / 60.0) if silence_seconds > 0.0 else 0.0
        ),
        false_silence_rate=(1.0 if total_marked else None),
        speech_deletion_seconds=deletion_seconds,
        silence_duration_seconds=silence_seconds,
        hallucinated_words=hallucinated_words,
    )
