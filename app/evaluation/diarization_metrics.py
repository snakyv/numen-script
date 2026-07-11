from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import permutations
from typing import Any, Protocol


class SpeakerInterval(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def speaker(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class DiarizationMetrics:
    der: float | None
    jer: float | None
    speaker_confusion_seconds: float
    missed_speech_seconds: float
    false_alarm_seconds: float
    reference_speech_seconds: float
    speaker_mapping: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _label_at(items: Sequence[SpeakerInterval], timestamp: float) -> str | None:
    for item in items:
        if float(item.start) <= timestamp < float(item.end):
            return item.speaker
    return None


def _best_mapping(overlap: dict[tuple[str, str], float], references: set[str], hypotheses: set[str]) -> dict[str, str]:
    if not references or not hypotheses:
        return {}
    reference_labels = sorted(references)
    hypothesis_labels = sorted(hypotheses)
    if len(reference_labels) <= 8 and len(hypothesis_labels) <= 8:
        padded_references = reference_labels + [f"__unmapped_{index}" for index in range(max(0, len(hypothesis_labels) - len(reference_labels)))]
        best_score = -1.0
        best: dict[str, str] = {}
        for assigned in permutations(padded_references, len(hypothesis_labels)):
            score = sum(overlap.get((reference, hypothesis), 0.0) for hypothesis, reference in zip(hypothesis_labels, assigned, strict=True))
            if score > best_score:
                best_score = score
                best = {
                    hypothesis: reference
                    for hypothesis, reference in zip(hypothesis_labels, assigned, strict=True)
                    if not reference.startswith("__unmapped_")
                }
        return best
    pairs = sorted(
        ((seconds, reference, hypothesis) for (reference, hypothesis), seconds in overlap.items()),
        reverse=True,
    )
    mapping: dict[str, str] = {}
    used_references: set[str] = set()
    for _, reference, hypothesis in pairs:
        if hypothesis in mapping or reference in used_references:
            continue
        mapping[hypothesis] = reference
        used_references.add(reference)
    return mapping


def calculate_diarization_metrics(
    references: Sequence[SpeakerInterval],
    hypotheses: Sequence[SpeakerInterval],
    *,
    audio_duration_seconds: float,
    frame_seconds: float = 0.1,
) -> DiarizationMetrics:
    if not references:
        return DiarizationMetrics(None, None, 0.0, 0.0, 0.0, 0.0, {})
    frame = max(0.02, float(frame_seconds))
    overlap: dict[tuple[str, str], float] = defaultdict(float)
    reference_labels: set[str] = set()
    hypothesis_labels: set[str] = set()
    frames: list[tuple[str | None, str | None]] = []
    time_value = 0.0
    while time_value < max(0.0, float(audio_duration_seconds)):
        reference = _label_at(references, time_value)
        hypothesis = _label_at(hypotheses, time_value)
        frames.append((reference, hypothesis))
        if reference is not None:
            reference_labels.add(reference)
        if hypothesis is not None:
            hypothesis_labels.add(hypothesis)
        if reference is not None and hypothesis is not None:
            overlap[(reference, hypothesis)] += frame
        time_value += frame
    mapping = _best_mapping(overlap, reference_labels, hypothesis_labels)

    confusion = missed = false_alarm = reference_speech = 0.0
    intersections: dict[str, float] = defaultdict(float)
    unions: dict[str, float] = defaultdict(float)
    for reference, hypothesis in frames:
        mapped_hypothesis = mapping.get(hypothesis, hypothesis) if hypothesis is not None else None
        if reference is not None:
            reference_speech += frame
        if reference is not None and mapped_hypothesis is None:
            missed += frame
        elif reference is None and mapped_hypothesis is not None:
            false_alarm += frame
        elif reference is not None and mapped_hypothesis is not None and reference != mapped_hypothesis:
            confusion += frame
        for speaker in reference_labels:
            if reference == speaker or mapped_hypothesis == speaker:
                unions[speaker] += frame
            if reference == speaker and mapped_hypothesis == speaker:
                intersections[speaker] += frame

    der = (confusion + missed + false_alarm) / reference_speech if reference_speech > 0.0 else None
    speaker_errors = [
        1.0 - intersections[speaker] / duration
        for speaker, duration in unions.items()
        if duration > 0.0
    ]
    return DiarizationMetrics(
        der=der,
        jer=sum(speaker_errors) / len(speaker_errors) if speaker_errors else None,
        speaker_confusion_seconds=confusion,
        missed_speech_seconds=missed,
        false_alarm_seconds=false_alarm,
        reference_speech_seconds=reference_speech,
        speaker_mapping=mapping,
    )
