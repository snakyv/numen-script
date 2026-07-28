from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from app.evaluation.meeting_metrics import calculate_standard_diarization_metrics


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
    reference_speaker_count: int = 0
    hypothesis_speaker_count: int = 0
    overlap_speech_seconds: float = 0.0
    collar_seconds: float = 0.0
    score_overlap: bool = True
    scorer: str = "numen_frame_approximation"
    scorer_version: str | None = None
    scorer_status: str = "measured"
    scorer_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["speaker_hypotheses_present"] = self.hypothesis_speaker_count > 0
        payload["interpretation"] = (
            "DER/JER=1.0 is total missed speaker-attributed speech because diarization "
            "emitted no speaker hypotheses; this is a qualification failure."
            if self.reference_speaker_count > 0 and self.hypothesis_speaker_count == 0
            else None
        )
        return payload


def _labels_at(items: Sequence[SpeakerInterval], timestamp: float) -> set[str]:
    return {
        str(item.speaker)
        for item in items
        if item.speaker is not None and float(item.start) <= timestamp < float(item.end)
    }


def _best_mapping(
    overlap: dict[tuple[str, str], float],
    references: set[str],
    hypotheses: set[str],
) -> dict[str, str]:
    if not references or not hypotheses:
        return {}
    reference_labels = sorted(references)
    hypothesis_labels = sorted(hypotheses)
    size = max(len(reference_labels), len(hypothesis_labels))
    maximum = max(overlap.values(), default=0.0)
    costs = [
        [
            maximum
            - (
                overlap.get((reference_labels[column], hypothesis_labels[row]), 0.0)
                if row < len(hypothesis_labels) and column < len(reference_labels)
                else 0.0
            )
            for column in range(size)
        ]
        for row in range(size)
    ]

    # Rectangular Hungarian assignment (padded to square) in O(speakers^3).
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for row in range(1, size + 1):
        p[0] = row
        column0 = 0
        minimum = [float("inf")] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = float("inf")
            column1 = 0
            for column in range(1, size + 1):
                if used[column]:
                    continue
                current = costs[row0 - 1][column - 1] - u[row0] - v[column]
                if current < minimum[column]:
                    minimum[column] = current
                    way[column] = column0
                if minimum[column] < delta:
                    delta = minimum[column]
                    column1 = column
            for column in range(size + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break
    assignment = {p[column] - 1: column - 1 for column in range(1, size + 1)}
    return {
        hypothesis_labels[row]: reference_labels[column]
        for row, column in assignment.items()
        if row < len(hypothesis_labels) and column < len(reference_labels)
    }


def calculate_diarization_metrics(
    references: Sequence[SpeakerInterval],
    hypotheses: Sequence[SpeakerInterval],
    *,
    audio_duration_seconds: float,
    frame_seconds: float = 0.1,
    collar_seconds: float = 0.0,
    score_overlap: bool = True,
    prefer_standard_scorer: bool = True,
) -> DiarizationMetrics:
    if not references:
        return DiarizationMetrics(
            None,
            None,
            0.0,
            0.0,
            0.0,
            0.0,
            {},
            hypothesis_speaker_count=len(
                {str(item.speaker) for item in hypotheses if item.speaker is not None}
            ),
            collar_seconds=float(collar_seconds),
            score_overlap=bool(score_overlap),
            scorer_status="not_applicable",
            scorer_reason="No speaker-attributed reference speech is available.",
        )
    frame = max(0.02, float(frame_seconds))
    overlap: dict[tuple[str, str], float] = defaultdict(float)
    reference_labels: set[str] = set()
    hypothesis_labels: set[str] = set()
    frames: list[tuple[str | None, str | None, float]] = []
    overlap_speech = 0.0
    boundaries = tuple(boundary for item in references for boundary in (float(item.start), float(item.end)))
    time_value = 0.0
    while time_value < max(0.0, float(audio_duration_seconds)):
        width = min(frame, float(audio_duration_seconds) - time_value)
        timestamp = time_value + width / 2.0
        reference_set = _labels_at(references, timestamp)
        hypothesis_set = _labels_at(hypotheses, timestamp)
        if len(reference_set) > 1:
            overlap_speech += width
        if (not score_overlap and len(reference_set) > 1) or any(
            abs(timestamp - boundary) < float(collar_seconds) for boundary in boundaries
        ):
            time_value += frame
            continue
        reference = min(reference_set) if reference_set else None
        hypothesis = min(hypothesis_set) if hypothesis_set else None
        frames.append((reference, hypothesis, width))
        if reference is not None:
            reference_labels.add(reference)
        if hypothesis is not None:
            hypothesis_labels.add(hypothesis)
        if reference is not None and hypothesis is not None:
            overlap[(reference, hypothesis)] += width
        time_value += frame
    mapping = _best_mapping(overlap, reference_labels, hypothesis_labels)

    standard = calculate_standard_diarization_metrics(
        references,
        hypotheses,
        collar_seconds=float(collar_seconds),
        score_overlap=bool(score_overlap),
    )
    if prefer_standard_scorer and standard.status == "measured":
        return DiarizationMetrics(
            der=standard.der,
            jer=standard.jer,
            speaker_confusion_seconds=float(standard.speaker_confusion_seconds or 0.0),
            missed_speech_seconds=float(standard.missed_speech_seconds or 0.0),
            false_alarm_seconds=float(standard.false_alarm_seconds or 0.0),
            reference_speech_seconds=float(standard.reference_speech_seconds or 0.0),
            speaker_mapping=mapping,
            reference_speaker_count=len(reference_labels),
            hypothesis_speaker_count=len(hypothesis_labels),
            overlap_speech_seconds=overlap_speech,
            collar_seconds=float(collar_seconds),
            score_overlap=bool(score_overlap),
            scorer=standard.scorer,
            scorer_version=standard.scorer_version,
            scorer_status=standard.status,
            scorer_reason=standard.reason,
        )

    confusion = missed = false_alarm = reference_speech = 0.0
    intersections: dict[str, float] = defaultdict(float)
    unions: dict[str, float] = defaultdict(float)
    for reference, hypothesis, width in frames:
        mapped_hypothesis = mapping.get(hypothesis, hypothesis) if hypothesis is not None else None
        if reference is not None:
            reference_speech += width
        if reference is not None and mapped_hypothesis is None:
            missed += width
        elif reference is None and mapped_hypothesis is not None:
            false_alarm += width
        elif reference is not None and mapped_hypothesis is not None and reference != mapped_hypothesis:
            confusion += width
        for speaker in reference_labels:
            if reference == speaker or mapped_hypothesis == speaker:
                unions[speaker] += width
            if reference == speaker and mapped_hypothesis == speaker:
                intersections[speaker] += width

    der = (confusion + missed + false_alarm) / reference_speech if reference_speech > 0.0 else None
    speaker_errors = [
        1.0 - intersections[speaker] / duration for speaker, duration in unions.items() if duration > 0.0
    ]
    return DiarizationMetrics(
        der=der,
        jer=sum(speaker_errors) / len(speaker_errors) if speaker_errors else None,
        speaker_confusion_seconds=confusion,
        missed_speech_seconds=missed,
        false_alarm_seconds=false_alarm,
        reference_speech_seconds=reference_speech,
        speaker_mapping=mapping,
        reference_speaker_count=len(reference_labels),
        hypothesis_speaker_count=len(hypothesis_labels),
        overlap_speech_seconds=overlap_speech,
        collar_seconds=float(collar_seconds),
        score_overlap=bool(score_overlap),
        scorer="numen_frame_approximation",
        scorer_status="measured_approximation",
        scorer_reason=(
            standard.reason if prefer_standard_scorer else "Standard scorer was disabled by the caller."
        ),
    )
