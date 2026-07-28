from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol


class MeetingSegment(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def text(self) -> str: ...

    @property
    def speaker(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class MeetingWordMetrics:
    status: str
    cpwer: float | None
    tcpwer: float | None
    cp_errors: int | None
    tcp_errors: int | None
    reference_words: int
    reference_speakers: int
    hypothesis_speakers: int
    collar_seconds: float
    scorer: str
    scorer_version: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["speaker_hypotheses_present"] = self.hypothesis_speakers > 0
        return payload


@dataclass(frozen=True, slots=True)
class StandardDiarizationMetrics:
    status: str
    der: float | None
    jer: float | None
    speaker_confusion_seconds: float | None
    missed_speech_seconds: float | None
    false_alarm_seconds: float | None
    reference_speech_seconds: float | None
    collar_seconds: float
    score_overlap: bool
    scorer: str
    scorer_version: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _meeteval_unavailable_reason(exc: Exception) -> str:
    reason = f"MeetEval scorer is unavailable: {type(exc).__name__}: {exc}."
    if os.name == "nt":
        return (
            reason
            + " MeetEval 0.4.3 requires native extensions; use the documented WSL2/Linux "
            "PCQ environment and run scripts/setup_pcq_wsl.ps1."
        )
    return reason + " Install requirements-evaluation.txt with a working C/C++ build toolchain."


def canonical_seglst(
    segments: Sequence[MeetingSegment] | Iterable[MeetingSegment],
    *,
    session_id: str,
) -> list[dict[str, Any]]:
    """Convert internal segments to MeetEval's stable SegLST interchange form."""

    records: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        text = str(segment.text).strip()
        if not text:
            continue
        speaker = segment.speaker
        if speaker is None or not str(speaker).strip():
            raise ValueError("Meeting metrics require a speaker label on every speech segment.")
        start = float(segment.start)
        end = float(segment.end)
        if start < 0.0 or end <= start:
            raise ValueError(f"Invalid meeting segment timing at index {index}: {start}..{end}.")
        records.append(
            {
                "session_id": session_id,
                "speaker": str(speaker),
                "start_time": start,
                "end_time": end,
                "words": text,
                "segment_index": index,
            }
        )
    return records


def calculate_meeting_word_metrics(
    references: Sequence[MeetingSegment] | Iterable[MeetingSegment],
    hypotheses: Sequence[MeetingSegment] | Iterable[MeetingSegment],
    *,
    session_id: str = "recording",
    collar_seconds: float = 0.0,
) -> MeetingWordMetrics:
    reference_records = canonical_seglst(tuple(references), session_id=session_id)
    hypothesis_records = canonical_seglst(tuple(hypotheses), session_id=session_id)
    reference_words = sum(len(str(item["words"]).split()) for item in reference_records)
    reference_speakers = len({str(item["speaker"]) for item in reference_records})
    hypothesis_speakers = len({str(item["speaker"]) for item in hypothesis_records})
    if not reference_records:
        return MeetingWordMetrics(
            status="not_applicable",
            cpwer=None,
            tcpwer=None,
            cp_errors=None,
            tcp_errors=None,
            reference_words=0,
            reference_speakers=0,
            hypothesis_speakers=hypothesis_speakers,
            collar_seconds=float(collar_seconds),
            scorer="MeetEval",
            reason="No speaker-attributed reference speech is available.",
        )
    try:
        from importlib.metadata import version

        from meeteval.wer.wer.cp import cp_word_error_rate
        from meeteval.wer.wer.time_constrained import tcp_word_error_rate
    except Exception as exc:
        return MeetingWordMetrics(
            status="unavailable",
            cpwer=None,
            tcpwer=None,
            cp_errors=None,
            tcp_errors=None,
            reference_words=reference_words,
            reference_speakers=reference_speakers,
            hypothesis_speakers=hypothesis_speakers,
            collar_seconds=float(collar_seconds),
            scorer="MeetEval",
            reason=_meeteval_unavailable_reason(exc),
        )
    try:
        cp_result = cp_word_error_rate(reference_records, hypothesis_records)
        tcp_result = tcp_word_error_rate(
            reference_records,
            hypothesis_records,
            collar=float(collar_seconds),
        )
    except Exception as exc:
        return MeetingWordMetrics(
            status="failed",
            cpwer=None,
            tcpwer=None,
            cp_errors=None,
            tcp_errors=None,
            reference_words=reference_words,
            reference_speakers=reference_speakers,
            hypothesis_speakers=hypothesis_speakers,
            collar_seconds=float(collar_seconds),
            scorer="MeetEval",
            scorer_version=version("meeteval"),
            reason=f"MeetEval scoring failed: {type(exc).__name__}: {exc}",
        )
    return MeetingWordMetrics(
        status="measured",
        cpwer=float(cp_result.error_rate),
        tcpwer=float(tcp_result.error_rate),
        cp_errors=int(cp_result.errors),
        tcp_errors=int(tcp_result.errors),
        reference_words=int(cp_result.length),
        reference_speakers=reference_speakers,
        hypothesis_speakers=hypothesis_speakers,
        collar_seconds=float(collar_seconds),
        scorer="MeetEval",
        scorer_version=version("meeteval"),
        reason=(
            "No speaker hypotheses were emitted. cpWER/tcpWER=1.0 represents total "
            "deletion of speaker-attributed reference words and cannot qualify as a pass."
            if hypothesis_speakers == 0
            else None
        ),
    )


def calculate_standard_diarization_metrics(
    references: Sequence[MeetingSegment] | Iterable[MeetingSegment],
    hypotheses: Sequence[MeetingSegment] | Iterable[MeetingSegment],
    *,
    collar_seconds: float = 0.0,
    score_overlap: bool = True,
) -> StandardDiarizationMetrics:
    reference_values = tuple(references)
    hypothesis_values = tuple(hypotheses)
    if not reference_values:
        return StandardDiarizationMetrics(
            status="not_applicable",
            der=None,
            jer=None,
            speaker_confusion_seconds=None,
            missed_speech_seconds=None,
            false_alarm_seconds=None,
            reference_speech_seconds=0.0,
            collar_seconds=float(collar_seconds),
            score_overlap=bool(score_overlap),
            scorer="pyannote.metrics",
            reason="No speaker-attributed reference speech is available.",
        )
    try:
        from importlib.metadata import version

        from pyannote.core import Annotation, Segment
        from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate
    except Exception as exc:
        return StandardDiarizationMetrics(
            status="unavailable",
            der=None,
            jer=None,
            speaker_confusion_seconds=None,
            missed_speech_seconds=None,
            false_alarm_seconds=None,
            reference_speech_seconds=None,
            collar_seconds=float(collar_seconds),
            score_overlap=bool(score_overlap),
            scorer="pyannote.metrics",
            reason=f"pyannote.metrics scorer is unavailable: {type(exc).__name__}: {exc}",
        )

    def annotation(values: tuple[MeetingSegment, ...]) -> Any:
        result = Annotation(uri="recording")
        for index, item in enumerate(values):
            if item.speaker is None:
                continue
            result[Segment(float(item.start), float(item.end)), index] = str(item.speaker)
        return result

    try:
        reference_annotation = annotation(reference_values)
        hypothesis_annotation = annotation(hypothesis_values)
        der_metric = DiarizationErrorRate(
            collar=float(collar_seconds),
            skip_overlap=not bool(score_overlap),
        )
        components = der_metric.compute_components(reference_annotation, hypothesis_annotation)
        der = float(der_metric.compute_metric(components))
        jer = float(
            JaccardErrorRate(
                collar=float(collar_seconds),
                skip_overlap=not bool(score_overlap),
            )(reference_annotation, hypothesis_annotation)
        )
    except Exception as exc:
        return StandardDiarizationMetrics(
            status="failed",
            der=None,
            jer=None,
            speaker_confusion_seconds=None,
            missed_speech_seconds=None,
            false_alarm_seconds=None,
            reference_speech_seconds=None,
            collar_seconds=float(collar_seconds),
            score_overlap=bool(score_overlap),
            scorer="pyannote.metrics",
            scorer_version=version("pyannote.metrics"),
            reason=f"pyannote.metrics scoring failed: {type(exc).__name__}: {exc}",
        )
    return StandardDiarizationMetrics(
        status="measured",
        der=der,
        jer=jer,
        speaker_confusion_seconds=float(components["confusion"]),
        missed_speech_seconds=float(components["missed detection"]),
        false_alarm_seconds=float(components["false alarm"]),
        reference_speech_seconds=float(components["total"]),
        collar_seconds=float(collar_seconds),
        score_overlap=bool(score_overlap),
        scorer="pyannote.metrics",
        scorer_version=version("pyannote.metrics"),
        reason=(
            "No speaker hypotheses were emitted. DER/JER=1.0 represents total missed "
            "speaker-attributed speech and cannot qualify as a diarization pass."
            if not hypothesis_values
            else None
        ),
    )


__all__ = [
    "MeetingWordMetrics",
    "StandardDiarizationMetrics",
    "calculate_meeting_word_metrics",
    "calculate_standard_diarization_metrics",
    "canonical_seglst",
]
