from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from app.core.models import MicroRescueCandidate, SpeechWindowPlan, TranscriptSegment


class TimedChunk(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...


_KNOWN_HALLUCINATION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bthanks?\s+for\s+watching\b",
        r"\bthank\s+you\s+for\s+watching\b",
        r"\blike\s+and\s+subscribe\b",
        r"\bsubscribe\s+to\s+(?:the|my|our)\s+channel\b",
        r"\bsubtitles?\s+by\b",
        r"\bcaptions?\s+by\b",
        r"\bamara\.org\s+community\b",
    )
)

_NO_SPEECH_FLAG = "possible_no_speech_hallucination"
_RESCUE_FLAG = "cpu_hallucination_rescue_candidate"
_LOCAL_RESCUE_FLAG = "micro_rescue_candidate"
_REVIEW_FLAG = "orchestrator_review"
_OTHER_REVIEW_EVIDENCE = {
    "high_compression_ratio",
    "too_much_text_for_duration",
    "repetition_risk",
    "ngram_repetition_risk",
    "language_drift_risk",
    "context_poisoning_risk",
    "low_confidence",
    "low_word_confidence",
    "silence_drop_candidate",
    "orchestrator_danger",
}


@dataclass(frozen=True, slots=True)
class HallucinationEvidence:
    segment_id: int
    start: float
    end: float
    text_preview: str
    vad_overlap_seconds: float | None
    vad_overlap_ratio: float | None
    chunk_tail_distance_seconds: float | None
    known_pattern: str | None
    decoder_signals: tuple[str, ...]
    risk_score: int
    eligible: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HallucinationCalibrationReport:
    detector_version: str
    segments_scanned: int
    candidates: int
    false_no_speech_flags_removed: int
    stale_review_flags_removed: int
    evidence: tuple[HallucinationEvidence, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["evidence"] = [item.to_dict() for item in self.evidence]
        return payload


def known_hallucination_pattern(text: str) -> str | None:
    normalized = " ".join((text or "").split())
    for pattern in _KNOWN_HALLUCINATION_PATTERNS:
        match = pattern.search(normalized)
        if match is not None:
            return match.group(0).lower()
    return None


def analyze_hallucination_evidence(
    segment: TranscriptSegment,
    *,
    speech_plan: SpeechWindowPlan | None,
    chunks: Sequence[TimedChunk],
    max_segment_seconds: float,
) -> HallucinationEvidence:
    duration = max(0.0, segment.duration)
    overlap_seconds, overlap_ratio = _vad_overlap(segment, speech_plan)
    tail_distance = _chunk_tail_distance(segment, chunks)
    pattern = known_hallucination_pattern(segment.text)

    decoder_signals: list[str] = []
    no_speech = segment.no_speech_prob
    avg_logprob = segment.avg_logprob
    compression = segment.compression_ratio
    if no_speech is not None and no_speech >= 0.72:
        decoder_signals.append("high_no_speech_probability")
    if avg_logprob is not None and avg_logprob <= -0.70:
        decoder_signals.append("weak_log_probability")
    if compression is not None and compression >= 2.35:
        decoder_signals.append("high_compression_ratio")

    reasons: list[str] = []
    risk_score = 0
    low_vad = overlap_ratio is not None and overlap_ratio <= 0.15
    reduced_vad = overlap_ratio is not None and overlap_ratio <= 0.35
    at_chunk_tail = tail_distance is not None and tail_distance <= 2.5
    high_no_speech = "high_no_speech_probability" in decoder_signals

    if pattern is not None:
        risk_score += 6
        reasons.append(f"known_hallucination_pattern={pattern}")
    if low_vad:
        risk_score += 6
        reasons.append(f"vad_overlap_ratio={overlap_ratio:.3f} is very low")
    elif reduced_vad:
        risk_score += 3
        reasons.append(f"vad_overlap_ratio={overlap_ratio:.3f} is low")
    if at_chunk_tail:
        risk_score += 2
        reasons.append(f"chunk_tail_distance={tail_distance:.3f}s")
    if high_no_speech:
        risk_score += 4
        reasons.append(f"no_speech_prob={no_speech:.3f}")
    if "weak_log_probability" in decoder_signals:
        risk_score += 2
        reasons.append(f"avg_logprob={avg_logprob:.3f}")
    if "high_compression_ratio" in decoder_signals:
        risk_score += 3
        reasons.append(f"compression_ratio={compression:.3f}")

    within_duration = 0.25 <= duration <= max(0.25, max_segment_seconds)
    evidence_groups = sum(
        (
            pattern is not None,
            reduced_vad,
            at_chunk_tail,
            bool(decoder_signals),
        )
    )
    eligible = bool(
        segment.text.strip()
        and within_duration
        and risk_score >= 12
        and evidence_groups >= 3
        and (
            (
                pattern is not None
                and high_no_speech
                and (reduced_vad if overlap_ratio is not None else at_chunk_tail)
            )
            or (low_vad and high_no_speech and (at_chunk_tail or len(decoder_signals) >= 2))
            or (low_vad and len(decoder_signals) >= 2 and at_chunk_tail)
        )
    )

    return HallucinationEvidence(
        segment_id=segment.id,
        start=round(segment.start, 3),
        end=round(segment.end, 3),
        text_preview=segment.text.strip()[:160],
        vad_overlap_seconds=None if overlap_seconds is None else round(overlap_seconds, 4),
        vad_overlap_ratio=None if overlap_ratio is None else round(overlap_ratio, 6),
        chunk_tail_distance_seconds=(None if tail_distance is None else round(tail_distance, 4)),
        known_pattern=pattern,
        decoder_signals=tuple(decoder_signals),
        risk_score=risk_score,
        eligible=eligible,
        reasons=tuple(reasons),
    )


def calibrate_cpu_hallucination_flags(
    segments: list[TranscriptSegment],
    *,
    speech_plan: SpeechWindowPlan | None,
    chunks: Sequence[TimedChunk],
    max_segment_seconds: float,
) -> tuple[list[TranscriptSegment], list[MicroRescueCandidate], HallucinationCalibrationReport]:
    """Replace chunk-level no-speech propagation with local acoustic evidence.

    Faster-Whisper exposes ``no_speech_prob`` per decoder window. Sentence
    splitting can copy that value and the orchestrator's chunk flag to every
    sentence, even when most of the window contains valid speech. This pass is
    deliberately CPU-fast-path-only and rebuilds that single heuristic from
    local VAD overlap, decoder evidence, a chunk-tail signal, and known templates.
    """

    candidates: list[MicroRescueCandidate] = []
    evidence_items: list[HallucinationEvidence] = []
    removed_no_speech = 0
    removed_review = 0

    for segment in segments:
        evidence = analyze_hallucination_evidence(
            segment,
            speech_plan=speech_plan,
            chunks=chunks,
            max_segment_seconds=max_segment_seconds,
        )
        flags = set(segment.quality_flags)
        had_no_speech = _NO_SPEECH_FLAG in flags

        if evidence.eligible:
            flags.update({_NO_SPEECH_FLAG, _LOCAL_RESCUE_FLAG, _RESCUE_FLAG})
            candidates.append(
                MicroRescueCandidate(
                    segment_id=segment.id,
                    start=segment.start,
                    end=segment.end,
                    text=segment.text,
                    reasons=list(evidence.reasons),
                    risk_score=evidence.risk_score,
                    dominant_script=None,
                    detected_language=None,
                    language_probability=None,
                    kind="hallucination_safe",
                    vad_overlap_seconds=evidence.vad_overlap_seconds,
                    vad_overlap_ratio=evidence.vad_overlap_ratio,
                    chunk_tail_distance_seconds=evidence.chunk_tail_distance_seconds,
                    known_pattern=evidence.known_pattern,
                )
            )
            evidence_items.append(evidence)
        else:
            flags.discard(_RESCUE_FLAG)
            if had_no_speech:
                flags.discard(_NO_SPEECH_FLAG)
                removed_no_speech += 1
            if (
                _REVIEW_FLAG in flags
                and had_no_speech
                and flags.isdisjoint(_OTHER_REVIEW_EVIDENCE)
                and _LOCAL_RESCUE_FLAG not in flags
            ):
                flags.discard(_REVIEW_FLAG)
                removed_review += 1

        segment.quality_flags = sorted(flags)

    candidates.sort(key=lambda item: (item.risk_score, -item.duration), reverse=True)
    report = HallucinationCalibrationReport(
        detector_version="cpu-hallucination-guard-v1",
        segments_scanned=len(segments),
        candidates=len(candidates),
        false_no_speech_flags_removed=removed_no_speech,
        stale_review_flags_removed=removed_review,
        evidence=tuple(evidence_items),
    )
    return segments, candidates, report


def _vad_overlap(
    segment: TranscriptSegment,
    speech_plan: SpeechWindowPlan | None,
) -> tuple[float | None, float | None]:
    if speech_plan is None or not speech_plan.enabled or not speech_plan.windows:
        return None, None

    intervals: list[tuple[float, float]] = []
    for window in speech_plan.windows:
        cursor = window.effective_content_start
        content_end = window.effective_content_end
        for gap in sorted(window.internal_silences, key=lambda item: (item.start, item.end)):
            gap_start = min(content_end, max(cursor, gap.start))
            gap_end = min(content_end, max(gap_start, gap.end))
            if gap_start > cursor:
                intervals.append((cursor, gap_start))
            cursor = max(cursor, gap_end)
        if content_end > cursor:
            intervals.append((cursor, content_end))

    overlap = sum(max(0.0, min(segment.end, end) - max(segment.start, start)) for start, end in intervals)
    duration = max(1e-9, segment.duration)
    return overlap, min(1.0, overlap / duration)


def _chunk_tail_distance(
    segment: TranscriptSegment,
    chunks: Sequence[TimedChunk],
) -> float | None:
    if not chunks:
        return None
    overlapping = [
        chunk
        for chunk in chunks
        if float(chunk.end) >= segment.start - 0.25 and float(chunk.start) <= segment.end + 0.25
    ]
    candidates = overlapping or list(chunks)
    return min(abs(float(chunk.end) - segment.end) for chunk in candidates)
