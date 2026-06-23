from __future__ import annotations

from app.core.models import TranscriptSegment
from app.diarization.pyannote_diarizer import SpeakerTurn


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Return intersection duration between two time intervals."""

    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _midpoint(start: float, end: float) -> float:
    return start + max(0.0, end - start) / 2.0


def _nearest_turn(segment: TranscriptSegment, turns: list[SpeakerTurn]) -> SpeakerTurn | None:
    """Find nearest diarization turn when there is no direct overlap.

    This handles tiny timestamp mismatches between ASR segmentation and
    pyannote diarization boundaries.
    """

    if not turns:
        return None

    center = _midpoint(segment.start, segment.end)
    return min(turns, key=lambda turn: min(abs(center - turn.start), abs(center - turn.end)))


def assign_speakers(
    segments: list[TranscriptSegment],
    turns: list[SpeakerTurn],
    *,
    nearest_tolerance_seconds: float = 0.65,
) -> list[TranscriptSegment]:
    """Assign pyannote speaker labels to transcript segments.

    Primary strategy: choose the speaker with the largest temporal overlap.
    Fallback strategy: use the nearest diarization turn if it is very close.
    """

    if not turns:
        return segments

    turns = sorted(turns, key=lambda turn: (turn.start, turn.end, turn.speaker))

    for segment in segments:
        scores: dict[str, float] = {}

        for turn in turns:
            value = _overlap(segment.start, segment.end, turn.start, turn.end)

            if value > 0:
                scores[turn.speaker] = scores.get(turn.speaker, 0.0) + value

        if scores:
            segment.speaker = max(scores.items(), key=lambda item: item[1])[0]
            continue

        nearest = _nearest_turn(segment, turns)

        if nearest is None:
            continue

        center = _midpoint(segment.start, segment.end)
        distance = min(abs(center - nearest.start), abs(center - nearest.end))

        if distance <= nearest_tolerance_seconds:
            segment.speaker = nearest.speaker

    return segments
