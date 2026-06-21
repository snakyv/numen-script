from __future__ import annotations

from app.core.models import TranscriptSegment
from app.diarization.pyannote_diarizer import SpeakerTurn


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speakers(segments: list[TranscriptSegment], turns: list[SpeakerTurn]) -> list[TranscriptSegment]:
    if not turns:
        return segments
    for seg in segments:
        scores: dict[str, float] = {}
        for turn in turns:
            value = _overlap(seg.start, seg.end, turn.start, turn.end)
            if value > 0:
                scores[turn.speaker] = scores.get(turn.speaker, 0.0) + value
        if scores:
            seg.speaker = max(scores.items(), key=lambda item: item[1])[0]
    return segments
