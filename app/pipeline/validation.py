from __future__ import annotations

from collections.abc import Sequence

from app.core.models import TranscriptSegment
from app.pipeline.errors import StageValidationError


def validate_segments(
    segments: Sequence[TranscriptSegment],
    *,
    audio_duration_seconds: float | None = None,
    require_monotonic: bool = True,
) -> None:
    previous_start = -1.0
    for index, segment in enumerate(segments):
        if segment.start < 0:
            raise StageValidationError(f"Segment {index} starts before zero.")
        if segment.end <= segment.start:
            raise StageValidationError(f"Segment {index} has an invalid time range.")
        if audio_duration_seconds is not None and segment.end > audio_duration_seconds + 0.25:
            raise StageValidationError(f"Segment {index} ends outside the audio timeline.")
        if require_monotonic and segment.start + 1e-6 < previous_start:
            raise StageValidationError("Segments are not sorted by start timestamp.")
        previous_start = segment.start
