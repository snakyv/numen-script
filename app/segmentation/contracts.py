from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class SegmentationOwner(StrEnum):
    """Exclusive owner of silence removal for one audio region."""

    EXTERNAL_VAD = "external_vad"
    INTERNAL_ASR_VAD = "internal_asr_vad"
    FIXED_CHUNKS = "fixed_chunks"


class ChunkSource(StrEnum):
    """How an immutable audio chunk was assembled."""

    EXTERNAL_VAD = "vad"
    EXTERNAL_VAD_COMPACT = "vad_compact"
    EXTERNAL_VAD_CPU_SUPERCHUNK = "vad_cpu_superchunk"
    FIXED_TIME = "time"
    INTERNAL_ASR_VAD = "internal_asr_vad"


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """Immutable boundary-aware audio region passed to ASR.

    ``timeline_*`` describes the padded region extracted from the original
    recording. ``content_*`` describes the speech-bearing core when external
    VAD supplied one. The two coordinate systems prevent padding and overlap
    from silently changing absolute transcript timestamps.
    """

    id: str
    index: int
    source: ChunkSource
    timeline_start: float
    timeline_end: float
    content_start: float
    content_end: float
    left_padding: float
    right_padding: float
    overlap_left: float
    overlap_right: float
    segmentation_owner: SegmentationOwner
    internal_vad_allowed: bool
    source_window_ids: tuple[str, ...] = ()
    speech_window_index: int | None = None
    trim_before_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("AudioChunk.id must not be empty.")
        if self.index < 0:
            raise ValueError("AudioChunk.index must not be negative.")
        if self.timeline_start < 0 or self.timeline_end <= self.timeline_start:
            raise ValueError("AudioChunk timeline bounds are invalid.")
        if self.content_start < self.timeline_start or self.content_end > self.timeline_end:
            raise ValueError("AudioChunk content bounds must stay inside timeline bounds.")
        if self.content_end < self.content_start:
            raise ValueError("AudioChunk content end precedes content start.")
        if (
            min(
                self.left_padding,
                self.right_padding,
                self.overlap_left,
                self.overlap_right,
                self.trim_before_seconds,
            )
            < 0
        ):
            raise ValueError("AudioChunk padding and overlap values must not be negative.")
        if self.overlap_left >= self.duration or self.overlap_right >= self.duration:
            raise ValueError("AudioChunk overlap must be shorter than the chunk.")
        expected_internal_vad = self.segmentation_owner is SegmentationOwner.INTERNAL_ASR_VAD
        if self.internal_vad_allowed != expected_internal_vad:
            raise ValueError("AudioChunk internal_vad_allowed must match segmentation_owner.")

    @property
    def start(self) -> float:
        """Backward-compatible alias for timeline_start."""

        return self.timeline_start

    @property
    def end(self) -> float:
        """Backward-compatible alias for timeline_end."""

        return self.timeline_end

    @property
    def duration(self) -> float:
        return self.timeline_end - self.timeline_start

    @property
    def drop_overlap_before(self) -> float:
        """Legacy ASR trim used only by fixed-time overlapping chunks."""

        return self.trim_before_seconds

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source"] = self.source.value
        payload["segmentation_owner"] = self.segmentation_owner.value
        payload["duration"] = round(self.duration, 6)
        return payload
