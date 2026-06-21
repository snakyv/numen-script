from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from app.core.models import TranscriptSegment


class ASREngine(ABC):
    @abstractmethod
    def transcribe_chunk(self, chunk_file: Path, *, chunk_start_seconds: float, drop_overlap_before: float) -> tuple[list[TranscriptSegment], str, float | None, dict[str, Any]]:
        raise NotImplementedError
