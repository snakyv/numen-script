from __future__ import annotations

from pathlib import Path

from app.core.models import TranscriptSegment
from app.storage.manifest import read_json, write_json


def checkpoint_path(checkpoints_dir: Path, index: int) -> Path:
    return checkpoints_dir / f"chunk_{index:04d}.json"


def save_checkpoint(path: Path, *, status: str, segments: list[TranscriptSegment], detected_language: str | None, language_probability: float | None, speech_windows_count: int, speech_duration: float) -> None:
    write_json(path, {
        "version": 2,
        "status": status,
        "detected_language": detected_language,
        "language_probability": language_probability,
        "speech_windows_count": speech_windows_count,
        "speech_duration": speech_duration,
        "segments": [s.to_dict() for s in segments],
    })


def load_checkpoint(path: Path) -> dict:
    return read_json(path)
