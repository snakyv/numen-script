from __future__ import annotations

from pathlib import Path

from app.core.exceptions import OptionalFeatureError
from app.core.models import TranscriptSegment


class WhisperXAligner:
    """Optional wrapper for WhisperX forced alignment.

    The project already stores faster-whisper word timestamps when --word-timestamps is enabled.
    This class is prepared for installations where whisperx is available.
    """

    def __init__(self, device: str = "cpu") -> None:
        try:
            import whisperx  # noqa: F401
        except Exception as exc:
            raise OptionalFeatureError("Не установлен whisperx. Выполните: pip install whisperx") from exc
        self.device = device

    def align(self, audio_path: Path, segments: list[TranscriptSegment], language: str) -> list[TranscriptSegment]:
        # WhisperX has changing APIs across versions. To keep the main project stable,
        # this wrapper intentionally fails safe instead of corrupting timestamps.
        raise OptionalFeatureError(
            "WhisperX alignment wrapper подключён, но конкретная версия API должна быть адаптирована под установленный whisperx. "
            "Используйте --word-timestamps как стабильный режим или доработайте этот модуль под свою версию whisperx."
        )
