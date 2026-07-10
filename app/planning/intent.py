from __future__ import annotations

from dataclasses import dataclass

from app.core.config import AppConfig


@dataclass(frozen=True, slots=True)
class TranscriptionIntent:
    """Minimal product-level intent separated from low-level ASR controls."""

    language: str
    diarization: bool
    word_timestamps: bool
    quality_mode: str = "automatic"

    @classmethod
    def from_config(cls, config: AppConfig) -> TranscriptionIntent:
        quality_mode = "automatic" if config.profile == "auto" else config.profile
        return cls(
            language=str(config.language or "auto"),
            diarization=bool(config.diarize),
            word_timestamps=bool(config.word_timestamps or config.align_words),
            quality_mode=quality_mode,
        )
