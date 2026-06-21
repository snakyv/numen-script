from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.models import RuntimeSettings


def detect_speech_windows(chunk_file: Path, settings: RuntimeSettings, sample_rate: int) -> tuple[int, float]:
    """Returns count and voiced duration.

    This is used for reporting only. ASR itself also uses faster-whisper VAD when enabled.
    """
    if not settings.vad_filter:
        return 0, 0.0
    try:
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        audio = decode_audio(str(chunk_file), sampling_rate=sample_rate)
        options = VadOptions(
            threshold=settings.vad_threshold,
            min_speech_duration_ms=settings.vad_min_speech_duration_ms,
            max_speech_duration_s=settings.vad_max_speech_duration_s,
            min_silence_duration_ms=settings.vad_min_silence_duration_ms,
            speech_pad_ms=settings.vad_speech_pad_ms,
        )
        timestamps = get_speech_timestamps(audio, vad_options=options, sampling_rate=sample_rate)
        duration = 0.0
        for item in timestamps:
            duration += max(0.0, (float(item["end"]) - float(item["start"])) / sample_rate)
        return len(timestamps), duration
    except Exception:
        return 0, 0.0
