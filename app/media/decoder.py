from __future__ import annotations

import shutil
from pathlib import Path

from app.core.exceptions import MediaError
from app.media.probe import run_command


def format_seconds_for_ffmpeg(value: float) -> str:
    return f"{value:.3f}"


def _audio_filters(*, audio_enhance: bool, normalize_audio: bool, remove_silence: bool) -> str | None:
    filters: list[str] = []
    if audio_enhance:
        # Conservative filters: highpass removes rumble, loudnorm normalizes speech without aggressive denoise.
        filters.extend(["highpass=f=80", "loudnorm=I=-16:TP=-1.5:LRA=11"])
    elif normalize_audio:
        filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    if remove_silence:
        filters.append("silenceremove=start_periods=1:start_duration=0.4:start_threshold=-45dB")
    return ",".join(filters) if filters else None


def extract_audio_chunk(
    input_path: Path,
    output_wav_path: Path,
    start_seconds: float,
    duration_seconds: float,
    sample_rate: int,
    *,
    audio_enhance: bool = False,
    normalize_audio: bool = False,
    remove_silence: bool = False,
) -> None:
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        format_seconds_for_ffmpeg(start_seconds),
        "-t",
        format_seconds_for_ffmpeg(duration_seconds),
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
    ]
    filters = _audio_filters(
        audio_enhance=audio_enhance,
        normalize_audio=normalize_audio,
        remove_silence=remove_silence,
    )
    if filters:
        command.extend(["-af", filters])
    command.extend(["-c:a", "pcm_s16le", "-y", str(output_wav_path)])
    run_command(command)
    if not output_wav_path.exists():
        raise MediaError(f"FFmpeg не создал WAV-файл: {output_wav_path}")


def remove_file_silent(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def remove_directory_silent(path: Path) -> None:
    try:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def human_duration(seconds: float) -> str:
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
