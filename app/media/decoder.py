from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from app.core.exceptions import MediaError
from app.media.probe import run_command


def format_seconds_for_ffmpeg(value: float) -> str:
    return f"{value:.3f}"


def decode_audio_to_float32(input_path: Path, sample_rate: int) -> np.ndarray:
    """Decode a full media/audio file once into mono float32 PCM.

    This is the fast path for realtime_quality jobs. Instead of invoking FFmpeg
    for every VAD chunk, the pipeline decodes the prepared source once and slices
    the numpy array by sample index. The output is normalized to [-1.0, 1.0].
    """

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]

    try:
        completed = subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
        raise MediaError(f"FFmpeg audio decode failed: {stderr}") from exc

    if not completed.stdout:
        raise MediaError(f"FFmpeg returned empty audio stream for: {input_path}")

    pcm = np.frombuffer(completed.stdout, dtype=np.int16)
    if pcm.size == 0:
        raise MediaError(f"Decoded audio is empty: {input_path}")

    # One owned float32 buffer for the whole prepared source. Chunk extraction
    # later returns sample-index views into this array whenever possible.
    audio = pcm.astype(np.float32, copy=True)
    audio *= 1.0 / 32768.0
    return audio


def slice_audio_array(
    audio: np.ndarray,
    *,
    start_seconds: float,
    duration_seconds: float,
    sample_rate: int,
) -> np.ndarray:
    """Return a contiguous mono float32 audio slice for Faster-Whisper.

    Empty/short ranges are padded with zeros to keep faster-whisper from failing
    on very small VAD windows. Timestamps remain global because the ASR engine
    receives chunk_start_seconds separately.
    """

    safe_start = max(0.0, float(start_seconds))
    safe_duration = max(0.05, float(duration_seconds))
    start_sample = max(0, int(round(safe_start * sample_rate)))
    end_sample = max(start_sample + 1, int(round((safe_start + safe_duration) * sample_rate)))
    # 1-D NumPy slicing with step=1 is a zero-copy view. Keep it that way for
    # normal chunks; only allocate when padding is required for tiny ranges.
    chunk = audio[start_sample:min(end_sample, audio.shape[0])]

    min_samples = max(1, int(round(0.25 * sample_rate)))
    if chunk.shape[0] < min_samples:
        padded = np.zeros(min_samples, dtype=np.float32)
        if chunk.shape[0] > 0:
            padded[: chunk.shape[0]] = np.asarray(chunk, dtype=np.float32)
        return padded

    if chunk.dtype != np.float32:
        return chunk.astype(np.float32, copy=False)
    return chunk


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
