from __future__ import annotations

import math
import shutil
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import MediaError
from app.core.resource_contract import ResourceUnavailableError
from app.media.audio_source import Pcm16AudioSource
from app.media.probe import run_command

_FLOAT32_BYTES = 4
_MIB = 1024 * 1024


@dataclass(slots=True)
class DecodedAudioBuffer:
    """Bounded decoded PCM storage with zero-copy RAM slices or mmap-backed reads.

    The mmap mode intentionally copies only the requested superchunk. Keeping no
    live file mapping between ASR calls makes cleanup reliable on Windows while
    bounding resident RAM to roughly one superchunk.
    """

    sample_rate: int
    sample_count: int
    storage: str
    estimated_bytes: int
    available_ram_before_bytes: int | None
    samples: np.ndarray | None = None
    mmap_path: Path | None = None
    pcm_source: Pcm16AudioSource | None = None

    def slice(self, *, start_seconds: float, duration_seconds: float) -> np.ndarray:
        if self.pcm_source is not None:
            safe_start = float(start_seconds)
            safe_duration = float(duration_seconds)
            if not math.isfinite(safe_start) or not math.isfinite(safe_duration):
                raise ResourceUnavailableError("Audio slice bounds must be finite.")
            safe_start = max(0.0, safe_start)
            safe_duration = max(0.05, safe_duration)
            if safe_duration * self.sample_rate > self.pcm_source.info.max_slice_samples + 0.5:
                raise ResourceUnavailableError("Requested audio slice exceeds the execution contract.")
            try:
                chunk = self.pcm_source.slice(
                    start_seconds=safe_start, duration_seconds=safe_duration,
                )
            except (MediaError, OSError) as exc:
                raise ResourceUnavailableError("Prepared bounded audio is no longer usable.") from exc
            min_samples = max(1, int(round(0.25 * self.sample_rate)))
            if len(chunk) < min_samples:
                padded = np.zeros(min_samples, dtype=np.float32)
                padded[:len(chunk)] = chunk
                return padded
            return chunk
        if self.samples is not None:
            return slice_audio_array(
                self.samples,
                start_seconds=start_seconds,
                duration_seconds=duration_seconds,
                sample_rate=self.sample_rate,
            )

        if self.mmap_path is None:
            raise RuntimeError("Decoded audio buffer has already been closed.")

        safe_start = max(0.0, float(start_seconds))
        safe_duration = max(0.05, float(duration_seconds))
        start_sample = max(0, int(round(safe_start * self.sample_rate)))
        end_sample = max(
            start_sample + 1,
            int(round((safe_start + safe_duration) * self.sample_rate)),
        )
        min_samples = max(1, int(round(0.25 * self.sample_rate)))
        available_end = min(end_sample, self.sample_count)
        read_count = max(0, available_end - start_sample)
        if read_count <= 0:
            return np.zeros(min_samples, dtype=np.float32)

        mapping = np.memmap(
            self.mmap_path,
            dtype="<f4",
            mode="r",
            offset=start_sample * _FLOAT32_BYTES,
            shape=(read_count,),
        )
        try:
            chunk = np.array(mapping, dtype=np.float32, copy=True)
        finally:
            raw_mapping = getattr(mapping, "_mmap", None)
            if raw_mapping is not None:
                raw_mapping.close()

        if chunk.shape[0] >= min_samples:
            return chunk
        padded = np.zeros(min_samples, dtype=np.float32)
        padded[: chunk.shape[0]] = chunk
        return padded

    @property
    def full_audio(self) -> np.ndarray | None:
        """Return full PCM only when it is already resident in bounded RAM."""

        return self.samples

    def close(self) -> None:
        self.samples = None
        self.pcm_source = None
        path = self.mmap_path
        self.mmap_path = None
        if path is not None:
            remove_file_silent(path)

    def __enter__(self) -> DecodedAudioBuffer:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        # Best-effort safety net for cancellation/error paths. mmap slices never
        # retain a live mapping, so removing the backing file is safe on Windows.
        with suppress(Exception):
            self.close()

    def to_dict(self) -> dict[str, Any]:
        return {
            "storage": self.storage,
            "sample_rate": self.sample_rate,
            "sample_count": self.sample_count,
            "duration_seconds": round(self.sample_count / max(1, self.sample_rate), 4),
            "estimated_mb": round(self.estimated_bytes / _MIB, 3),
            "available_ram_before_mb": (
                None
                if self.available_ram_before_bytes is None
                else round(self.available_ram_before_bytes / _MIB, 3)
            ),
        }


def decode_audio_for_slicing(
    input_path: Path,
    sample_rate: int,
    *,
    duration_seconds: float,
    temp_dir: Path,
    max_in_memory_mb: int,
    min_free_ram_mb: int,
    available_ram_bytes: int | None = None,
) -> DecodedAudioBuffer:
    """Decode once into RAM when safe, otherwise into mmap-backed float32 PCM."""

    estimated_samples = max(1, int(math.ceil(max(0.0, duration_seconds) * sample_rate)))
    estimated_bytes = estimated_samples * _FLOAT32_BYTES
    if available_ram_bytes is None:
        from app.core.memory_capacity import probe_memory_capacity

        available_ram_bytes = probe_memory_capacity().available_bytes

    memory_cap_bytes = max(16, int(max_in_memory_mb)) * _MIB
    reserve_bytes = max(256, int(min_free_ram_mb)) * _MIB
    estimated_peak_bytes = estimated_bytes + estimated_samples * 2
    # Missing RAM telemetry is not permission to risk a large allocation. The
    # mmap route remains deterministic and bounds resident memory to one slice.
    ram_headroom_safe = (
        available_ram_bytes is not None
        and available_ram_bytes - estimated_peak_bytes >= reserve_bytes
    )
    if estimated_bytes <= memory_cap_bytes and ram_headroom_safe:
        samples = decode_audio_to_float32(input_path, sample_rate)
        return DecodedAudioBuffer(
            sample_rate=sample_rate,
            sample_count=int(samples.shape[0]),
            storage="memory",
            estimated_bytes=int(samples.nbytes),
            available_ram_before_bytes=available_ram_bytes,
            samples=samples,
        )

    temp_dir.mkdir(parents=True, exist_ok=True)
    mmap_path = temp_dir / "cpu_fast_audio.f32"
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
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-y",
        str(mmap_path),
    ]
    run_command(command)
    if not mmap_path.exists():
        raise MediaError(f"FFmpeg did not create mmap PCM: {mmap_path}")
    decoded_bytes = mmap_path.stat().st_size
    if decoded_bytes < _FLOAT32_BYTES or decoded_bytes % _FLOAT32_BYTES:
        remove_file_silent(mmap_path)
        raise MediaError(f"Decoded mmap PCM has invalid size: {decoded_bytes}")
    return DecodedAudioBuffer(
        sample_rate=sample_rate,
        sample_count=decoded_bytes // _FLOAT32_BYTES,
        storage="mmap",
        estimated_bytes=decoded_bytes,
        available_ram_before_bytes=available_ram_bytes,
        mmap_path=mmap_path,
    )


def select_language_probe_range(
    speech_plan: Any,
    *,
    total_duration_seconds: float,
    probe_seconds: float,
) -> tuple[float, float, float]:
    """Select the densest deterministic speech-bearing interval for one probe."""

    total_duration = max(0.05, float(total_duration_seconds))
    requested = max(5.0, min(30.0, float(probe_seconds)))
    duration = min(requested, total_duration)
    windows = list(getattr(speech_plan, "windows", ()) or ())
    if not windows:
        return 0.0, duration, 0.0

    latest_start = max(0.0, total_duration - duration)
    starts = {0.0}
    for window in windows:
        content_start = max(0.0, float(window.effective_content_start))
        content_end = min(total_duration, float(window.effective_content_end))
        starts.add(min(content_start, latest_start))
        starts.add(min(max(0.0, content_end - duration), latest_start))

    def speech_overlap(start: float) -> float:
        end = start + duration
        return sum(
            max(
                0.0,
                min(end, float(window.effective_content_end))
                - max(start, float(window.effective_content_start)),
            )
            for window in windows
        )

    selected_start = max(
        sorted(starts),
        key=lambda start: (speech_overlap(start), -start),
    )
    return (
        round(selected_start, 6),
        round(duration, 6),
        round(speech_overlap(selected_start), 6),
    )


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
