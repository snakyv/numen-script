"""Bounded access to immutable, prepared mono PCM16 audio.

This is an audio-access primitive, not a streaming VAD implementation. Callers
must retain neural state, global sample offsets and the existing exclusive
segmentation owner. Each returned buffer is owned by the caller; the per-read
bound does not constrain a caller that retains many buffers at the same time.
"""

from __future__ import annotations

import math
import os
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from app.core.exceptions import MediaError


def _integer(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite_seconds(name: str, value: float, *, positive: bool) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or (value <= 0 if positive else value < 0)
    ):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'non-negative'}")


@dataclass(frozen=True, slots=True)
class AudioSourceInfo:
    sample_rate: int
    sample_count: int
    max_slice_samples: int

    @property
    def duration_seconds(self) -> float:
        return self.sample_count / self.sample_rate

    @property
    def slice_buffer_peak_bytes(self) -> int:
        """PCM16 read + owned float32 conversion, excluding neural workspace."""

        return self.max_slice_samples * 6


class Pcm16AudioSource:
    """Open a fresh, bounded read handle for each prepared-WAV range.

    File identity/metadata checks detect replacement or ordinary modification;
    they do not replace the PreparedAudioArtifact SHA-256 trust boundary.
    No mmap or file handle is retained between reads, including on Windows.
    """

    def __init__(self, path: Path | str, *, max_slice_samples: int) -> None:
        _integer("max_slice_samples", max_slice_samples, minimum=1)
        self.path = Path(path).expanduser().resolve(strict=True)
        with self.path.open("rb") as handle:
            self._identity = self._file_identity(handle)
            with self._open_wave(handle) as source:
                self._require_pcm16(source)
                rate = source.getframerate()
                count = source.getnframes()
        if rate <= 0 or count <= 0:
            raise MediaError("Prepared audio must contain samples at a valid rate.")
        if count * 2 > self._identity[2]:
            raise MediaError("Prepared WAV declares more samples than its file can contain.")
        self.info = AudioSourceInfo(rate, count, max_slice_samples)

    @staticmethod
    def _file_identity(handle: BinaryIO) -> tuple[int, int, int, int]:
        stat = os.fstat(handle.fileno())
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    @staticmethod
    def _open_wave(handle: BinaryIO) -> wave.Wave_read:
        try:
            return wave.open(handle, "rb")
        except (wave.Error, EOFError) as exc:
            raise MediaError("Prepared audio is not a supported PCM WAV.") from exc

    @staticmethod
    def _require_pcm16(source: wave.Wave_read) -> None:
        if (source.getnchannels(), source.getsampwidth(), source.getcomptype()) != (1, 2, "NONE"):
            raise MediaError("Bounded audio access requires prepared mono PCM16 WAV.")

    def read_samples(self, first_sample: int, sample_count: int) -> np.ndarray:
        _integer("first_sample", first_sample, minimum=0)
        _integer("sample_count", sample_count, minimum=1)
        if sample_count > self.info.max_slice_samples:
            raise MediaError("Requested audio slice exceeds its resource contract.")
        with self.path.open("rb") as handle:
            if self._file_identity(handle) != self._identity:
                raise MediaError("Prepared audio changed during execution.")
            with self._open_wave(handle) as source:
                self._require_pcm16(source)
                if (source.getframerate(), source.getnframes()) != (
                    self.info.sample_rate,
                    self.info.sample_count,
                ):
                    raise MediaError("Prepared audio metadata changed during execution.")
                if first_sample >= self.info.sample_count:
                    return np.empty(0, dtype=np.float32)
                count = min(sample_count, self.info.sample_count - first_sample)
                source.setpos(first_sample)
                raw = source.readframes(count)
            if self._file_identity(handle) != self._identity:
                raise MediaError("Prepared audio changed while reading a slice.")
        if len(raw) != count * 2:
            raise MediaError("Prepared audio is truncated.")
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        audio *= 1.0 / 32768.0
        return audio

    def slice(self, *, start_seconds: float, duration_seconds: float) -> np.ndarray:
        """Preserve the original timeline; do not synthesize padding here."""

        _finite_seconds("start_seconds", start_seconds, positive=False)
        _finite_seconds("duration_seconds", duration_seconds, positive=True)
        # Reject absurd values before multiplication can overflow to infinity.
        if duration_seconds > self.info.max_slice_samples / self.info.sample_rate:
            raise MediaError("Requested audio duration exceeds its resource contract.")
        if start_seconds >= self.info.duration_seconds:
            return self.read_samples(self.info.sample_count, 1)
        return self.read_samples(
            round(start_seconds * self.info.sample_rate),
            max(1, round(duration_seconds * self.info.sample_rate)),
        )

    def iter_blocks(self, *, block_samples: int) -> Iterator[tuple[int, np.ndarray]]:
        """Yield global sample offsets; consumers must not reset VAD state."""

        _integer("block_samples", block_samples, minimum=1)
        if block_samples > self.info.max_slice_samples:
            raise MediaError("Requested block size exceeds its resource contract.")
        for first_sample in range(0, self.info.sample_count, block_samples):
            yield first_sample, self.read_samples(first_sample, block_samples)