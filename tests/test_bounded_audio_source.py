from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
import tracemalloc
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.core.exceptions import MediaError
from app.media.audio_source import Pcm16AudioSource
from app.media.decoder import decode_audio_for_slicing


def _write_wav(path: Path, samples: np.ndarray, *, channels: int = 1, width: int = 2) -> None:
    with wave.open(str(path), "wb") as source:
        source.setnchannels(channels)
        source.setsampwidth(width)
        source.setframerate(16_000)
        source.writeframes(samples.tobytes())


class BoundedAudioSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root / "input.wav"
        self.samples = np.arange(-16_000, 16_000, dtype="<i2")
        _write_wav(self.path, self.samples)
        self.source = Pcm16AudioSource(self.path, max_slice_samples=8_000)

    def test_metadata(self) -> None:
        self.assertEqual(self.source.info.sample_count, 32_000)
        self.assertEqual(self.source.info.sample_rate, 16_000)
        self.assertEqual(self.source.info.duration_seconds, 2)
        self.assertEqual(self.source.info.slice_buffer_peak_bytes, 48_000)

    def test_read_matches_pcm_without_normalizing_or_dropping_time(self) -> None:
        actual = self.source.slice(start_seconds=1.0, duration_seconds=0.5)
        np.testing.assert_array_equal(actual, self.samples[16_000:24_000] / np.float32(32768))
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(actual.flags.owndata)

    def test_slice_cap_is_enforced_before_allocation(self) -> None:
        with self.assertRaises(MediaError):
            self.source.read_samples(0, 8_001)
        with self.assertRaises(MediaError):
            self.source.slice(start_seconds=0, duration_seconds=0.50001)

    def test_invalid_sample_offsets(self) -> None:
        for offset in (-1, True, 0.5):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                self.source.read_samples(offset, 1)

    def test_invalid_sample_counts(self) -> None:
        for count in (0, -1, True, 0.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.source.read_samples(0, count)

    def test_invalid_constructor_caps(self) -> None:
        for cap in (0, -1, True, 0.5):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                Pcm16AudioSource(self.path, max_slice_samples=cap)

    def test_invalid_start_times(self) -> None:
        for start in (-1, float("nan"), float("inf"), True):
            with self.subTest(start=start), self.assertRaises(ValueError):
                self.source.slice(start_seconds=start, duration_seconds=0.1)

    def test_invalid_durations(self) -> None:
        for duration in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                self.source.slice(start_seconds=0, duration_seconds=duration)

    def test_eof_is_clipped_without_synthetic_padding(self) -> None:
        self.assertEqual(self.source.read_samples(31_000, 8_000).shape, (1_000,))
        self.assertEqual(self.source.read_samples(32_000, 1).shape, (0,))

    def test_huge_finite_start_does_not_overflow(self) -> None:
        self.assertEqual(
            self.source.slice(start_seconds=1e308, duration_seconds=0.1).shape,
            (0,),
        )

    def test_blocks_preserve_global_offsets_and_complete_sample_coverage(self) -> None:
        blocks = list(self.source.iter_blocks(block_samples=7_000))
        self.assertEqual([offset for offset, _ in blocks], [0, 7_000, 14_000, 21_000, 28_000])
        joined = np.concatenate([audio for _, audio in blocks])
        np.testing.assert_array_equal(joined, self.samples / np.float32(32768))

    def test_invalid_block_sizes(self) -> None:
        for count in (0, -1, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                list(self.source.iter_blocks(block_samples=count))
        with self.assertRaises(MediaError):
            list(self.source.iter_blocks(block_samples=8_001))

    def test_file_modification_is_rejected(self) -> None:
        with self.path.open("ab") as handle:
            handle.write(b"unexpected")
        with self.assertRaises(MediaError):
            self.source.read_samples(0, 1)

    def test_same_size_replacement_is_rejected(self) -> None:
        replacement = self.root / "replacement.wav"
        _write_wav(replacement, -self.samples)
        replacement.replace(self.path)
        with self.assertRaises(MediaError):
            self.source.read_samples(0, 1)

    def test_handles_are_closed_and_returned_arrays_are_independent(self) -> None:
        first = self.source.read_samples(0, 8_000)
        second = self.source.read_samples(0, 8_000)
        first[:] = 0
        self.assertTrue(np.any(second != 0))
        moved = self.root / "moved.wav"
        self.path.replace(moved)
        moved.unlink()

    def test_concurrent_reads_have_independent_positions(self) -> None:
        offsets = [0, 4_000, 8_000, 12_000]
        with ThreadPoolExecutor(max_workers=4) as executor:
            actual = list(executor.map(lambda offset: self.source.read_samples(offset, 1_000), offsets))
        for offset, audio in zip(offsets, actual, strict=True):
            np.testing.assert_array_equal(audio, self.samples[offset:offset + 1_000] / np.float32(32768))

    def test_stereo_is_not_silently_downmixed(self) -> None:
        _write_wav(self.path, self.samples, channels=2)
        with self.assertRaises(MediaError):
            Pcm16AudioSource(self.path, max_slice_samples=1)

    def test_non_pcm16_is_not_silently_reinterpreted(self) -> None:
        _write_wav(self.path, np.zeros(100, dtype=np.uint8), width=1)
        with self.assertRaises(MediaError):
            Pcm16AudioSource(self.path, max_slice_samples=1)

    def test_empty_audio_is_rejected(self) -> None:
        _write_wav(self.path, np.empty(0, dtype="<i2"))
        with self.assertRaises(MediaError):
            Pcm16AudioSource(self.path, max_slice_samples=1)

    def test_invalid_wav_is_rejected(self) -> None:
        self.path.write_bytes(b"not audio")
        with self.assertRaises(MediaError):
            Pcm16AudioSource(self.path, max_slice_samples=1)

    def test_truncated_declared_payload_is_rejected(self) -> None:
        with self.path.open("r+b") as handle:
            handle.truncate(50)
        with self.assertRaises(MediaError):
            Pcm16AudioSource(self.path, max_slice_samples=1)

    def test_four_hour_sparse_wav_read_has_bounded_allocation(self) -> None:
        # Sparse fixture: logical 4-hour PCM payload, not 4 hours of inference.
        frames = 4 * 3600 * 16_000
        size = frames * 2
        path = self.root / "four-hours.wav"
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", size + 36, b"WAVE", b"fmt ", 16, 1, 1,
            16_000, 32_000, 2, 16, b"data", size,
        )
        with path.open("wb") as handle:
            handle.write(header)
            handle.seek(size + 43)
            handle.write(b"\0")
        source = Pcm16AudioSource(path, max_slice_samples=16_000)
        tracemalloc.start()
        try:
            audio = source.read_samples(frames - 16_000, 16_000)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(audio.nbytes, 64_000)
        self.assertLess(peak, 1024 * 1024)
        self.assertEqual(source.info.sample_count, frames)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for the integration probe")
    def test_real_ffmpeg_matches_existing_ram_and_mmap_decoder(self) -> None:
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                "-i", "sine=frequency=440:duration=2", "-ar", "16000",
                "-ac", "1", "-c:a", "pcm_s16le", "-y", str(self.path),
            ],
            check=True,
            timeout=15,
            capture_output=True,
        )
        source = Pcm16AudioSource(self.path, max_slice_samples=8_000)
        for available, expected_storage in ((4 * 1024**3, "memory"), (256 * 1024**2, "mmap")):
            with (
                self.subTest(storage=expected_storage),
                decode_audio_for_slicing(
                    self.path, 16_000, duration_seconds=2, temp_dir=self.root / expected_storage,
                    max_in_memory_mb=256, min_free_ram_mb=1536, available_ram_bytes=available,
                ) as legacy,
            ):
                self.assertEqual(legacy.storage, expected_storage)
                np.testing.assert_array_equal(
                    source.slice(start_seconds=0.5, duration_seconds=0.5),
                    legacy.slice(start_seconds=0.5, duration_seconds=0.5),
                )


if __name__ == "__main__":
    unittest.main()