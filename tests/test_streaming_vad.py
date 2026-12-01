from __future__ import annotations

import importlib.util
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.media.audio_source import Pcm16AudioSource
from app.vad.streaming import iter_speech_probabilities, speech_timestamps_from_probabilities


def options(**overrides):
    values = dict(
        threshold=0.5,
        neg_threshold=None,
        min_speech_duration_ms=250,
        max_speech_duration_s=30.0,
        min_silence_duration_ms=500,
        speech_pad_ms=0,
    )
    return SimpleNamespace(**(values | overrides))


def source(tmp_path: Path, samples: np.ndarray, *, cap: int = 1024) -> Pcm16AudioSource:
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.astype("<i2").tobytes())
    return Pcm16AudioSource(path, max_slice_samples=cap)


class StatefulSession:
    def __init__(self):
        self.inputs = []
        self.states = []

    def get_inputs(self):
        return [SimpleNamespace(name=name) for name in ("input", "h", "c")]

    def run(self, _outputs, feed):
        self.inputs.append(feed["input"].copy())
        self.states.append(feed["h"].copy())
        count = len(feed["input"])
        return np.ones((count, 1), dtype=np.float32), feed["h"] + count, feed["c"] + count


@pytest.mark.parametrize("count", [1, 511, 512, 513, 1024, 1025, 8192])
def test_streaming_context_state_padding_and_frame_count(tmp_path: Path, count: int) -> None:
    samples = np.arange(count, dtype=np.int16)
    session = StatefulSession()
    probabilities = list(iter_speech_probabilities(source(tmp_path, samples), session=session))
    assert len(probabilities) == count // 512 + 1
    batches = np.concatenate(session.inputs)
    expected = np.pad(samples.astype(np.float32) / 32768, (0, 512 - count % 512))
    np.testing.assert_array_equal(batches[:, 64:].reshape(-1), expected)
    np.testing.assert_array_equal(batches[0, :64], np.zeros(64))
    for index in range(1, len(batches)):
        np.testing.assert_array_equal(batches[index, :64], batches[index - 1, -64:])
    for index in range(1, len(session.states)):
        assert session.states[index][0, 0, 0] > session.states[index - 1][0, 0, 0]
    assert max(len(batch) for batch in session.inputs) <= 2


def test_cancellation_interrupts_before_next_native_batch(tmp_path: Path) -> None:
    session = StatefulSession()

    def cancel():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        list(iter_speech_probabilities(source(tmp_path, np.zeros(5000)), session=session, check_active=cancel))
    assert not session.inputs


@pytest.mark.skipif(
    importlib.util.find_spec("faster_whisper") is None,
    reason="Neural decoder dependency is optional in clean tests",
)
def test_real_upstream_file_decoder_accepts_the_supported_pyav_api(tmp_path: Path) -> None:
    from faster_whisper.audio import decode_audio

    samples = np.arange(-8000, 8000, dtype=np.int16)
    prepared = source(tmp_path, samples, cap=16000)
    decoded = decode_audio(str(prepared.path), sampling_rate=16000)
    np.testing.assert_array_equal(decoded, samples.astype(np.float32) / 32768)


def test_reducer_tracks_speech_across_arbitrary_probability_batches() -> None:
    probabilities = iter([0.0] * 10 + [0.95] * 80 + [0.0] * 50)
    result = speech_timestamps_from_probabilities(
        probabilities, vad_options=options(), sample_count=140 * 512,
    )
    assert result == [{"start": 10 * 512, "end": 90 * 512}]


@pytest.mark.skipif(importlib.util.find_spec("faster_whisper") is None, reason="Neural VAD dependency is optional in clean tests")
@pytest.mark.parametrize("pad_ms", [0, 120])
def test_probability_reducer_matches_pinned_upstream(monkeypatch, pad_ms: int) -> None:
    import faster_whisper.vad as upstream

    rng = np.random.default_rng(42)
    for _ in range(20):
        count = 500
        probabilities = rng.choice([0.0, 0.4, 0.95], count).astype(np.float32)
        monkeypatch.setattr(upstream, "get_vad_model", lambda p=probabilities: lambda _: p)
        audio = np.zeros((count - 1) * 512, dtype=np.float32)
        config = options(speech_pad_ms=pad_ms, max_speech_duration_s=1.5)
        expected = upstream.get_speech_timestamps(audio, vad_options=config)
        actual = speech_timestamps_from_probabilities(
            iter(probabilities), vad_options=config, sample_count=len(audio),
        )
        assert actual == expected


@pytest.mark.skipif(importlib.util.find_spec("faster_whisper") is None, reason="Neural VAD dependency is optional in clean tests")
@pytest.mark.parametrize("count", [512, 4097, 10000])
def test_real_onnx_probabilities_match_whole_file_model(tmp_path: Path, count: int) -> None:
    from faster_whisper.vad import get_vad_model

    rng = np.random.default_rng(17)
    samples = rng.integers(-16000, 16000, count, dtype=np.int16)
    audio = samples.astype(np.float32) / 32768
    expected = np.asarray(get_vad_model()(np.pad(audio, (0, 512 - count % 512)))).reshape(-1)
    actual = np.asarray(list(iter_speech_probabilities(source(tmp_path, samples))))
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6)