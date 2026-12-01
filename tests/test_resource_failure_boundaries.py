from __future__ import annotations

import logging
import sys
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from app.core.config import AppConfig
from app.core.micro_rescue import MicroRescueController
from app.core.models import MicroRescueCandidate, TargetLanguagePolicy, TranscriptSegment
from app.core.resource_contract import ResourceUnavailableError
from app.media.audio_source import Pcm16AudioSource
from app.media.decoder import DecodedAudioBuffer
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError
from app.vad import streaming
from app.vad.speech_windows import detect_speech_window_plan


def audio_source(tmp_path: Path) -> Pcm16AudioSource:
    path = tmp_path / "prepared.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.zeros(32000, dtype="<i2").tobytes())
    return Pcm16AudioSource(path, max_slice_samples=16000)


@pytest.mark.parametrize("duration", [1.1, float("inf"), float("nan")])
def test_bounded_decoder_raises_typed_denial_for_oversized_or_invalid_slice(
    tmp_path: Path, duration: float,
) -> None:
    source = audio_source(tmp_path)
    with DecodedAudioBuffer(
        sample_rate=16000, sample_count=32000, storage="pcm_file",
        estimated_bytes=96000, available_ram_before_bytes=None, pcm_source=source,
    ) as buffer:
        with pytest.raises(ResourceUnavailableError):
            buffer.slice(start_seconds=0, duration_seconds=duration)
        assert buffer.slice(start_seconds=1.9, duration_seconds=0.1).shape == (4000,)
    with pytest.raises(RuntimeError, match="closed"):
        buffer.slice(start_seconds=0, duration_seconds=0.1)


def test_micro_rescue_resource_denial_is_not_a_successful_rejected_candidate() -> None:
    controller = MicroRescueController(
        engine=object(), config=AppConfig.from_env(), logger=logging.getLogger("resource-test"),
    )

    def deny(_start: float, _duration: float) -> np.ndarray:
        raise ResourceUnavailableError("slice exceeds budget")

    with pytest.raises(ResourceUnavailableError, match="budget"):
        controller._attempt_rescue(
            audio=None, sample_rate=16000,
            segment=TranscriptSegment(id=1, start=0, end=2, text="hello"),
            candidate=MicroRescueCandidate(segment_id=1, start=0, end=2, text="hello"),
            policy=TargetLanguagePolicy(file_language="en"),
            audio_slicer=deny,
        )


@pytest.mark.parametrize(
    "error_type", [PipelineCancelledError, PipelineOwnershipLostError, ResourceUnavailableError],
)
def test_streaming_vad_preserves_control_errors_without_legacy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception],
) -> None:
    package = ModuleType("faster_whisper")
    audio = ModuleType("faster_whisper.audio")
    vad = ModuleType("faster_whisper.vad")
    full_decode_calls: list[bool] = []
    audio.decode_audio = lambda *_a, **_k: full_decode_calls.append(True)  # type: ignore[attr-defined]
    vad.VadOptions = SimpleNamespace  # type: ignore[attr-defined]
    vad.get_speech_timestamps = lambda *_a, **_k: []  # type: ignore[attr-defined]
    for name, module in (
        ("faster_whisper", package), ("faster_whisper.audio", audio),
        ("faster_whisper.vad", vad),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    def stop(*_args, **_kwargs):
        raise error_type("stop")

    monkeypatch.setattr(streaming, "detect_streaming_speech", stop)
    settings = SimpleNamespace(
        vad_filter=True, vad_threshold=0.5, vad_min_speech_duration_ms=250,
        vad_max_speech_duration_s=30, vad_min_silence_duration_ms=500, vad_speech_pad_ms=0,
    )
    source = audio_source(tmp_path)
    with pytest.raises(error_type, match="stop"):
        detect_speech_window_plan(
            source.path, settings, 16000, audio_source=source, total_duration_seconds=2,
        )
    assert not full_decode_calls