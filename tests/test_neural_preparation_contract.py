from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from app.audio.backends.base import EnhancementRequest, EnhancementResult
from app.audio.backends.deepfilter_backend import DeepFilterBackend
from app.audio.forensics import ForensicsDecisionEngine
from app.core.resource_contract import ResourceUnavailableError
from app.media import preprocessor
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError


def fake_backend(monkeypatch: pytest.MonkeyPatch, calls: list):
    df = ModuleType("df")
    module = ModuleType("df.enhance")
    df.enhance = module  # type: ignore[attr-defined]

    def init():
        calls.append("load_model")
        return object(), SimpleNamespace(sr=lambda: 48000), None

    def load(_path, *, sr):
        calls.append(("decode", sr))
        return object(), sr

    def save(path, _audio, sr):
        calls.append(("save", sr))
        Path(path).write_bytes(b"raw-waveform")

    module.init_df = init  # type: ignore[attr-defined]
    module.load_audio = load  # type: ignore[attr-defined]
    module.enhance = lambda *_: object()  # type: ignore[attr-defined]
    module.save_audio = save  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "df", df)
    monkeypatch.setitem(sys.modules, "df.enhance", module)
    monkeypatch.setattr("app.audio.backends.deepfilter_backend._cleanup_accelerators", lambda: calls.append("cleanup"))

    class FakeFFmpeg:
        def enhance(self, request):
            calls.append(("ffmpeg", request.sample_rate))
            request.output_path.write_bytes(b"prepared")
            return EnhancementResult(
                True, "ffmpeg", request.output_path, 0, filters=request.filters,
            )

    monkeypatch.setattr("app.audio.backends.deepfilter_backend.FFmpegBackend", FakeFFmpeg)


def test_neural_rate_is_model_native_then_resampled_for_asr(monkeypatch, tmp_path):
    calls = []
    fake_backend(monkeypatch, calls)
    backend = DeepFilterBackend(allocation_check=lambda phase, rate: calls.append((phase, rate)))
    target = tmp_path / "prepared.wav"
    result = backend.enhance(EnhancementRequest(tmp_path / "input.wav", target, 16000))
    assert result.success
    assert calls == [
        ("import", 0), ("model", 0), "load_model", ("waveform", 48000),
        ("decode", 48000), ("save", 48000), ("ffmpeg", 16000), "cleanup",
    ]
    assert result.metadata["model_sample_rate"] == 48000
    assert not target.with_name("prepared.deepfilter_raw.wav").exists()


@pytest.mark.parametrize("phase", ["import", "model", "waveform"])
def test_resource_denial_never_decodes_or_falls_back(monkeypatch, tmp_path, phase):
    calls = []
    fake_backend(monkeypatch, calls)

    def deny(current, _rate):
        if current == phase:
            raise ResourceUnavailableError("denied")

    engine = ForensicsDecisionEngine(allocation_check=deny)
    monkeypatch.setattr(engine._ffmpeg, "enhance", lambda *_: pytest.fail("resource fallback"))
    with pytest.raises(ResourceUnavailableError, match="denied"):
        engine.run(
            input_path=tmp_path / "input.wav", output_path=tmp_path / "prepared.wav",
            sample_rate=16000, filters=[], source_quality=None,
            neural_audio_enhance=True, backend="deepfilter",
        )
    assert not any(isinstance(item, tuple) and item[0] == "decode" for item in calls)
    assert ("load_model" in calls) == (phase == "waveform")
    assert ("cleanup" in calls) == (phase != "import")


@pytest.mark.parametrize("error_type", [ResourceUnavailableError, PipelineCancelledError, PipelineOwnershipLostError])
def test_preprocessor_preserves_control_errors(monkeypatch, tmp_path, error_type):
    class Engine:
        def __init__(self, **_kwargs):
            pass

        def run(self, **_kwargs):
            raise error_type("stopped")

    monkeypatch.setattr(preprocessor, "ForensicsDecisionEngine", Engine)
    with pytest.raises(error_type, match="stopped"):
        preprocessor.prepare_audio_for_transcription(
            tmp_path / "input.wav", tmp_path / "media", sample_rate=16000,
        )


def test_temporary_raw_waveform_removed_on_post_filter_failure(monkeypatch, tmp_path):
    calls = []
    fake_backend(monkeypatch, calls)

    class FailedFFmpeg:
        def enhance(self, _request):
            raise RuntimeError("filter failed")

    monkeypatch.setattr("app.audio.backends.deepfilter_backend.FFmpegBackend", FailedFFmpeg)
    result = DeepFilterBackend().enhance(
        EnhancementRequest(tmp_path / "input.wav", tmp_path / "prepared.wav", 16000)
    )
    assert not result.success
    assert result.error == "filter failed"
    assert "cleanup" in calls
    assert not (tmp_path / "prepared.deepfilter_raw.wav").exists()


@pytest.mark.parametrize("error", [MemoryError("host exhausted"), RuntimeError("CUDA out of memory")])
@pytest.mark.parametrize("strict", [False, True])
def test_native_oom_is_not_optional_fallback_in_enforce(monkeypatch, tmp_path, error, strict):
    calls = []
    fake_backend(monkeypatch, calls)

    def exhaust(*_args):
        raise error

    monkeypatch.setattr(sys.modules["df.enhance"], "enhance", exhaust)
    backend = DeepFilterBackend(strict_resource_admission=strict)
    request = EnhancementRequest(tmp_path / "input.wav", tmp_path / "prepared.wav", 16000)
    if strict:
        with pytest.raises(ResourceUnavailableError):
            backend.enhance(request)
    else:
        assert not backend.enhance(request).success
    assert "cleanup" in calls
