from __future__ import annotations

import logging
import shutil
import subprocess
import wave
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.core.config import AppConfig
from app.core.exceptions import MediaError
from app.core.models import AudioPreparationReport, AudioQualityReport, HardwareResources
from app.core.pipeline import LocalTranscriber
from app.media import preprocessor
from app.planning import ExecutionPlanner


def _wav(path, *, rate=16000, channels=1, width=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)
        audio.writeframes(b"\0" * rate * channels * width)


def _configured(tmp_path, *, mode="enforce", smart=True, normalize=False, noise=False):
    source = tmp_path / "source.wav"
    _wav(source)
    config = replace(
        AppConfig.from_env(), profile="balanced", model_size="tiny", device="cpu", compute_type="int8",
        execution_resource_mode=mode, smart_audio_prep=smart, normalize_audio=normalize,
        audio_enhance=noise, neural_audio_enhance=False, output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs", temp_dir=tmp_path / "temp", explicit_overrides=(),
    )
    planning = ExecutionPlanner().resolve(
        input_path=source, config=config, audio_quality=AudioQualityReport(duration_seconds=1),
        hardware_resources=HardwareResources(cpu_count=4, cuda_available=False, cuda_device_count=0,
            available_ram_bytes=8 * 1024**3, supported_compute_types={"cpu": ["int8"]}), initial_prompt=None,
    )
    transcriber = LocalTranscriber(planning.effective_config, logging.getLogger("test.preparation-plan"))
    transcriber.execution_plan = planning.plan
    transcriber.runtime = planning.runtime
    return source, transcriber, SimpleNamespace(base_dir=tmp_path / "output" / "case")


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("noise", [False, True])
def test_preparation_filters_match_immutable_plan(tmp_path, monkeypatch, mode, normalize, noise):
    source, transcriber, paths = _configured(tmp_path, mode=mode, normalize=normalize, noise=noise)
    calls = []
    def prepare(input_path, media_dir, **kwargs):
        calls.append(kwargs)
        target = media_dir / "prepared.wav"
        _wav(target)
        return AudioPreparationReport(enabled=True, source_path=str(input_path), prepared_audio_path=str(target), used_for_transcription=True)
    monkeypatch.setattr("app.core.pipeline.prepare_audio_for_transcription", prepare)
    transcriber._prepare_audio(source, paths)
    plan = transcriber.execution_plan.preparation
    assert calls[0]["normalize_audio"] == plan.normalize_audio == normalize
    assert calls[0]["audio_enhance"] == plan.noise_reduction == noise
    filters = preprocessor._filter_chain(audio_enhance=noise, normalize_audio=normalize, remove_silence=False)
    assert any(f.startswith("loudnorm=") for f in filters) == normalize


@pytest.mark.parametrize("suffix", [".MOV", ".flac"])
def test_smart_off_enforce_still_performs_technical_pcm_conversion(tmp_path, monkeypatch, suffix):
    _, transcriber, paths = _configured(tmp_path, smart=False)
    source = tmp_path / ("compressed" + suffix)
    source.write_bytes(b"compressed-media")
    calls = []
    def prepare(input_path, media_dir, **kwargs):
        calls.append(kwargs)
        target = media_dir / "prepared.wav"
        _wav(target)
        return AudioPreparationReport(enabled=True, source_path=str(input_path), prepared_audio_path=str(target), used_for_transcription=True)
    monkeypatch.setattr("app.core.pipeline.prepare_audio_for_transcription", prepare)
    prepared, _ = transcriber._prepare_audio(source, paths)
    assert prepared != source
    assert preprocessor.is_canonical_pcm16_wav(prepared, sample_rate=16000)
    assert calls[0]["enabled"] is True
    assert calls[0]["normalize_audio"] is False
    assert calls[0]["create_browser_preview"] is False
    assert not calls[0].get("neural_audio_enhance", False)


@pytest.mark.parametrize("mode", ["off", "shadow", "enforce"])
def test_smart_off_canonical_input_stays_zero_copy(tmp_path, mode):
    source, transcriber, paths = _configured(tmp_path, smart=False, mode=mode)
    prepared, report = transcriber._prepare_audio(source, paths)
    assert prepared == source
    assert not report.used_for_transcription
    assert not (paths.base_dir / "media" / "prepared_audio.wav").exists()


@pytest.mark.parametrize("smart", [False, True])
def test_enforce_preparation_failure_never_uses_original_media(tmp_path, monkeypatch, smart):
    _, transcriber, paths = _configured(tmp_path, smart=smart)
    source = tmp_path / "bad.MOV"
    source.write_bytes(b"media")
    monkeypatch.setattr("app.core.pipeline.prepare_audio_for_transcription", lambda *_a, **_k: AudioPreparationReport(enabled=True, source_path=str(source), error="decoder failed"))
    with pytest.raises(MediaError, match="original.*will not be used"):
        transcriber._prepare_audio(source, paths)


@pytest.mark.parametrize("smart", [False, True])
def test_enforce_rejects_wrong_rate_even_when_backend_reports_success(tmp_path, monkeypatch, smart):
    _, transcriber, paths = _configured(tmp_path, smart=smart)
    source = tmp_path / "input.flac"
    source.write_bytes(b"compressed")
    wrong = tmp_path / "wrong.wav"
    _wav(wrong, rate=48000)
    monkeypatch.setattr("app.core.pipeline.prepare_audio_for_transcription", lambda *_a, **_k: AudioPreparationReport(enabled=True, source_path=str(source), prepared_audio_path=str(wrong), used_for_transcription=True))
    with pytest.raises(MediaError, match="sample rate"):
        transcriber._prepare_audio(source, paths)


def test_shadow_keeps_ordinary_optional_preparation_fallback(tmp_path, monkeypatch):
    source, transcriber, paths = _configured(tmp_path, mode="shadow")
    monkeypatch.setattr("app.core.pipeline.prepare_audio_for_transcription", lambda *_a, **_k: AudioPreparationReport(enabled=True, source_path=str(source), error="optional filter failed"))
    prepared, report = transcriber._prepare_audio(source, paths)
    assert prepared == source
    assert report.error == "optional filter failed"


@pytest.mark.parametrize("parameters", [{"rate": 48000}, {"channels": 2}, {"width": 3}])
def test_canonical_format_probe_rejects_noncanonical_wav(tmp_path, parameters):
    path = tmp_path / "source.wav"
    _wav(path, **parameters)
    assert not preprocessor.is_canonical_pcm16_wav(path, sample_rate=16000)


def test_canonical_format_probe_rejects_truncated_pcm_without_fallback(tmp_path):
    source = tmp_path / "truncated.wav"
    _wav(source)
    source.write_bytes(source.read_bytes()[:44])
    with pytest.raises(MediaError, match="declares more samples"):
        preprocessor.is_canonical_pcm16_wav(source, sample_rate=16000)


@pytest.mark.parametrize("suffix,codec", [(".MOV", "aac"), (".flac", "flac")])
def test_real_ffmpeg_conversion_with_smart_off_enforce(tmp_path, suffix, codec):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Real media conversion requires FFmpeg and FFprobe")
    pcm, transcriber, paths = _configured(tmp_path, smart=False)
    source = tmp_path / ("compressed" + suffix)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(pcm), "-c:a", codec, "-y", str(source)], check=True, timeout=30)
    prepared, report = transcriber._prepare_audio(source, paths)
    assert report.used_for_transcription
    assert report.filters == []
    assert preprocessor.is_canonical_pcm16_wav(prepared, sample_rate=16000)
