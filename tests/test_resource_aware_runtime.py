from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.asr.failures import (
    CudaOutOfMemoryError,
    HostMemoryExhaustedError,
    InferenceResourceExhaustedError,
    ModelLoadError,
    ResourceConfigurationError,
    classify_asr_failure,
)
from app.asr.faster_whisper_engine import FasterWhisperEngine
from app.asr.model_manager import FasterWhisperModelKey, FasterWhisperModelManager
from app.asr.resource_policy import ResourceAdmissionPolicy
from app.core.config import AppConfig
from app.core.models import AudioQualityReport, HardwareResources, RuntimeSettings
from app.ml.residency import GpuSlotUnavailableError, ModelAdmissionError
from app.planning import ExecutionPlanner, execution_plan_from_dict, execution_plan_to_dict


def _config(**updates: object) -> AppConfig:
    values = {"profile": "auto", "explicit_overrides": ()} | updates
    return replace(AppConfig.from_env(), **values)


def _runtime(
    *,
    model: str = "large-v3",
    device: str = "cuda",
    compute: str = "float16",
    engine: str = "batched",
    batch: int = 8,
) -> RuntimeSettings:
    return RuntimeSettings(
        profile_name="balanced_batch",
        profile_description="test",
        engine=engine,
        model_size=model,
        language="auto",
        device=device,
        compute_type=compute,
        batch_size=batch,
        beam_size=5,
        best_of=5,
        patience=1.0,
        temperature=0.0,
        vad_filter=True,
        vad_min_silence_duration_ms=500,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=250,
        vad_max_speech_duration_s=45.0,
        vad_speech_pad_ms=400,
        chunk_length_seconds=900,
        chunk_overlap_seconds=2,
        word_timestamps=False,
        condition_on_previous_text=False,
        initial_prompt=None,
    )


def _hardware(*, total: int | None, free: int | None) -> HardwareResources:
    return HardwareResources(
        cuda_available=True,
        cuda_device_count=1,
        cpu_count=8,
        available_ram_bytes=16 * 1024**3,
        supported_compute_types={
            "cuda": ["float16", "int8_float16", "int8"],
            "cpu": ["int8", "float32"],
        },
        cuda_name="Test GPU",
        cuda_vram_total_mb=total,
        cuda_vram_free_mb=free,
    )


def test_four_gb_gpu_does_not_admit_unsafe_large_float16() -> None:
    requested = _runtime(engine="standard", batch=1)
    decision = ResourceAdmissionPolicy().admit(
        requested,
        hardware=_hardware(total=4096, free=3500),
        config=_config(),
    )

    assert decision.adapted is True
    assert not (
        decision.effective_runtime.model_size == "large-v3"
        and decision.effective_runtime.compute_type == "float16"
    )
    assert decision.estimate.required_vram_mb is not None
    assert decision.estimate.required_vram_mb <= 3500


def test_low_free_vram_changes_batched_runtime_decision() -> None:
    requested = _runtime()
    constrained = ResourceAdmissionPolicy().admit(
        requested,
        hardware=_hardware(total=8192, free=1536),
        config=_config(),
    )
    available = ResourceAdmissionPolicy().admit(
        requested,
        hardware=_hardware(total=8192, free=7168),
        config=_config(),
    )

    assert constrained.effective_runtime.device == "cpu"
    assert constrained.effective_runtime.batch_size == 1
    assert available.effective_runtime.device == "cuda"
    assert available.effective_runtime.batch_size == 8


def test_admission_accounts_for_enabled_enrichment_peak() -> None:
    runtime = _runtime(model="small", engine="standard", batch=1)
    hardware = _hardware(total=8192, free=7168)
    policy = ResourceAdmissionPolicy()

    asr_only = policy.estimate(runtime, hardware=hardware, config=_config())
    enriched = policy.estimate(
        runtime,
        hardware=hardware,
        config=_config(diarize=True, align_words=True),
    )

    assert asr_only.asr_peak_mb == enriched.asr_peak_mb
    assert enriched.enrichment_peak_mb is not None
    assert enriched.enrichment_peak_mb > enriched.asr_peak_mb
    assert enriched.pipeline_peak_mb == enriched.enrichment_peak_mb
    assert enriched.required_vram_mb > asr_only.required_vram_mb


def test_unknown_vram_uses_conservative_cuda_runtime() -> None:
    decision = ResourceAdmissionPolicy().admit(
        _runtime(),
        hardware=_hardware(total=None, free=None),
        config=_config(),
    )

    assert decision.effective_runtime.device == "cuda"
    assert decision.effective_runtime.engine == "standard"
    assert decision.effective_runtime.batch_size == 1
    assert decision.effective_runtime.compute_type in {"int8_float16", "int8"}


def test_explicit_runtime_is_not_silently_downgraded() -> None:
    config = _config(
        profile="max_quality",
        model_size="large-v3",
        device="cuda",
        compute_type="float16",
        engine="standard",
        batch_size=1,
        explicit_overrides=("batch_size", "compute_type", "device", "engine", "model_size"),
    )

    with pytest.raises(ResourceConfigurationError, match="cannot be admitted safely"):
        ResourceAdmissionPolicy().admit(
            _runtime(engine="standard", batch=1),
            hardware=_hardware(total=4096, free=2500),
            config=config,
        )
    assert (
        ResourceAdmissionPolicy().next_fallback(
            _runtime(engine="standard", batch=1),
            hardware=_hardware(total=4096, free=2500),
            config=config,
        )
        is None
    )


def test_resource_configuration_rejects_unbounded_fallback_policy() -> None:
    _config(resource_fallback_max_attempts=0).validate()
    _config(resource_fallback_max_attempts=5).validate()
    with pytest.raises(ValueError, match="RESOURCE_FALLBACK_MAX_ATTEMPTS"):
        _config(resource_fallback_max_attempts=6).validate()
    with pytest.raises(ValueError, match="RESOURCE_VRAM_HEADROOM_RATIO"):
        _config(resource_vram_headroom_ratio=0.75).validate()
    with pytest.raises(ValueError, match="GPU_SLOT_LOCK_TIMEOUT_SECONDS"):
        _config(gpu_slot_lock_timeout_seconds=0.0).validate()


def test_confirmed_oom_chooses_strictly_lower_memory_candidate() -> None:
    policy = ResourceAdmissionPolicy()
    requested = _runtime()
    decision = policy.next_fallback(
        requested,
        hardware=_hardware(total=8192, free=5000),
        config=_config(),
    )

    assert decision is not None
    current = policy.estimate(requested, hardware=_hardware(total=8192, free=5000))
    assert decision.estimate.required_vram_mb is not None
    assert current.required_vram_mb is not None
    assert decision.estimate.required_vram_mb < current.required_vram_mb


def test_execution_plan_persists_resource_admission_evidence(tmp_path: Path) -> None:
    media = tmp_path / "sample.wav"
    media.write_bytes(b"audio")
    audio = AudioQualityReport(
        duration_seconds=1200,
        risk_level="low",
        speech_ratio=0.7,
        silence_ratio=0.2,
    )
    planning = ExecutionPlanner().resolve(
        input_path=media,
        config=_config(),
        audio_quality=audio,
        hardware_resources=_hardware(total=8192, free=1536),
        initial_prompt=None,
    )

    evidence = planning.plan.resource_admission
    assert evidence is not None
    assert evidence.free_vram_mb == 1536
    assert evidence.effective_device == planning.plan.model.device == "cpu"
    assert execution_plan_from_dict(execution_plan_to_dict(planning.plan)) == planning.plan


def test_failure_classifier_walks_nested_cuda_cause() -> None:
    try:
        try:
            raise RuntimeError("CUDA error: out of memory")
        except RuntimeError as native:
            raise ModelLoadError("model load failed") from native
    except ModelLoadError as wrapped:
        classified = classify_asr_failure(wrapped)

    assert isinstance(classified, CudaOutOfMemoryError)
    assert classified.resource_fallback_eligible is True


def test_ctranslate_cuda_oom_wording_is_resource_retryable() -> None:
    classified = classify_asr_failure(
        RuntimeError("CUDA failed with error out of memory")
    )

    assert isinstance(classified, CudaOutOfMemoryError)


def test_residency_failures_have_stable_non_retryable_classification() -> None:
    busy = classify_asr_failure(GpuSlotUnavailableError("GPU is owned"))
    budget = classify_asr_failure(ModelAdmissionError("lease is active"))

    assert busy is not None
    assert busy.error_code == "cuda_runtime_unavailable"
    assert busy.resource_fallback_eligible is False
    assert isinstance(budget, ResourceConfigurationError)


def test_host_memory_failure_is_typed_but_not_gpu_retryable() -> None:
    classified = classify_asr_failure(MemoryError("allocation failed"))

    assert isinstance(classified, HostMemoryExhaustedError)
    assert classified.resource_fallback_eligible is False


def test_unknown_asr_error_is_not_resource_retryable() -> None:
    assert classify_asr_failure(RuntimeError("decoder returned invalid timestamps")) is None


def test_inference_materialization_preserves_resource_classification() -> None:
    class FailingModel:
        def transcribe(self, _audio: object, **_kwargs: object):
            def segments():
                raise RuntimeError("CUDA out of memory")
                yield None

            return segments(), SimpleNamespace(language="en", language_probability=0.9)

    engine = FasterWhisperEngine(
        _runtime(engine="standard", batch=1),
        model=FailingModel(),
    )
    with pytest.raises(InferenceResourceExhaustedError) as captured:
        engine.transcribe_chunk(
            Path("sample.wav"),
            chunk_start_seconds=0.0,
            drop_overlap_before=0.0,
        )
    assert captured.value.resource_code == "cuda_out_of_memory"


@pytest.mark.parametrize("sample_rate", [8000, 16000, 22050, 44100, 48000])
def test_array_audio_preserves_duration_for_transcription_and_language_probe(sample_rate: int) -> None:
    if sample_rate != 16000:
        pytest.importorskip("av")
    received: list[np.ndarray] = []

    def transcribe(audio: np.ndarray, **_kwargs: object):
        received.append(audio)
        return iter(()), SimpleNamespace(language="en", language_probability=0.9)

    engine = FasterWhisperEngine(
        _runtime(device="cpu", engine="standard", batch=1),
        audio_sample_rate=sample_rate,
        model=SimpleNamespace(transcribe=transcribe),
    )
    one_second = np.zeros(sample_rate, dtype=np.float32)
    engine.transcribe_chunk(one_second, chunk_start_seconds=0.0, drop_overlap_before=0.0)
    engine.detect_language(one_second)

    assert [audio.shape for audio in received] == [(16000,), (16000,)]
    assert all(audio.dtype == np.float32 for audio in received)
    if sample_rate == 16000:
        assert all(audio is one_second for audio in received)


def _key(model: str, *, device: str = "cuda") -> FasterWhisperModelKey:
    return FasterWhisperModelKey(
        model_size=model,
        model_source=model,
        model_revision="a" * 40,
        device=device,
        compute_type="float16" if device == "cuda" else "int8",
        cpu_threads=0,
        num_workers=1,
    )


def _settings_for(key: FasterWhisperModelKey) -> RuntimeSettings:
    return replace(
        _runtime(model=key.model_size, device=key.device),
        compute_type=key.compute_type,
    )


def test_gpu_model_is_evicted_before_different_gpu_model_load(monkeypatch) -> None:
    manager = FasterWhisperModelManager(max_items=2)
    observed_cache_sizes: list[int] = []

    def fake_source(model: str):
        return SimpleNamespace(identifier=model, loader_revision="a" * 40)

    def fake_load(_key: FasterWhisperModelKey, _logger: logging.Logger):
        observed_cache_sizes.append(len(manager.cache_keys()))
        return object()

    monkeypatch.setattr("app.asr.model_manager.resolve_faster_whisper_model_source", fake_source)
    monkeypatch.setattr(manager, "_load_model", fake_load)
    logger = logging.getLogger("resource-cache-test")

    first = _key("medium")
    second = _key("large-v3")
    manager.get_model(settings=_settings_for(first), cpu_threads=0, num_workers=1, logger=logger)
    manager.get_model(settings=_settings_for(second), cpu_threads=0, num_workers=1, logger=logger)

    assert observed_cache_sizes == [0, 0]
    assert manager.cache_keys() == (second,)


def test_model_cache_deduplicates_hits_and_failed_load_does_not_poison(monkeypatch) -> None:
    manager = FasterWhisperModelManager(max_items=1)
    loads = 0

    def fake_source(model: str):
        return SimpleNamespace(identifier=model, loader_revision="a" * 40)

    def fake_load(_key: FasterWhisperModelKey, _logger: logging.Logger):
        nonlocal loads
        loads += 1
        if loads == 1:
            raise CudaOutOfMemoryError("CUDA ran out of memory")
        return object()

    monkeypatch.setattr("app.asr.model_manager.resolve_faster_whisper_model_source", fake_source)
    monkeypatch.setattr(manager, "_load_model", fake_load)
    settings = _settings_for(_key("medium"))
    logger = logging.getLogger("resource-cache-failure-test")

    with pytest.raises(CudaOutOfMemoryError):
        manager.get_model(settings=settings, cpu_threads=0, num_workers=1, logger=logger)
    assert manager.cache_keys() == ()

    loaded = manager.get_model(settings=settings, cpu_threads=0, num_workers=1, logger=logger)
    assert manager.get_model(
        settings=settings,
        cpu_threads=0,
        num_workers=1,
        logger=logger,
    ) is loaded
    assert loads == 2
