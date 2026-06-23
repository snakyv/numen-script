from __future__ import annotations

from dataclasses import replace

from app.core.config import AppConfig
from app.core.models import AudioQualityReport, HardwareResources
from app.core.profile_selector import AdaptiveProfileSelector


def _base_config() -> AppConfig:
    return replace(AppConfig.from_env(), profile="auto", explicit_overrides=())


def test_adaptive_selector_uses_long_cpu_for_long_cpu_jobs() -> None:
    config = _base_config()
    audio = AudioQualityReport(duration_seconds=7200, risk_level="low", speech_ratio=0.8, silence_ratio=0.2)
    hardware = HardwareResources(cuda_available=False, cuda_device_count=0, cpu_count=8)

    strategy = AdaptiveProfileSelector().select(config=config, audio_quality=audio, hardware=hardware)

    assert strategy.selected_profile == "long_cpu"
    assert strategy.effective_updates()["chunk_length_seconds"] == 1200


def test_adaptive_selector_enables_safeguards_for_noisy_audio() -> None:
    config = _base_config()
    audio = AudioQualityReport(duration_seconds=240, risk_level="high", speech_ratio=0.25, silence_ratio=0.75)
    hardware = HardwareResources(cuda_available=False, cuda_device_count=0, cpu_count=8)

    strategy = AdaptiveProfileSelector().select(config=config, audio_quality=audio, hardware=hardware)
    updates = strategy.effective_updates()

    assert strategy.selected_profile == "max_quality"
    assert updates["smart_audio_prep"] is True
    assert updates["confidence_retry"] is True
    assert updates["vad_threshold"] == 0.55


def test_adaptive_selector_respects_explicit_overrides() -> None:
    config = replace(_base_config(), explicit_overrides=("confidence_retry", "vad_threshold"))
    audio = AudioQualityReport(duration_seconds=240, risk_level="high", speech_ratio=0.25, silence_ratio=0.75)
    hardware = HardwareResources(cuda_available=False, cuda_device_count=0, cpu_count=8)

    strategy = AdaptiveProfileSelector().select(config=config, audio_quality=audio, hardware=hardware)
    updates = strategy.effective_updates()

    assert "confidence_retry" not in updates
    assert "vad_threshold" not in updates
