from __future__ import annotations

import logging
from typing import Any

from app.core.config import AppConfig, get_profile_definition
from app.core.models import RuntimeSettings


class RuntimeResolutionError(RuntimeError):
    pass


def _detect_cuda() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _supported_compute_types(device: str) -> set[str]:
    try:
        import ctranslate2

        return set(ctranslate2.get_supported_compute_types(device))
    except Exception:
        return set()


def _pick_first_supported(candidates: tuple[str, ...], supported: set[str]) -> str:
    for candidate in candidates:
        if candidate == "auto" or not supported or candidate in supported:
            return candidate
    return "auto"


def resolve_runtime_settings(config: AppConfig, logger: logging.Logger | None = None) -> RuntimeSettings:
    profile = get_profile_definition(config.profile)
    cuda_available = _detect_cuda()
    requested_device = config.device or profile.default_device
    if requested_device == "auto":
        device = "cuda" if cuda_available else "cpu"
    elif requested_device == "cuda" and not cuda_available:
        raise RuntimeResolutionError("Запрошена CUDA, но CTranslate2 не видит GPU. Используйте --device cpu.")
    else:
        device = requested_device

    supported = _supported_compute_types(device)
    default_compute = _pick_first_supported(profile.compute_priority_for_device(device), supported)
    compute_type = config.compute_type or default_compute
    if supported and compute_type not in {"auto", "default"} and compute_type not in supported:
        if logger:
            logger.warning(
                "compute_type=%s не поддерживается на %s. Использую %s.",
                compute_type,
                device,
                default_compute,
            )
        compute_type = default_compute

    model_size = config.model_size or profile.model_for_device(device)
    engine = config.engine or profile.engine
    batch_size = config.batch_size if config.batch_size is not None else profile.batch_size

    runtime = RuntimeSettings(
        profile_name=profile.name,
        profile_description=profile.description,
        engine=engine,
        model_size=model_size,
        language=config.language,
        device=device,
        compute_type=compute_type,
        batch_size=batch_size,
        beam_size=config.beam_size if config.beam_size is not None else profile.beam_size,
        best_of=config.best_of if config.best_of is not None else profile.best_of,
        patience=config.patience if config.patience is not None else profile.patience,
        temperature=config.temperature if config.temperature is not None else profile.temperature,
        vad_filter=config.vad_filter if config.vad_filter is not None else profile.vad_filter,
        vad_min_silence_duration_ms=(
            config.vad_min_silence_duration_ms
            if config.vad_min_silence_duration_ms is not None
            else profile.vad_min_silence_duration_ms
        ),
        vad_threshold=config.vad_threshold if config.vad_threshold is not None else profile.vad_threshold,
        vad_min_speech_duration_ms=(
            config.vad_min_speech_duration_ms
            if config.vad_min_speech_duration_ms is not None
            else profile.vad_min_speech_duration_ms
        ),
        vad_max_speech_duration_s=(
            config.vad_max_speech_duration_s
            if config.vad_max_speech_duration_s is not None
            else profile.vad_max_speech_duration_s
        ),
        vad_speech_pad_ms=config.vad_speech_pad_ms if config.vad_speech_pad_ms is not None else profile.vad_speech_pad_ms,
        chunk_length_seconds=(
            config.chunk_length_seconds if config.chunk_length_seconds is not None else profile.chunk_length_seconds
        ),
        chunk_overlap_seconds=(
            config.chunk_overlap_seconds if config.chunk_overlap_seconds is not None else profile.chunk_overlap_seconds
        ),
        word_timestamps=config.word_timestamps if config.word_timestamps is not None else profile.word_timestamps,
        condition_on_previous_text=(
            config.condition_on_previous_text
            if config.condition_on_previous_text is not None
            else profile.condition_on_previous_text
        ),
        initial_prompt=config.initial_prompt,
    )
    if runtime.chunk_overlap_seconds >= runtime.chunk_length_seconds:
        raise RuntimeResolutionError("Эффективный overlap должен быть меньше chunk length.")
    if logger:
        logger.info(
            "Runtime: profile=%s engine=%s model=%s device=%s compute=%s batch=%s language=%s",
            runtime.profile_name,
            runtime.engine,
            runtime.model_size,
            runtime.device,
            runtime.compute_type,
            runtime.batch_size,
            runtime.language,
        )
        if supported:
            logger.info("Supported compute types for %s: %s", runtime.device, ", ".join(sorted(supported)))
    return runtime
