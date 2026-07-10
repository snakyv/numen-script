from __future__ import annotations

import logging
import os
import subprocess

from app.core.config import AppConfig, get_profile_definition
from app.core.models import HardwareResources, RuntimeSettings


class RuntimeResolutionError(RuntimeError):
    pass


def _detect_cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def _detect_cuda() -> bool:
    return _detect_cuda_device_count() > 0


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


def _cuda_memory_from_torch() -> tuple[str | None, int | None, int | None]:
    """Return CUDA name, total VRAM MB, and free VRAM MB when torch can report it."""

    try:
        import torch

        if not torch.cuda.is_available():
            return None, None, None

        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        total_mb = int(props.total_memory // (1024 * 1024))
        free_mb: int | None = None

        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info(index)
            free_mb = int(free_bytes // (1024 * 1024))
        except Exception:
            free_mb = None

        return str(props.name), total_mb, free_mb
    except Exception:
        return None, None, None


def _cuda_memory_from_nvidia_smi() -> tuple[str | None, int | None, int | None]:
    """Fallback VRAM probe via nvidia-smi."""

    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]

    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except Exception:
        return None, None, None

    first_line = (completed.stdout or "").splitlines()[0:1]
    if not first_line:
        return None, None, None

    parts = [part.strip() for part in first_line[0].split(",")]
    if len(parts) < 3:
        return None, None, None

    try:
        return parts[0], int(float(parts[1])), int(float(parts[2]))
    except ValueError:
        return parts[0], None, None


def _available_ram_bytes() -> int | None:
    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return int(status.ullAvailPhys)
        except Exception:
            return None
        return None

    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def detect_runtime_resources(logger: logging.Logger | None = None) -> HardwareResources:
    """Collect lightweight runtime resources for adaptive profile selection."""

    cuda_count = _detect_cuda_device_count()
    cuda_available = cuda_count > 0
    supported: dict[str, list[str]] = {
        "cpu": sorted(_supported_compute_types("cpu")),
    }

    cuda_name: str | None = None
    total_mb: int | None = None
    free_mb: int | None = None

    if cuda_available:
        supported["cuda"] = sorted(_supported_compute_types("cuda"))
        cuda_name, total_mb, free_mb = _cuda_memory_from_torch()
        if total_mb is None:
            cuda_name, total_mb, free_mb = _cuda_memory_from_nvidia_smi()

    resources = HardwareResources(
        cuda_available=cuda_available,
        cuda_device_count=cuda_count,
        cpu_count=os.cpu_count() or 1,
        available_ram_bytes=_available_ram_bytes(),
        supported_compute_types=supported,
        cuda_name=cuda_name,
        cuda_vram_total_mb=total_mb,
        cuda_vram_free_mb=free_mb,
    )

    if logger:
        if resources.cuda_available:
            logger.info(
                "Hardware: cuda devices=%d name=%s vram_total=%sMB vram_free=%sMB cpu_cores=%d",
                resources.cuda_device_count,
                resources.cuda_name or "unknown",
                resources.cuda_vram_total_mb if resources.cuda_vram_total_mb is not None else "unknown",
                resources.cuda_vram_free_mb if resources.cuda_vram_free_mb is not None else "unknown",
                resources.cpu_count,
            )
        else:
            logger.info("Hardware: CPU only, cpu_cores=%d", resources.cpu_count)

    return resources


def resolve_runtime_settings(
    config: AppConfig,
    logger: logging.Logger | None = None,
    *,
    resources: HardwareResources | None = None,
) -> RuntimeSettings:
    profile = get_profile_definition(config.profile)
    cuda_available = resources.cuda_available if resources is not None else _detect_cuda()
    requested_device = config.device or profile.default_device
    if requested_device == "auto":
        device = "cuda" if cuda_available else "cpu"
    elif requested_device == "cuda" and not cuda_available:
        raise RuntimeResolutionError("Запрошена CUDA, но CTranslate2 не видит GPU. Используйте --device cpu.")
    else:
        device = requested_device

    supported = (
        set(resources.supported_compute_types.get(device, ()))
        if resources is not None
        else _supported_compute_types(device)
    )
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
