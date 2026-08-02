from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from app.asr.failures import (
    ModelLoadError,
    ModelSourceUnavailableError,
    classify_asr_failure,
)
from app.asr.faster_whisper_engine import FasterWhisperEngine
from app.asr.model_source import (
    public_model_identifier,
    public_model_revision,
    resolve_faster_whisper_model_source,
)
from app.core.config import AppConfig
from app.core.exceptions import ASRError
from app.core.models import RuntimeSettings
from app.core.resource_manager import heavy_allocation_guard, release_torch_memory


@dataclass(frozen=True, slots=True)
class FasterWhisperModelKey:
    model_size: str
    model_source: str
    model_revision: str | None
    device: str
    compute_type: str
    cpu_threads: int
    num_workers: int

    def public_identity(self) -> dict[str, str | int | bool | None]:
        """Return an operational identity without exposing ``model_source``."""

        return {
            "model": public_model_identifier(self.model_size),
            "revision": public_model_revision(self.model_revision),
            "revision_configured": self.model_revision is not None,
            "device": self.device,
            "compute_type": self.compute_type,
            "cpu_threads": self.cpu_threads,
            "num_workers": self.num_workers,
        }


class ModelManagerState(StrEnum):
    EMPTY = "empty"
    LOADING = "loading"
    READY = "ready"
    DEGRADED = "degraded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ModelManagerSnapshot:
    state: ModelManagerState
    active_model: dict[str, str | int | bool | None] | None
    cached_models: tuple[dict[str, str | int | bool | None], ...]
    cache_hits: int
    cache_misses: int
    successful_loads: int
    failed_loads: int
    last_source_resolution_seconds: float | None
    last_load_seconds: float | None
    last_ready_at: str | None
    last_error_code: str | None
    last_error_message: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "active_model": None if self.active_model is None else dict(self.active_model),
            "cached_models": [dict(item) for item in self.cached_models],
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "successful_loads": self.successful_loads,
            "failed_loads": self.failed_loads,
            "last_source_resolution_seconds": self.last_source_resolution_seconds,
            "last_load_seconds": self.last_load_seconds,
            "last_ready_at": self.last_ready_at,
            "last_error_code": self.last_error_code,
            "last_error_message": self.last_error_message,
        }


class FasterWhisperModelManager:
    """Process-local LRU cache for heavy Faster-Whisper model objects.

    The worker creates a new LocalTranscriber for each job, but the underlying
    WhisperModel is immutable for a fixed model/device/compute configuration and
    can safely be reused. Decode-time options such as language, beam_size and VAD
    remain on the lightweight FasterWhisperEngine wrapper, so sharing the model
    does not leak per-job decoding policy across tasks.
    """

    def __init__(self, *, max_items: int = 2) -> None:
        self.max_items = max(1, int(max_items))
        self._lock = threading.RLock()
        self._cache: OrderedDict[FasterWhisperModelKey, Any] = OrderedDict()
        # Readiness probes must never wait behind a multi-minute model download.
        # Operational state therefore uses a lock independent from the cache.
        self._status_lock = threading.Lock()
        self._state = ModelManagerState.EMPTY
        self._active_model: dict[str, str | int | bool | None] | None = None
        self._cached_models: tuple[dict[str, str | int | bool | None], ...] = ()
        self._cache_hits = 0
        self._cache_misses = 0
        self._successful_loads = 0
        self._failed_loads = 0
        self._last_source_resolution_seconds: float | None = None
        self._last_load_seconds: float | None = None
        self._last_ready_at: str | None = None
        self._last_error_code: str | None = None
        self._last_error_message: str | None = None

    def get_model(
        self,
        *,
        settings: RuntimeSettings,
        cpu_threads: int,
        num_workers: int,
        logger: logging.Logger,
    ) -> Any:
        source_started = time.perf_counter()
        try:
            source = resolve_faster_whisper_model_source(settings.model_size)
        except (OSError, ValueError) as exc:
            raise ModelSourceUnavailableError(
                "The configured Faster-Whisper model source is unavailable."
            ) from exc
        source_resolution_seconds = time.perf_counter() - source_started
        key = FasterWhisperModelKey(
            model_size=settings.model_size,
            model_source=source.identifier,
            model_revision=source.loader_revision,
            device=settings.device,
            compute_type=settings.compute_type,
            cpu_threads=max(0, int(cpu_threads)),
            num_workers=max(0, int(num_workers)),
        )

        # Serialize cache misses and native model construction. The current
        # local worker is single-job, but this prevents duplicate heavyweight
        # loads if API/CLI callers use the manager concurrently in the future.
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._record_cache_hit(
                    key,
                    source_resolution_seconds=source_resolution_seconds,
                )
                logger.info(
                    "Reusing cached Faster-Whisper model: model=%s device=%s compute=%s",
                    key.model_size,
                    key.device,
                    key.compute_type,
                )
                return cached

            # GPU allocators cannot honor an LRU limit if eviction happens only
            # after the new allocation. Keep at most one distinct CUDA model
            # resident and make room before construction, including max_items=1.
            if key.device == "cuda":
                self._evict_keys_locked(
                    [cached_key for cached_key in self._cache if cached_key.device == "cuda"],
                    logger,
                    reason="cuda_model_switch",
                )
            while len(self._cache) >= self.max_items:
                self._evict_oldest_locked(logger, reason="model_cache_capacity")

            self._record_loading(
                key,
                source_resolution_seconds=source_resolution_seconds,
            )
            started = time.perf_counter()
            try:
                model = self._load_model(key, logger)
            except Exception as exc:
                self._record_load_failure(
                    key,
                    exc,
                    elapsed_seconds=time.perf_counter() - started,
                )
                raise
            self._cache[key] = model
            self._cache.move_to_end(key)
            self._record_load_success(
                key,
                elapsed_seconds=time.perf_counter() - started,
            )
            return model

    def configure(self, *, max_items: int, logger: logging.Logger | None = None) -> None:
        """Apply a new capacity immediately instead of waiting for another miss."""

        with self._lock:
            self.max_items = max(1, int(max_items))
            while len(self._cache) > self.max_items:
                self._evict_oldest_locked(logger, reason="model_cache_reconfigured")
            self._record_cache_inventory()

    def clear(self, logger: logging.Logger | None = None) -> None:
        with self._lock:
            self._cache.clear()
            self._record_cleared()
        release_torch_memory(logger, reason="faster_whisper_cache_clear")

    def cache_keys(self) -> tuple[FasterWhisperModelKey, ...]:
        with self._lock:
            return tuple(self._cache)

    def snapshot(self) -> ModelManagerSnapshot:
        """Return a non-blocking, filesystem-safe model lifecycle snapshot."""

        with self._status_lock:
            return ModelManagerSnapshot(
                state=self._state,
                active_model=(
                    None if self._active_model is None else dict(self._active_model)
                ),
                cached_models=tuple(dict(item) for item in self._cached_models),
                cache_hits=self._cache_hits,
                cache_misses=self._cache_misses,
                successful_loads=self._successful_loads,
                failed_loads=self._failed_loads,
                last_source_resolution_seconds=self._last_source_resolution_seconds,
                last_load_seconds=self._last_load_seconds,
                last_ready_at=self._last_ready_at,
                last_error_code=self._last_error_code,
                last_error_message=self._last_error_message,
            )

    def _public_cache_identities(
        self,
    ) -> tuple[dict[str, str | int | bool | None], ...]:
        return tuple(key.public_identity() for key in self._cache)

    def _record_cache_hit(
        self,
        key: FasterWhisperModelKey,
        *,
        source_resolution_seconds: float,
    ) -> None:
        with self._status_lock:
            self._state = ModelManagerState.READY
            self._active_model = key.public_identity()
            self._cached_models = self._public_cache_identities()
            self._cache_hits += 1
            self._last_source_resolution_seconds = round(
                max(0.0, source_resolution_seconds),
                6,
            )
            self._last_error_code = None
            self._last_error_message = None

    def _record_loading(
        self,
        key: FasterWhisperModelKey,
        *,
        source_resolution_seconds: float,
    ) -> None:
        with self._status_lock:
            self._state = ModelManagerState.LOADING
            self._active_model = key.public_identity()
            self._cached_models = self._public_cache_identities()
            self._cache_misses += 1
            self._last_source_resolution_seconds = round(
                max(0.0, source_resolution_seconds),
                6,
            )
            self._last_error_code = None
            self._last_error_message = None

    def _record_load_success(
        self,
        key: FasterWhisperModelKey,
        *,
        elapsed_seconds: float,
    ) -> None:
        with self._status_lock:
            self._state = ModelManagerState.READY
            self._active_model = key.public_identity()
            self._cached_models = self._public_cache_identities()
            self._successful_loads += 1
            self._last_load_seconds = round(max(0.0, elapsed_seconds), 6)
            self._last_ready_at = datetime.now(UTC).isoformat()
            self._last_error_code = None
            self._last_error_message = None

    def _record_load_failure(
        self,
        key: FasterWhisperModelKey,
        exc: BaseException,
        *,
        elapsed_seconds: float,
    ) -> None:
        error_code, error_message = _public_model_error(exc)
        with self._status_lock:
            self._cached_models = self._public_cache_identities()
            self._state = (
                ModelManagerState.DEGRADED
                if self._cached_models
                else ModelManagerState.FAILED
            )
            self._active_model = key.public_identity()
            self._failed_loads += 1
            self._last_load_seconds = round(max(0.0, elapsed_seconds), 6)
            self._last_error_code = error_code
            self._last_error_message = error_message

    def _record_cleared(self) -> None:
        with self._status_lock:
            self._state = ModelManagerState.EMPTY
            self._active_model = None
            self._cached_models = ()
            self._last_error_code = None
            self._last_error_message = None

    def _record_cache_inventory(self) -> None:
        with self._status_lock:
            self._cached_models = self._public_cache_identities()
            if not self._cached_models:
                self._state = ModelManagerState.EMPTY
                self._active_model = None

    def _evict_keys_locked(
        self,
        keys: list[FasterWhisperModelKey],
        logger: logging.Logger | None,
        *,
        reason: str,
    ) -> None:
        for key in keys:
            model = self._cache.pop(key, None)
            if model is None:
                continue
            if logger is not None:
                logger.info(
                    "Evicting cached Faster-Whisper model before allocation: "
                    "model=%s device=%s compute=%s reason=%s",
                    key.model_size,
                    key.device,
                    key.compute_type,
                    reason,
                )
            del model
        if keys:
            release_torch_memory(logger, reason=f"faster_whisper_{reason}")

    def _evict_oldest_locked(
        self,
        logger: logging.Logger | None,
        *,
        reason: str,
    ) -> None:
        if not self._cache:
            return
        key = next(iter(self._cache))
        self._evict_keys_locked([key], logger, reason=reason)

    @staticmethod
    def _load_model(key: FasterWhisperModelKey, logger: logging.Logger) -> Any:
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise ASRError("Не установлен faster-whisper. Выполните: pip install -r requirements.txt") from exc

        kwargs: dict[str, Any] = {}
        if key.cpu_threads > 0:
            kwargs["cpu_threads"] = key.cpu_threads
        if key.num_workers > 0:
            kwargs["num_workers"] = key.num_workers

        try:
            if key.model_revision is not None:
                kwargs["revision"] = key.model_revision
            logger.info(
                "Загрузка модели %s (revision=%s)...",
                key.model_source,
                key.model_revision or "local/default",
            )
            with heavy_allocation_guard(logger, reason="load faster-whisper model"):
                model = WhisperModel(
                    key.model_source,
                    device=key.device,
                    compute_type=key.compute_type,
                    **kwargs,
                )
            logger.info("Модель загружена.")
            return model
        except Exception as exc:
            classified = classify_asr_failure(exc)
            if classified is not None:
                raise classified from exc
            raise ModelLoadError(
                "Не удалось загрузить faster-whisper модель. Проверьте интернет при первом запуске, "
                "CUDA/cuDNN для GPU или используйте --device cpu."
            ) from exc


_GLOBAL_MANAGER = FasterWhisperModelManager()


def _public_model_error(exc: BaseException) -> tuple[str, str]:
    classified = classify_asr_failure(exc)
    if classified is not None:
        return classified.error_code, str(classified)
    if isinstance(exc, ASRError):
        return "asr_dependency_unavailable", (
            "The Faster-Whisper runtime is unavailable. Install the production dependencies."
        )
    return "model_load_failed", "The configured ASR model could not be loaded."


def build_asr_engine(settings: RuntimeSettings, config: AppConfig, logger: logging.Logger) -> FasterWhisperEngine:
    """Build a per-job ASR engine wrapper around a process-cached model."""

    max_items = max(1, int(getattr(config, "model_cache_max_items", 2) or 2))
    if _GLOBAL_MANAGER.max_items != max_items:
        _GLOBAL_MANAGER.configure(max_items=max_items, logger=logger)

    model = _GLOBAL_MANAGER.get_model(
        settings=settings,
        cpu_threads=config.cpu_threads,
        num_workers=config.num_workers,
        logger=logger,
    )
    return FasterWhisperEngine(
        settings,
        cpu_threads=config.cpu_threads,
        num_workers=config.num_workers,
        logger=logger,
        model=model,
    )


def clear_model_cache(logger: logging.Logger | None = None) -> None:
    _GLOBAL_MANAGER.clear(logger)


def get_global_model_manager() -> FasterWhisperModelManager:
    return _GLOBAL_MANAGER


def model_manager_snapshot() -> ModelManagerSnapshot:
    return _GLOBAL_MANAGER.snapshot()


__all__ = [
    "FasterWhisperModelKey",
    "FasterWhisperModelManager",
    "ModelManagerSnapshot",
    "ModelManagerState",
    "build_asr_engine",
    "clear_model_cache",
    "get_global_model_manager",
    "model_manager_snapshot",
]
