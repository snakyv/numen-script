from __future__ import annotations

import logging
import threading
import time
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
from app.asr.resource_policy import ResourceAdmissionPolicy
from app.core.config import AppConfig
from app.core.exceptions import ASRError
from app.core.models import RuntimeSettings
from app.core.resource_manager import heavy_allocation_guard, release_torch_memory
from app.ml.residency import (
    ModelLease,
    ModelResidencyManager,
    ModelSpec,
    configure_global_model_residency,
    get_global_model_residency,
)

_BACKEND = "faster-whisper"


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
    owner_pid: int | None
    resident_estimated_mb: int
    free_vram_mb: int | None
    evictions: int
    admission_failures: int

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
            "owner_pid": self.owner_pid,
            "resident_estimated_mb": self.resident_estimated_mb,
            "free_vram_mb": self.free_vram_mb,
            "evictions": self.evictions,
            "admission_failures": self.admission_failures,
        }


class FasterWhisperModelManager:
    """ASR lifecycle adapter over the process-wide model residency manager.

    The worker creates a new LocalTranscriber for each job, but the underlying
    WhisperModel is immutable for a fixed model/device/compute configuration and
    can safely be reused. Decode-time options such as language, beam_size and VAD
    remain on the lightweight FasterWhisperEngine wrapper, so sharing the model
    does not leak per-job decoding policy across tasks. CUDA capacity and
    eviction are shared with WhisperX and PyAnnote rather than owned here.
    """

    def __init__(
        self,
        *,
        max_items: int = 2,
        residency_manager: ModelResidencyManager | None = None,
    ) -> None:
        self.max_items = max(1, int(max_items))
        self._residency = residency_manager or ModelResidencyManager(
            max_cpu_items=self.max_items,
            max_cuda_items=1,
            reserve_mb=0,
        )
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
        """Compatibility API for callers that do not retain a runtime engine.

        Production inference uses :meth:`acquire_model` and keeps its lease for
        the complete ASR stage. Returning an unleased object here is retained for
        doctor/tests and must not be used by new inference code.
        """

        lease = self.acquire_model(
            settings=settings,
            cpu_threads=cpu_threads,
            num_workers=num_workers,
            logger=logger,
        )
        model = lease.value
        lease.release()
        return model

    def acquire_model(
        self,
        *,
        settings: RuntimeSettings,
        cpu_threads: int,
        num_workers: int,
        logger: logging.Logger,
    ) -> ModelLease[Any]:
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
        spec = ModelSpec(
            backend=_BACKEND,
            identity=key,
            device=key.device,
            estimated_mb=ResourceAdmissionPolicy.model_residency_mb(settings),
            public_identity=key.public_identity(),
        )
        load_started = time.perf_counter()

        def record_loading() -> None:
            nonlocal load_started
            load_started = time.perf_counter()
            self._record_loading(
                key,
                source_resolution_seconds=source_resolution_seconds,
            )

        try:
            lease = self._residency.acquire(
                spec,
                loader=lambda: self._load_model(key, logger),
                on_load_start=record_loading,
            )
        except Exception as exc:
            self._record_load_failure(
                key,
                exc,
                elapsed_seconds=time.perf_counter() - load_started,
            )
            raise

        if lease.cache_hit:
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
        else:
            self._record_load_success(
                key,
                elapsed_seconds=lease.load_seconds or 0.0,
            )
        return lease

    def preload_model(
        self,
        *,
        settings: RuntimeSettings,
        cpu_threads: int,
        num_workers: int,
        logger: logging.Logger,
    ) -> None:
        lease = self.acquire_model(
            settings=settings,
            cpu_threads=cpu_threads,
            num_workers=num_workers,
            logger=logger,
        )
        lease.release()

    def configure(
        self,
        *,
        max_items: int,
        reserve_mb: int | None = None,
        cpu_reserve_mb: int | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """Apply a new capacity immediately instead of waiting for another miss."""

        self.max_items = max(1, int(max_items))
        self._residency.configure(
            max_cpu_items=self.max_items,
            max_cuda_items=1,
            reserve_mb=(
                self._residency.reserve_mb if reserve_mb is None else max(0, int(reserve_mb))
            ),
            cpu_reserve_mb=cpu_reserve_mb,
            logger=logger,
        )
        self._record_cache_inventory()

    def configure_from_app(self, config: AppConfig, logger: logging.Logger) -> None:
        if self._residency is get_global_model_residency():
            configure_global_model_residency(
                max_cpu_items=config.model_cache_max_items,
                reserve_mb=config.resource_vram_headroom_mb,
                gpu_lock_enabled=config.gpu_slot_lock_enabled,
                gpu_lock_timeout_seconds=config.gpu_slot_lock_timeout_seconds,
                cpu_reserve_mb=(
                    config.execution_ram_reserve_mb
                    if config.execution_resource_mode == "enforce"
                    else None
                ),
                logger=logger,
            )
            self.max_items = max(1, int(config.model_cache_max_items))
            self._record_cache_inventory()
            return
        self.configure(
            max_items=config.model_cache_max_items,
            reserve_mb=config.resource_vram_headroom_mb,
            cpu_reserve_mb=(
                config.execution_ram_reserve_mb
                if config.execution_resource_mode == "enforce"
                else None
            ),
            logger=logger,
        )

    def clear(self, logger: logging.Logger | None = None) -> None:
        self._residency.clear(backend=_BACKEND)
        self._record_cleared()
        release_torch_memory(logger, reason="faster_whisper_cache_clear")

    def cache_keys(self) -> tuple[FasterWhisperModelKey, ...]:
        return tuple(
            spec.identity
            for spec in self._residency.specs(backend=_BACKEND)
            if isinstance(spec.identity, FasterWhisperModelKey)
        )

    def snapshot(self) -> ModelManagerSnapshot:
        """Return a non-blocking, filesystem-safe model lifecycle snapshot."""

        residency = self._residency.snapshot()
        resident_models = tuple(
            item for item in residency.resident_models if item.backend == _BACKEND
        )
        cached_models = tuple(dict(item.public_identity) for item in resident_models)
        resident_estimated_mb = sum(item.estimated_mb for item in resident_models)
        with self._status_lock:
            state = self._state
            active_model = self._active_model
            if not cached_models and state == ModelManagerState.READY:
                state = ModelManagerState.EMPTY
                active_model = None
            return ModelManagerSnapshot(
                state=state,
                active_model=(
                    None if active_model is None else dict(active_model)
                ),
                cached_models=cached_models,
                cache_hits=self._cache_hits,
                cache_misses=self._cache_misses,
                successful_loads=self._successful_loads,
                failed_loads=self._failed_loads,
                last_source_resolution_seconds=self._last_source_resolution_seconds,
                last_load_seconds=self._last_load_seconds,
                last_ready_at=self._last_ready_at,
                last_error_code=self._last_error_code,
                last_error_message=self._last_error_message,
                owner_pid=residency.owner_pid if resident_models else None,
                resident_estimated_mb=resident_estimated_mb,
                free_vram_mb=residency.free_vram_mb,
                evictions=residency.evictions,
                admission_failures=residency.admission_failures,
            )

    def _public_cache_identities(
        self,
    ) -> tuple[dict[str, str | int | bool | None], ...]:
        snapshot = self._residency.snapshot()
        return tuple(
            dict(item.public_identity)
            for item in snapshot.resident_models
            if item.backend == _BACKEND
        )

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


_GLOBAL_MANAGER = FasterWhisperModelManager(
    residency_manager=get_global_model_residency(),
)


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

    _GLOBAL_MANAGER.configure_from_app(config, logger)
    lease = _GLOBAL_MANAGER.acquire_model(
        settings=settings,
        cpu_threads=config.cpu_threads,
        num_workers=config.num_workers,
        logger=logger,
    )
    try:
        return FasterWhisperEngine(
            settings,
            cpu_threads=config.cpu_threads,
            num_workers=config.num_workers,
            logger=logger,
            model=lease.value,
            model_lease=lease,
        )
    except BaseException:
        lease.release()
        raise


def clear_model_cache(logger: logging.Logger | None = None) -> None:
    _GLOBAL_MANAGER.clear(logger)


def clear_all_model_residency(logger: logging.Logger | None = None) -> None:
    get_global_model_residency().clear()
    _GLOBAL_MANAGER._record_cache_inventory()
    release_torch_memory(logger, reason="all_model_residency_clear")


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
    "clear_all_model_residency",
    "clear_model_cache",
    "get_global_model_manager",
    "model_manager_snapshot",
]
