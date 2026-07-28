from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from app.asr.faster_whisper_engine import FasterWhisperEngine
from app.asr.model_source import resolve_faster_whisper_model_source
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

    def get_model(
        self,
        *,
        settings: RuntimeSettings,
        cpu_threads: int,
        num_workers: int,
        logger: logging.Logger,
    ) -> Any:
        try:
            source = resolve_faster_whisper_model_source(settings.model_size)
        except ValueError as exc:
            raise ASRError(str(exc)) from exc
        key = FasterWhisperModelKey(
            model_size=settings.model_size,
            model_source=source.identifier,
            model_revision=source.loader_revision,
            device=settings.device,
            compute_type=settings.compute_type,
            cpu_threads=max(0, int(cpu_threads)),
            num_workers=max(0, int(num_workers)),
        )

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                logger.info(
                    "Reusing cached Faster-Whisper model: model=%s device=%s compute=%s",
                    key.model_size,
                    key.device,
                    key.compute_type,
                )
                return cached

        model = self._load_model(key, logger)

        with self._lock:
            self._cache[key] = model
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_items:
                evicted_key, evicted_model = self._cache.popitem(last=False)
                logger.info(
                    "Evicting cached Faster-Whisper model: model=%s device=%s compute=%s",
                    evicted_key.model_size,
                    evicted_key.device,
                    evicted_key.compute_type,
                )
                try:
                    del evicted_model
                finally:
                    release_torch_memory(logger, reason="faster_whisper_lru_eviction")

        return model

    def clear(self, logger: logging.Logger | None = None) -> None:
        with self._lock:
            self._cache.clear()
        release_torch_memory(logger, reason="faster_whisper_cache_clear")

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
            raise ASRError(
                "Не удалось загрузить faster-whisper модель. Проверьте интернет при первом запуске, "
                "CUDA/cuDNN для GPU или используйте --device cpu."
            ) from exc


_GLOBAL_MANAGER = FasterWhisperModelManager()


def build_asr_engine(settings: RuntimeSettings, config: AppConfig, logger: logging.Logger) -> FasterWhisperEngine:
    """Build a per-job ASR engine wrapper around a process-cached model."""

    max_items = max(1, int(getattr(config, "model_cache_max_items", 2) or 2))
    if _GLOBAL_MANAGER.max_items != max_items:
        _GLOBAL_MANAGER.max_items = max_items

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
