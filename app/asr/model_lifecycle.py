from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.asr.failures import (
    ResourceConfigurationError,
    classify_asr_failure,
)
from app.asr.model_manager import (
    FasterWhisperModelManager,
    ModelManagerSnapshot,
    ModelManagerState,
    get_global_model_manager,
)
from app.asr.resource_policy import ResourceAdmissionPolicy
from app.asr.runtime_health import RuntimeHealthProbe, RuntimeHealthReport
from app.core.config import AppConfig
from app.core.exceptions import ASRError
from app.core.models import HardwareResources, RuntimeSettings
from app.core.runtime import (
    RuntimeResolutionError,
    detect_runtime_resources,
    resolve_runtime_settings,
)


class RuntimePreparationError(RuntimeError):
    """Typed public failure returned by doctor and model preparation."""

    def __init__(self, code: str, message: str, *, exit_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code


@dataclass(frozen=True, slots=True)
class ModelPreparationResult:
    runtime: RuntimeSettings
    resource_admission: dict[str, Any]
    manager: ModelManagerSnapshot
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtime": {
                "profile": self.runtime.profile_name,
                "model": self.runtime.model_size,
                "device": self.runtime.device,
                "compute_type": self.runtime.compute_type,
                "engine": self.runtime.engine,
                "batch_size": self.runtime.batch_size,
            },
            "resource_admission": dict(self.resource_admission),
            "model_manager": self.manager.to_dict(),
            "elapsed_seconds": self.elapsed_seconds,
        }


HardwareDetector = Callable[[logging.Logger | None], HardwareResources]


class ASRRuntimeService:
    """Own cached preflight state and optional process-local model preparation.

    This service does not own the model bytes. It coordinates the existing
    process-global model manager so worker jobs and server preload share one
    cache and one native model construction lock.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        logger: logging.Logger | None = None,
        health_probe: RuntimeHealthProbe | None = None,
        model_manager: FasterWhisperModelManager | None = None,
        hardware_detector: HardwareDetector = detect_runtime_resources,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.health_probe = health_probe or RuntimeHealthProbe()
        self.model_manager = model_manager or get_global_model_manager()
        self._hardware_detector = hardware_detector

        self._lock = threading.RLock()
        self._prepare_lock = threading.Lock()
        self._report: RuntimeHealthReport | None = None
        self._preload_thread: threading.Thread | None = None
        self._preload_started_at: float | None = None
        self._preload_finished_at: float | None = None
        self._preload_done = threading.Event()
        self._preload_error_code: str | None = None
        self._preload_error_message: str | None = None
        self._stopping = threading.Event()

    @property
    def report(self) -> RuntimeHealthReport | None:
        with self._lock:
            return self._report

    def refresh(self) -> RuntimeHealthReport:
        report = self.health_probe.run(self.config, self.logger)
        with self._lock:
            self._report = report
        return report

    def snapshot(self) -> dict[str, Any]:
        """Return immediately, even while a model is downloading."""

        with self._lock:
            report = self._report
            preload_thread = self._preload_thread
            preload_started_at = self._preload_started_at
            preload_finished_at = self._preload_finished_at
            preload_error_code = self._preload_error_code
            preload_error_message = self._preload_error_message
        stopping = self._stopping.is_set()

        manager = self.model_manager.snapshot()
        if report is None:
            return {
                "status": "stopping" if stopping else "checking",
                "ready": False,
                "enabled": self.config.asr_preflight_enabled,
                "strict": self.config.asr_preflight_strict,
                "checked_at": None,
                "exit_code": 3,
                "checks": [],
                "hardware": {},
                "effective_runtime": None,
                "model_source": None,
                "model": manager.to_dict(),
                "preload": self._preload_payload(
                    active=bool(preload_thread and preload_thread.is_alive()),
                    started_at=preload_started_at,
                    finished_at=preload_finished_at,
                    error_code=preload_error_code,
                    error_message=preload_error_message,
                ),
            }

        payload = report.to_dict()
        manager_failed = manager.state in {
            ModelManagerState.DEGRADED,
            ModelManagerState.FAILED,
        }
        strict_model_missing = (
            report.strict and manager.state != ModelManagerState.READY
        )
        ready = (
            report.ready
            and not manager_failed
            and not strict_model_missing
            and not stopping
        )
        if stopping:
            status = "stopping"
        elif manager.state == ModelManagerState.LOADING and ready:
            status = "preparing"
        elif ready:
            status = "available" if report.enabled else "disabled"
        else:
            status = "unavailable"

        payload.update(
            {
                "status": status,
                "ready": ready,
                "exit_code": report.exit_code if report.exit_code else (0 if ready else 3),
                "model": manager.to_dict(),
                "preload": self._preload_payload(
                    active=bool(preload_thread and preload_thread.is_alive()),
                    started_at=preload_started_at,
                    finished_at=preload_finished_at,
                    error_code=preload_error_code,
                    error_message=preload_error_message,
                ),
            }
        )
        return payload

    def prepare(self) -> ModelPreparationResult:
        """Resolve one deterministic runtime and load it into the shared cache."""

        with self._prepare_lock:
            if self._stopping.is_set():
                raise RuntimePreparationError(
                    "runtime_stopping",
                    "ASR runtime preparation was rejected because the process is stopping.",
                    exit_code=2,
                )

            report = self.refresh()
            if not report.ready:
                failed = next((check for check in report.checks if check.failed), None)
                raise RuntimePreparationError(
                    "runtime_preflight_failed" if failed is None else failed.code,
                    (
                        "ASR runtime preflight failed."
                        if failed is None
                        else failed.message
                    ),
                    exit_code=report.exit_code or 3,
                )
            if self.config.profile == "auto" and self.config.model_size is None:
                raise RuntimePreparationError(
                    "adaptive_model_selection_deferred",
                    (
                        "PROFILE=auto does not identify one model before media analysis. "
                        "Specify --model or choose a deterministic profile."
                    ),
                    exit_code=2,
                )

            started = time.perf_counter()
            try:
                hardware = self._hardware_detector(self.logger)
                requested = resolve_runtime_settings(
                    self.config,
                    self.logger,
                    resources=hardware,
                )
                decision = ResourceAdmissionPolicy.from_config(self.config).admit(
                    requested,
                    hardware=hardware,
                    config=self.config,
                )
                effective = decision.effective_runtime
                self.model_manager.configure(
                    max_items=self.config.model_cache_max_items,
                    logger=self.logger,
                )
                self.model_manager.get_model(
                    settings=effective,
                    cpu_threads=self.config.cpu_threads,
                    num_workers=self.config.num_workers,
                    logger=self.logger,
                )
            except RuntimeResolutionError as exc:
                raise RuntimePreparationError(
                    "runtime_resolution_failed",
                    "The configured ASR device cannot be resolved on this machine.",
                    exit_code=2,
                ) from exc
            except ResourceConfigurationError as exc:
                raise RuntimePreparationError(
                    exc.error_code,
                    str(exc),
                    exit_code=2,
                ) from exc
            except Exception as exc:
                classified = classify_asr_failure(exc)
                if classified is not None:
                    raise RuntimePreparationError(
                        classified.error_code,
                        str(classified),
                        exit_code=(
                            2
                            if isinstance(classified, ResourceConfigurationError)
                            else 3
                        ),
                    ) from exc
                if isinstance(exc, ASRError):
                    raise RuntimePreparationError(
                        "asr_dependency_unavailable",
                        (
                            "The Faster-Whisper runtime is unavailable. "
                            "Install the production dependencies."
                        ),
                        exit_code=3,
                    ) from exc
                raise RuntimePreparationError(
                    "model_preparation_failed",
                    "The configured ASR model could not be prepared.",
                    exit_code=3,
                ) from exc

            elapsed = round(max(0.0, time.perf_counter() - started), 6)
            return ModelPreparationResult(
                runtime=effective,
                resource_admission=decision.evidence(),
                manager=self.model_manager.snapshot(),
                elapsed_seconds=elapsed,
            )

    def start_preload(self) -> bool:
        """Start at most one daemon preload and return whether it was created."""

        with self._lock:
            if self._stopping.is_set():
                return False
            if self._preload_thread is not None and self._preload_thread.is_alive():
                return False
            self._preload_done.clear()
            self._preload_started_at = time.monotonic()
            self._preload_finished_at = None
            self._preload_error_code = None
            self._preload_error_message = None
            thread = threading.Thread(
                target=self._run_preload,
                name="numen-asr-model-preload",
                daemon=True,
            )
            self._preload_thread = thread
            thread.start()
            return True

    def wait_for_preload(self, timeout_seconds: float | None = None) -> bool:
        return self._preload_done.wait(timeout=timeout_seconds)

    def stop(self, *, timeout_seconds: float = 5.0) -> bool:
        self._stopping.set()
        with self._lock:
            thread = self._preload_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, timeout_seconds))
        return thread is None or not thread.is_alive()

    def _run_preload(self) -> None:
        try:
            result = self.prepare()
            self.logger.info(
                "ASR model preload completed: model=%s device=%s compute=%s seconds=%.3f",
                result.runtime.model_size,
                result.runtime.device,
                result.runtime.compute_type,
                result.elapsed_seconds,
            )
        except RuntimePreparationError as exc:
            self.logger.error("ASR model preload failed: code=%s message=%s", exc.code, exc)
            with self._lock:
                self._preload_error_code = exc.code
                self._preload_error_message = str(exc)
        except Exception:
            self.logger.exception("ASR model preload failed unexpectedly")
            with self._lock:
                self._preload_error_code = "model_preparation_failed"
                self._preload_error_message = "The configured ASR model could not be prepared."
        finally:
            with self._lock:
                self._preload_finished_at = time.monotonic()
            self._preload_done.set()

    def _preload_payload(
        self,
        *,
        active: bool,
        started_at: float | None,
        finished_at: float | None,
        error_code: str | None,
        error_message: str | None,
    ) -> dict[str, Any]:
        elapsed_seconds = (
            None
            if started_at is None
            else round(
                max(
                    0.0,
                    (finished_at if finished_at is not None else time.monotonic())
                    - started_at,
                ),
                3,
            )
        )
        timed_out = bool(
            active
            and elapsed_seconds is not None
            and elapsed_seconds > self.config.asr_model_preload_timeout_seconds
        )
        if timed_out and error_code is None:
            error_code = "model_preload_timeout"
            error_message = (
                "Model preparation exceeded its readiness deadline and continues in the "
                "background."
            )
        return {
            "configured": self.config.asr_model_preload,
            "active": active,
            "completed": self._preload_done.is_set(),
            "timeout_seconds": self.config.asr_model_preload_timeout_seconds,
            "elapsed_seconds": elapsed_seconds,
            "timed_out": timed_out,
            "last_error_code": error_code,
            "last_error_message": error_message,
        }


__all__ = [
    "ASRRuntimeService",
    "ModelPreparationResult",
    "RuntimePreparationError",
]
