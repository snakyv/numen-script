from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.core.config import AppConfig
from app.storage.artifact_store import ArtifactStore
from app.storage.repository import SQLiteJobRepository
from app.worker.local_worker import LocalTranscriptionWorker, WorkerConfig


class WorkerRuntimeState(StrEnum):
    """Observable lifecycle states for the managed local worker."""

    STOPPED = "stopped"
    STARTING = "starting"
    READY = "ready"
    BUSY = "busy"
    DRAINING = "draining"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class WorkerRuntimeSnapshot:
    """Immutable, frontend-safe view of the worker runtime."""

    mode: str
    state: WorkerRuntimeState
    worker_id: str | None
    current_job_id: str | None
    alive: bool
    ready: bool
    accepting_jobs: bool
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "state": self.state.value,
            "worker_id": self.worker_id,
            "current_job_id": self.current_job_id,
            "alive": self.alive,
            "ready": self.ready,
            "accepting_jobs": self.accepting_jobs,
            "last_error": self.last_error,
        }


RepositoryFactory = Callable[[Path | str], SQLiteJobRepository]
WorkerFactory = Callable[..., LocalTranscriptionWorker]


def external_worker_snapshot() -> WorkerRuntimeSnapshot:
    """Return an honest status for an externally managed, unverified worker."""

    return WorkerRuntimeSnapshot(
        mode="external",
        state=WorkerRuntimeState.STOPPED,
        worker_id=None,
        current_job_id=None,
        alive=False,
        ready=False,
        accepting_jobs=False,
        last_error=None,
    )


class WorkerSupervisor:
    """Own one embedded worker, its thread, and its private SQLite repository.

    The API repository is intentionally never shared with this object. Each
    repository operation creates its own SQLAlchemy session, while SQLite WAL
    and atomic job claims preserve the existing durable queue contract.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        worker_config: WorkerConfig | None = None,
        repository_factory: RepositoryFactory | None = None,
        worker_factory: WorkerFactory | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.worker_config = worker_config or WorkerConfig.from_app_config(config)
        self.logger = logger or logging.getLogger(__name__)
        self._repository_factory = repository_factory or SQLiteJobRepository
        self._worker_factory = worker_factory or LocalTranscriptionWorker

        self._lock = threading.RLock()
        self._started_event = threading.Event()
        self._stopped_event = threading.Event()
        self._state = WorkerRuntimeState.STOPPED
        self._last_error: str | None = None
        self._repository: SQLiteJobRepository | None = None
        self._worker: LocalTranscriptionWorker | None = None
        self._thread: threading.Thread | None = None

    @property
    def repository(self) -> SQLiteJobRepository | None:
        """Return the worker-owned repository for diagnostics and tests."""

        with self._lock:
            return self._repository

    def snapshot(self) -> WorkerRuntimeSnapshot:
        """Return a consistent lifecycle snapshot without blocking the worker."""

        with self._lock:
            worker = self._worker
            thread = self._thread
            state = self._state
            current_job_id = worker.current_job_id if worker is not None else None
            alive = bool(thread is not None and thread.is_alive())
            if state == WorkerRuntimeState.READY and current_job_id is not None:
                state = WorkerRuntimeState.BUSY
            ready = state in {WorkerRuntimeState.READY, WorkerRuntimeState.BUSY} and alive
            return WorkerRuntimeSnapshot(
                mode="embedded",
                state=state,
                worker_id=self.worker_config.worker_id,
                current_job_id=current_job_id,
                alive=alive,
                ready=ready,
                accepting_jobs=ready and not worker.stop_requested if worker is not None else False,
                last_error=self._last_error,
            )

    def model_runtime_snapshot(self) -> dict[str, Any] | None:
        """Expose only the worker/child model telemetry used by API readiness."""

        with self._lock:
            worker = self._worker
        if worker is None:
            return None
        provider = getattr(worker, "model_runtime_snapshot", None)
        return provider() if callable(provider) else None

    def start(
        self,
        *,
        timeout_seconds: float = 5.0,
        wait_until_ready: bool = True,
    ) -> WorkerRuntimeSnapshot:
        """Start one worker, optionally returning while child preload is running."""

        wait_for_existing_start = False
        with self._lock:
            if self._state in {WorkerRuntimeState.READY, WorkerRuntimeState.BUSY}:
                return self.snapshot()
            if self._state == WorkerRuntimeState.STARTING:
                wait_for_existing_start = True
            elif self._state == WorkerRuntimeState.DRAINING:
                raise RuntimeError("Embedded worker is draining and cannot be restarted yet.")
            elif self._state == WorkerRuntimeState.FAILED:
                raise RuntimeError(
                    "Embedded worker supervisor is failed; create a new supervisor before restarting."
                )
            else:
                self._prepare_start_locked()

        if not wait_until_ready:
            return self.snapshot()

        if not self._started_event.wait(max(0.01, float(timeout_seconds))):
            self.stop(timeout_seconds=1.0)
            with self._lock:
                self._state = WorkerRuntimeState.FAILED
                self._last_error = "Timed out waiting for the embedded worker thread to start."
            raise TimeoutError(self._last_error)

        snapshot = self.snapshot()
        if snapshot.state == WorkerRuntimeState.FAILED:
            raise RuntimeError(snapshot.last_error or "Embedded worker failed during startup.")
        if wait_for_existing_start and not snapshot.ready:
            raise RuntimeError("Embedded worker did not become ready.")
        return snapshot

    def stop(self, *, timeout_seconds: float | None = None) -> WorkerRuntimeSnapshot:
        """Drain the active job, stop polling, and close worker resources.

        ``None`` uses the configured bounded shutdown budget. In process-isolated
        mode the supervisor hard-stops a child that exceeds that budget. An
        explicit finite timeout remains diagnostic: on expiry the worker stays
        alive in ``draining`` state so callers can inspect or wait again.
        """

        enforce_bound = timeout_seconds is None
        join_timeout = (
            self.worker_config.shutdown_timeout_seconds
            if timeout_seconds is None
            else max(0.0, float(timeout_seconds))
        )
        with self._lock:
            thread = self._thread
            worker = self._worker
            if thread is None or not thread.is_alive():
                if self._state != WorkerRuntimeState.FAILED:
                    self._state = WorkerRuntimeState.STOPPED
                return self.snapshot()
            if self._state != WorkerRuntimeState.FAILED:
                self._state = WorkerRuntimeState.DRAINING
            if worker is not None:
                worker.request_stop()

        thread.join(timeout=join_timeout)
        if thread.is_alive() and enforce_bound and self.worker_config.process_isolation:
            force_stop = getattr(worker, "force_stop_active_execution", None)
            if callable(force_stop):
                self.logger.warning(
                    "Embedded worker exceeded graceful shutdown budget; stopping ML process."
                )
                force_stop()
                thread.join(
                    timeout=(
                        2 * self.worker_config.terminate_timeout_seconds
                        + self.worker_config.process_poll_interval_seconds
                        + 1.0
                    )
                )
        return self.snapshot()

    def wait_until_stopped(self, timeout_seconds: float | None = None) -> bool:
        """Wait for repository cleanup and return whether shutdown completed."""

        return self._stopped_event.wait(timeout=timeout_seconds)

    def _prepare_start_locked(self) -> None:
        self._state = WorkerRuntimeState.STARTING
        self._last_error = None
        self._started_event.clear()
        self._stopped_event.clear()

        repository: SQLiteJobRepository | None = None
        try:
            repository = self._repository_factory(self.config.job_db_path)
            worker = self._worker_factory(
                base_config=self.config,
                repository=repository,
                artifact_store=ArtifactStore.from_database_path(self.config.job_db_path),
                worker_config=self.worker_config,
            )
            thread = threading.Thread(
                target=self._run_worker,
                name=f"numen-embedded-worker-{self.worker_config.worker_id}",
                daemon=False,
            )
            self._repository = repository
            self._worker = worker
            self._thread = thread
            thread.start()
        except Exception as exc:
            if repository is not None:
                repository.close()
            self._repository = None
            self._worker = None
            self._thread = None
            self._state = WorkerRuntimeState.FAILED
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._started_event.set()
            self._stopped_event.set()
            raise RuntimeError(f"Could not start embedded worker: {self._last_error}") from exc

    def _run_worker(self) -> None:
        with self._lock:
            worker = self._worker
            repository = self._repository

        try:
            if worker is None or repository is None:
                raise RuntimeError("Embedded worker resources were not initialized.")
            prepare_runtime = getattr(worker, "prepare_runtime", None)
            if callable(prepare_runtime):
                prepare_runtime()
            with self._lock:
                if self._state != WorkerRuntimeState.DRAINING:
                    self._state = WorkerRuntimeState.READY
                self._started_event.set()
            worker.run_forever()
        except Exception as exc:
            self.logger.exception("Embedded worker terminated unexpectedly")
            with self._lock:
                self._state = WorkerRuntimeState.FAILED
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._started_event.set()
        finally:
            if repository is not None:
                try:
                    repository.close()
                except Exception as exc:
                    self.logger.exception("Embedded worker repository cleanup failed")
                    with self._lock:
                        self._state = WorkerRuntimeState.FAILED
                        self._last_error = f"{type(exc).__name__}: {exc}"

            with self._lock:
                if self._state != WorkerRuntimeState.FAILED:
                    self._state = WorkerRuntimeState.STOPPED
                self._worker = None
                self._repository = None
                self._stopped_event.set()


__all__ = [
    "WorkerRuntimeSnapshot",
    "WorkerRuntimeState",
    "WorkerSupervisor",
    "external_worker_snapshot",
]
