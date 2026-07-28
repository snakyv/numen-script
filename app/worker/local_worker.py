from __future__ import annotations

import inspect
import logging
import os
import signal
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from app.core.config import AppConfig
from app.core.pipeline import LocalTranscriber
from app.core.resource_manager import release_torch_memory
from app.media.file_utils import validate_input_file
from app.planning import ResolvedExecutionPlan, execution_plan_to_dict
from app.storage.artifact_store import ArtifactStore
from app.storage.repository import JobRepository, SQLiteJobRepository, WebJob
from app.ui.logger import setup_logger


def _default_worker_id() -> str:
    """Return a process-scoped worker identity without exposing host metadata."""

    return f"local-{os.getpid()}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Runtime settings for the local SQLite polling worker."""

    worker_id: str = field(default_factory=_default_worker_id)
    poll_interval_seconds: float = 2.0
    stale_job_timeout_seconds: int = 6 * 60 * 60
    lease_seconds: int = 120
    heartbeat_interval_seconds: float = 30.0
    stale_scan_interval_seconds: float = 60.0
    once: bool = False


class _RunHeartbeat:
    """Background lease renewal for a single worker-owned run."""

    def __init__(
        self,
        *,
        repository: JobRepository,
        job_id: str,
        run_id: str,
        worker_id: str,
        lease_seconds: int,
        interval_seconds: float,
        logger: logging.Logger,
    ) -> None:
        self.repository = repository
        self.job_id = job_id
        self.run_id = run_id
        self.worker_id = worker_id
        self.lease_seconds = max(30, int(lease_seconds))
        requested_interval = max(1.0, float(interval_seconds))
        self.interval_seconds = min(requested_interval, max(1.0, self.lease_seconds / 3))
        self.logger = logger
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"numen-heartbeat-{run_id[:8]}",
            daemon=True,
        )

    def __enter__(self) -> _RunHeartbeat:
        self._thread.start()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self._stop.set()
        self._thread.join(timeout=self.interval_seconds + 1.0)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                renewed = self.repository.heartbeat_run(
                    self.job_id,
                    self.run_id,
                    worker_id=self.worker_id,
                    lease_seconds=self.lease_seconds,
                )
                if not renewed:
                    return
            except Exception:
                self.logger.exception(
                    "Run heartbeat failed: job_id=%s run_id=%s",
                    self.job_id,
                    self.run_id,
                )


class LocalTranscriptionWorker:
    """Polls queued jobs from JobRepository and executes the ML pipeline.

    This worker is intentionally process-local and SQLite-friendly. It is the
    production-safety bridge between the MVP web app and a future Redis/Celery or
    RabbitMQ worker fleet. FastAPI creates durable queued jobs; this worker owns
    heavy CPU/GPU execution and records all outcomes in the repository.
    """

    def __init__(
        self,
        *,
        base_config: AppConfig,
        repository: JobRepository,
        artifact_store: ArtifactStore | None = None,
        worker_config: WorkerConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.base_config = base_config
        self.repository = repository
        self.artifact_store = artifact_store or ArtifactStore.from_database_path(base_config.job_db_path)
        self.worker_config = worker_config or WorkerConfig()
        self.logger = logger or setup_logger(
            base_config.log_dir,
            privacy_mode=base_config.privacy_mode,
        )
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._current_job_id: str | None = None
        self._last_stale_scan_monotonic = 0.0

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        *,
        worker_config: WorkerConfig | None = None,
    ) -> LocalTranscriptionWorker:
        repository = SQLiteJobRepository(config.job_db_path)
        artifact_store = ArtifactStore.from_database_path(config.job_db_path)
        return cls(
            base_config=config,
            repository=repository,
            artifact_store=artifact_store,
            worker_config=worker_config,
        )

    def request_stop(self) -> None:
        """Ask the polling loop to stop after the current job or sleep cycle."""

        with self._lifecycle_lock:
            self._stop_event.set()

    @property
    def stop_requested(self) -> bool:
        """Return whether the worker is draining and must not claim new work."""

        return self._stop_event.is_set()

    @property
    def current_job_id(self) -> str | None:
        """Return the currently owned job without exposing mutable worker state."""

        with self._lifecycle_lock:
            return self._current_job_id

    def install_signal_handlers(self) -> None:
        """Install SIGINT/SIGTERM handlers for graceful CLI shutdown."""

        def _handler(signum: int, _frame: object | None) -> None:
            self.logger.info("Worker stop requested by signal %s", signum)
            self.request_stop()

        signal.signal(signal.SIGINT, _handler)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handler)

    def run_forever(self) -> None:
        """Poll the repository forever until interrupted."""

        self._maybe_mark_stale_jobs(force=True)
        self.logger.info(
            "Worker started: id=%s db=%s poll_interval=%.2fs",
            self.worker_config.worker_id,
            self.base_config.job_db_path,
            self.worker_config.poll_interval_seconds,
        )

        while not self._stop_event.is_set():
            processed = self.run_once()

            if self.worker_config.once:
                break

            if not processed:
                self._stop_event.wait(max(0.1, self.worker_config.poll_interval_seconds))

        self.logger.info("Worker stopped: id=%s", self.worker_config.worker_id)

    def run_once(self) -> bool:
        """Claim and process a single queued job.

        Returns True when a job was claimed, even if the job failed internally.
        Returns False when the queue was empty.
        """

        self._maybe_mark_stale_jobs()
        with self._lifecycle_lock:
            if self._stop_event.is_set():
                return False
            job = self._claim_next_job()
        if job is None:
            return False

        with self._lifecycle_lock:
            self._current_job_id = job.id
        try:
            self._process_claimed_job(job)
        finally:
            with self._lifecycle_lock:
                self._current_job_id = None
        return True

    def _claim_next_job(self) -> WebJob | None:
        try:
            return self.repository.claim_next_queued(
                worker_id=self.worker_config.worker_id,
                lease_seconds=self.worker_config.lease_seconds,
            )
        except Exception:
            self.logger.exception("Failed to claim queued job")
            return None

    def _process_claimed_job(self, job: WebJob) -> None:
        run_id = job.active_run_id
        if not run_id:
            self.logger.error("Claimed job has no active run: id=%s", job.id)
            return

        started = time.perf_counter()
        self.logger.info(
            "Processing job: id=%s run_id=%s attempt=%d file=%s",
            job.id,
            run_id,
            job.attempt_number,
            job.original_filename,
        )

        heartbeat = _RunHeartbeat(
            repository=self.repository,
            job_id=job.id,
            run_id=run_id,
            worker_id=self.worker_config.worker_id,
            lease_seconds=self.worker_config.lease_seconds,
            interval_seconds=self.worker_config.heartbeat_interval_seconds,
            logger=self.logger,
        )

        try:
            with heartbeat:
                self.repository.add_event(
                    job.id,
                    "worker",
                    f"Attempt {job.attempt_number} started by {self.worker_config.worker_id}",
                )
                self._update_progress(
                    job.id,
                    run_id,
                    "preparing",
                    "Preparing runtime configuration from saved job settings.",
                )

                job_config = self._build_job_config(job)
                job_logger = setup_logger(job_config.log_dir, privacy_mode=job_config.privacy_mode)
                transcriber_kwargs = {
                    "event_callback": lambda stage, message: self._record_pipeline_event(
                        job.id,
                        run_id,
                        stage,
                        message,
                    ),
                    "plan_callback": lambda plan: self._persist_execution_plan(
                        job.id,
                        run_id,
                        plan,
                    ),
                    "execution_id": run_id,
                }
                if "cancellation_check" in inspect.signature(LocalTranscriber).parameters:
                    transcriber_kwargs["cancellation_check"] = lambda: self._job_was_cancelled(job.id)
                transcriber = LocalTranscriber(
                    job_config,
                    job_logger,
                    **transcriber_kwargs,
                )

                if self._job_was_cancelled(job.id):
                    self._finalize_cancellation(job.id, run_id)
                    return

                self._update_progress(job.id, run_id, "validating", "Validating uploaded media path.")
                input_path = validate_input_file(job.uploaded_path)

                if self._job_was_cancelled(job.id):
                    self._finalize_cancellation(job.id, run_id)
                    return

                self._update_progress(
                    job.id,
                    run_id,
                    "processing",
                    "Running transcription pipeline...",
                )
                result, saved = transcriber.transcribe_file(input_path)

                if self._job_was_cancelled(job.id):
                    self._finalize_cancellation(job.id, run_id)
                    self.logger.info(
                        "Job cancelled after pipeline returned: id=%s run_id=%s",
                        job.id,
                        run_id,
                    )
                    return

                self._update_progress(
                    job.id,
                    run_id,
                    "exporting",
                    "Saving transcript results and export metadata.",
                )
                telemetry = result.pipeline_telemetry
                execution_time = (
                    telemetry.processing_seconds
                    if telemetry is not None
                    else round(time.perf_counter() - started, 4)
                )
                chunks_processed = telemetry.chunk_count if telemetry is not None else None
                published = self.artifact_store.publish_transcription_records(
                    job.id,
                    result_payload=result.to_dict(),
                    exported_files=saved,
                    run_id=run_id,
                )
                export_records = dict(published.exports)
                segmentation_payload = result.settings.get("segmentation_report")
                repair_payload = result.settings.get("repair_report")
                if "segmentation_report" not in export_records and isinstance(segmentation_payload, dict):
                    export_records["segmentation_report"] = self.artifact_store.save_json(
                        job.id,
                        kind="segmentation_report",
                        payload=segmentation_payload,
                        filename="segmentation_report.json",
                        run_id=run_id,
                        overwrite=True,
                    )
                if "repair_report" not in export_records and isinstance(repair_payload, dict):
                    export_records["repair_report"] = self.artifact_store.save_json(
                        job.id,
                        kind="repair_report",
                        payload=repair_payload,
                        filename="repair_report.json",
                        run_id=run_id,
                        overwrite=True,
                    )
                self.repository.complete_run(
                    job.id,
                    run_id,
                    worker_id=self.worker_config.worker_id,
                    result_record=published.result,
                    export_records=export_records,
                    segment_count=published.segment_count,
                    profile=result.profile_name,
                    language=result.detected_language,
                    device=result.device,
                    engine=result.settings.get("engine", job_config.engine or "profile"),
                    settings=result.settings,
                    execution_time=execution_time,
                    chunks_processed=chunks_processed,
                )
                self.logger.info(
                    "Job completed: id=%s run_id=%s execution_time=%.2fs",
                    job.id,
                    run_id,
                    execution_time or 0.0,
                )

        except Exception as exc:
            if self._job_was_cancelled(job.id):
                self.logger.info(
                    "Job raised after cancellation; preserving cancellation: id=%s run_id=%s",
                    job.id,
                    run_id,
                )
                self._finalize_cancellation(job.id, run_id)
                return

            tb = traceback.format_exc()
            self.logger.error("Job failed: id=%s run_id=%s error=%s", job.id, run_id, exc)
            self.logger.debug("Job traceback: id=%s run_id=%s\n%s", job.id, run_id, tb)
            self.repository.fail_run(
                job.id,
                run_id,
                worker_id=self.worker_config.worker_id,
                error_code=type(exc).__name__,
                error_message=str(exc),
            )
            self.repository.add_event(
                job.id,
                "worker_error",
                "Detailed traceback was written to the worker log.",
            )
        finally:
            release_torch_memory(self.logger, reason="worker_job_finished")

    def _persist_execution_plan(
        self,
        job_id: str,
        run_id: str,
        plan: ResolvedExecutionPlan,
    ) -> None:
        """Atomically publish and bind the immutable plan before model loading."""

        record = self.artifact_store.save_json(
            job_id,
            kind="execution_plan",
            payload=execution_plan_to_dict(plan),
            filename="execution_plan.json",
            run_id=run_id,
            overwrite=False,
        )
        self.repository.attach_execution_plan(
            job_id,
            run_id,
            worker_id=self.worker_config.worker_id,
            record=record,
            plan_version=plan.plan_version,
            planner_version=plan.planner_version,
            plan_hash=plan.plan_hash,
            input_fingerprint=plan.input_fingerprint,
        )

    def _job_was_cancelled(self, job_id: str) -> bool:
        try:
            current = self.repository.get(job_id)
        except Exception:
            self.logger.exception("Failed to read cancellation state: job_id=%s", job_id)
            return False

        return current is not None and current.status in {
            "cancelling",
            "cancelled",
            "pending_deletion",
        }

    def _finalize_cancellation(self, job_id: str, run_id: str) -> None:
        try:
            self.repository.finalize_cancellation(
                job_id,
                run_id,
                worker_id=self.worker_config.worker_id,
            )
        except Exception:
            self.logger.exception(
                "Failed to finalize cancellation: job_id=%s run_id=%s",
                job_id,
                run_id,
            )

    def _update_progress(self, job_id: str, run_id: str, stage: str, message: str) -> None:
        updated = self.repository.update_progress(
            job_id,
            run_id,
            worker_id=self.worker_config.worker_id,
            stage=stage,
            message=message,
            lease_seconds=self.worker_config.lease_seconds,
        )
        if not updated and not self._job_was_cancelled(job_id):
            raise RuntimeError(f"Worker lost ownership of run {run_id}")

    def _record_pipeline_event(self, job_id: str, run_id: str, stage: str, message: str) -> None:
        """Persist one pipeline event while renewing the active run lease."""

        try:
            if self._job_was_cancelled(job_id):
                return
            self._update_progress(job_id, run_id, stage, message)
        except Exception:
            self.logger.exception(
                "Failed to record pipeline event: job_id=%s run_id=%s stage=%s",
                job_id,
                run_id,
                stage,
            )

    def _build_job_config(self, job: WebJob) -> AppConfig:
        """Reconstruct job-specific AppConfig from stored DB params.

        Secrets such as HF_TOKEN are intentionally not persisted in SQLite. They
        come from the current process environment/base config. User-selected web
        options are stored under ``settings.config_overrides`` by the upload route.
        """

        settings = job.settings or {}
        raw_overrides = settings.get("config_overrides", {})
        if not isinstance(raw_overrides, dict):
            raw_overrides = {}

        overrides = dict(raw_overrides)
        overrides.setdefault("profile", job.profile)
        overrides.setdefault("language", job.language)
        overrides.setdefault("device", job.device)
        if job.engine != "profile":
            overrides.setdefault("engine", job.engine)

        converted = self._convert_config_overrides(overrides)
        config = replace(self.base_config, **converted) if converted else self.base_config
        config.validate()
        return config

    def _convert_config_overrides(self, overrides: dict[str, Any]) -> dict[str, Any]:
        path_fields = {
            "output_dir",
            "log_dir",
            "temp_dir",
            "correction_dict",
            "benchmark_reference_path",
            "benchmark_output_path",
            "job_db_path",
        }
        tuple_path_fields = {"vocabulary_files"}
        tuple_str_fields = {"explicit_overrides", "benchmark_profiles"}
        allowed_fields = set(self.base_config.__dataclass_fields__)  # type: ignore[attr-defined]
        converted: dict[str, Any] = {}

        for key, value in overrides.items():
            if key not in allowed_fields or key in {"adaptive_strategy"}:
                continue
            if value is None:
                converted[key] = None
            elif key in path_fields:
                converted[key] = Path(str(value))
            elif key in tuple_path_fields:
                converted[key] = tuple(Path(str(item)) for item in value) if isinstance(value, list) else ()
            elif key in tuple_str_fields:
                converted[key] = (
                    tuple(str(item) for item in value) if isinstance(value, list | tuple) else tuple()
                )
            else:
                converted[key] = value

        # Never persist secrets in DB. Keep them from the worker process config.
        converted["hf_token"] = self.base_config.hf_token
        return converted

    def _maybe_mark_stale_jobs(self, *, force: bool = False) -> None:
        now = time.monotonic()
        interval = max(1.0, self.worker_config.stale_scan_interval_seconds)
        if not force and now - self._last_stale_scan_monotonic < interval:
            return
        self._last_stale_scan_monotonic = now
        self._mark_stale_jobs_if_supported()

    def _mark_stale_jobs_if_supported(self) -> None:
        marker = getattr(self.repository, "mark_stale_running_as_failed", None)
        if not callable(marker):
            return

        try:
            failed = marker(older_than_seconds=self.worker_config.stale_job_timeout_seconds)
        except Exception:
            self.logger.exception("Failed to mark stale jobs")
            return

        if failed:
            self.logger.warning("Marked stale processing jobs as failed: %d", failed)


def run_local_worker(
    config: AppConfig,
    *,
    worker_id: str | None = None,
    poll_interval_seconds: float = 2.0,
    stale_job_timeout_seconds: int = 6 * 60 * 60,
    once: bool = False,
) -> None:
    """Convenience entry point used by CLI."""

    worker = LocalTranscriptionWorker.from_config(
        config,
        worker_config=WorkerConfig(
            worker_id=worker_id or _default_worker_id(),
            poll_interval_seconds=poll_interval_seconds,
            stale_job_timeout_seconds=stale_job_timeout_seconds,
            once=once,
        ),
    )
    try:
        worker.install_signal_handlers()
        worker.run_forever()
    finally:
        repository = worker.repository
        if isinstance(repository, SQLiteJobRepository):
            repository.close()
