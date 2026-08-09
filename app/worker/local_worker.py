from __future__ import annotations

import copy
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

from app.asr.failures import classify_asr_failure, failure_code, public_failure_message
from app.asr.model_lifecycle import ASRRuntimeService, RuntimePreparationError
from app.asr.model_manager import clear_model_cache, model_manager_snapshot
from app.asr.resource_policy import ResourceAdmissionPolicy
from app.core.config import AppConfig
from app.core.models import RuntimeSettings
from app.core.pipeline import LocalTranscriber
from app.core.resource_manager import release_torch_memory
from app.core.runtime import detect_runtime_resources
from app.media.file_utils import output_directory_name, validate_input_file
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError
from app.pipeline.recovery import RecoveryReport, RecoverySource
from app.planning import ResolvedExecutionPlan, execution_plan_from_dict, execution_plan_to_dict
from app.storage.artifact_store import ArtifactStore
from app.storage.repository import JobRepository, SQLiteJobRepository, WebJob
from app.ui.logger import setup_logger
from app.worker.process_executor import (
    ExecutionAbortReason,
    ProcessExecutionAborted,
    ProcessExecutionRequest,
    ProcessPreloadError,
    ProcessTerminationError,
    ProcessTranscriptionExecutor,
    RemotePipelineError,
    TranscriptionExecutionOutput,
    process_result_path,
)


def _default_worker_id() -> str:
    """Return a process-scoped worker identity without exposing host metadata."""

    return f"local-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _empty_model_manager_payload(
    *,
    state: str,
    error_code: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    return {
        "state": state,
        "active_model": None,
        "cached_models": [],
        "cache_hits": 0,
        "cache_misses": 0,
        "successful_loads": 0,
        "failed_loads": 1 if state == "failed" else 0,
        "last_source_resolution_seconds": None,
        "last_load_seconds": None,
        "last_ready_at": None,
        "last_error_code": error_code,
        "last_error_message": error_message,
        "owner_pid": None,
        "resident_estimated_mb": 0,
        "free_vram_mb": None,
        "evictions": 0,
        "admission_failures": 0,
    }


def _preload_payload(
    config: AppConfig,
    *,
    active: bool,
    completed: bool,
    elapsed_seconds: float | None,
    error_code: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    timed_out = bool(
        error_code == "model_preload_timeout"
        or (
            active
            and elapsed_seconds is not None
            and elapsed_seconds > config.asr_model_preload_timeout_seconds
        )
    )
    return {
        "configured": config.asr_model_preload,
        "active": active,
        "completed": completed,
        "timeout_seconds": config.asr_model_preload_timeout_seconds,
        "elapsed_seconds": (
            None if elapsed_seconds is None else round(max(0.0, elapsed_seconds), 3)
        ),
        "timed_out": timed_out,
        "last_error_code": error_code,
        "last_error_message": error_message,
    }


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Runtime settings for the local SQLite polling worker."""

    worker_id: str = field(default_factory=_default_worker_id)
    poll_interval_seconds: float = 2.0
    stale_job_timeout_seconds: int = 6 * 60 * 60
    lease_seconds: int = 120
    heartbeat_interval_seconds: float = 30.0
    stale_scan_interval_seconds: float = 60.0
    auto_recovery_enabled: bool = True
    max_recovery_attempts: int = 2
    process_isolation: bool = False
    process_poll_interval_seconds: float = 0.25
    cancellation_grace_seconds: float = 5.0
    terminate_timeout_seconds: float = 5.0
    shutdown_timeout_seconds: float = 20.0
    once: bool = False

    @classmethod
    def from_app_config(cls, config: AppConfig, **overrides: Any) -> WorkerConfig:
        """Build production worker settings from validated application config."""

        values: dict[str, Any] = {
            "auto_recovery_enabled": config.worker_auto_recovery,
            "max_recovery_attempts": config.worker_max_recovery_attempts,
            "process_isolation": config.worker_process_isolation,
            "process_poll_interval_seconds": config.worker_process_poll_interval_seconds,
            "cancellation_grace_seconds": config.worker_cancel_grace_seconds,
            "terminate_timeout_seconds": config.worker_terminate_timeout_seconds,
            "shutdown_timeout_seconds": config.worker_shutdown_timeout_seconds,
        }
        values.update(overrides)
        return cls(**values)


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
        self._ownership_lost = threading.Event()
        self._lease_deadline_monotonic = time.monotonic() + self.lease_seconds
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

    @property
    def ownership_lost(self) -> bool:
        """Return whether lease renewal proved that this worker was fenced out."""

        return self._ownership_lost.is_set()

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
                    self.logger.warning(
                        "Run ownership lost during heartbeat: job_id=%s run_id=%s",
                        self.job_id,
                        self.run_id,
                    )
                    self._ownership_lost.set()
                    return
                self._lease_deadline_monotonic = time.monotonic() + self.lease_seconds
            except Exception:
                self.logger.exception(
                    "Run heartbeat failed: job_id=%s run_id=%s",
                    self.job_id,
                    self.run_id,
                )
                if time.monotonic() >= self._lease_deadline_monotonic:
                    self._ownership_lost.set()
                    return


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
        process_executor: ProcessTranscriptionExecutor | None = None,
    ) -> None:
        self.base_config = base_config
        self.repository = repository
        self.artifact_store = artifact_store or ArtifactStore.from_database_path(base_config.job_db_path)
        # Direct construction remains an inline-compatible low-level API for
        # tests and embedders. Production entry points use ``from_app_config``.
        self.worker_config = worker_config or WorkerConfig()
        self.logger = logger or setup_logger(
            base_config.log_dir,
            privacy_mode=base_config.privacy_mode,
        )
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._current_job_id: str | None = None
        self._last_stale_scan_monotonic = 0.0
        self._process_executor = process_executor
        self._runtime_prepare_lock = threading.Lock()
        self._model_runtime: dict[str, Any] | None = None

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
            worker_config=worker_config or WorkerConfig.from_app_config(config),
        )

    def request_stop(self) -> None:
        """Ask the polling loop and an active isolated pipeline to stop."""

        with self._lifecycle_lock:
            self._stop_event.set()

    def force_stop_active_execution(self) -> None:
        """Hard-stop the isolated ML process after supervisor timeout."""

        with self._lifecycle_lock:
            executor = self._process_executor
        if executor is not None:
            executor.force_stop(ExecutionAbortReason.WORKER_SHUTDOWN)

    @property
    def stop_requested(self) -> bool:
        """Return whether the worker is draining and must not claim new work."""

        return self._stop_event.is_set()

    @property
    def current_job_id(self) -> str | None:
        """Return the currently owned job without exposing mutable worker state."""

        with self._lifecycle_lock:
            return self._current_job_id

    def model_runtime_snapshot(self) -> dict[str, Any] | None:
        """Return the last child-owned model status without blocking startup."""

        with self._lifecycle_lock:
            snapshot = (
                None if self._model_runtime is None else copy.deepcopy(self._model_runtime)
            )
            executor = self._process_executor
        if (
            snapshot is not None
            and self.worker_config.process_isolation
            and executor is not None
        ):
            owner_pid = snapshot["model"].get("owner_pid")
            if owner_pid is not None and (
                not executor.process_alive or executor.process_id != owner_pid
            ):
                snapshot["model"] = _empty_model_manager_payload(state="empty")
        return snapshot

    def prepare_runtime(self) -> dict[str, Any] | None:
        """Preload in the process that will execute jobs, never in the API process."""

        if not self.base_config.asr_model_preload:
            return None
        with self._runtime_prepare_lock:
            existing = self.model_runtime_snapshot()
            if existing is not None and existing["preload"].get("completed"):
                if (
                    self.base_config.asr_preflight_strict
                    and existing["preload"].get("last_error_code")
                ):
                    raise RuntimeError("Strict worker model preload did not complete successfully.")
                return existing

            started = time.monotonic()
            self._set_model_runtime(
                model=_empty_model_manager_payload(state="loading"),
                preload=_preload_payload(
                    self.base_config,
                    active=True,
                    completed=False,
                    elapsed_seconds=0.0,
                ),
            )
            try:
                if self.worker_config.process_isolation:
                    result = self._get_process_executor().preload(self.base_config)
                    model_payload = result.model_manager
                    elapsed_seconds = result.elapsed_seconds
                else:
                    prepared = ASRRuntimeService(
                        self.base_config,
                        logger=self.logger,
                    ).prepare()
                    model_payload = prepared.manager.to_dict()
                    elapsed_seconds = prepared.elapsed_seconds
                self._set_model_runtime(
                    model=model_payload,
                    preload=_preload_payload(
                        self.base_config,
                        active=False,
                        completed=True,
                        elapsed_seconds=elapsed_seconds,
                    ),
                )
                self.logger.info(
                    "Worker-owned ASR preload completed: owner_pid=%s seconds=%.3f",
                    model_payload.get("owner_pid"),
                    elapsed_seconds,
                )
            except (ProcessPreloadError, RuntimePreparationError) as exc:
                error_code = getattr(exc, "error_code", getattr(exc, "code", "model_preparation_failed"))
                elapsed_seconds = max(0.0, time.monotonic() - started)
                self._set_model_runtime(
                    model=_empty_model_manager_payload(
                        state="failed",
                        error_code=str(error_code),
                        error_message=str(exc),
                    ),
                    preload=_preload_payload(
                        self.base_config,
                        active=False,
                        completed=True,
                        elapsed_seconds=elapsed_seconds,
                        error_code=str(error_code),
                        error_message=str(exc),
                    ),
                )
                self.logger.error(
                    "Worker-owned ASR preload failed: code=%s message=%s",
                    error_code,
                    exc,
                )
            except Exception:
                elapsed_seconds = max(0.0, time.monotonic() - started)
                self._set_model_runtime(
                    model=_empty_model_manager_payload(
                        state="failed",
                        error_code="model_preparation_failed",
                        error_message="The configured ASR model could not be prepared.",
                    ),
                    preload=_preload_payload(
                        self.base_config,
                        active=False,
                        completed=True,
                        elapsed_seconds=elapsed_seconds,
                        error_code="model_preparation_failed",
                        error_message="The configured ASR model could not be prepared.",
                    ),
                )
                self.logger.exception("Worker-owned ASR preload failed unexpectedly")
            prepared_snapshot = self.model_runtime_snapshot()
            if (
                prepared_snapshot is not None
                and self.base_config.asr_preflight_strict
                and prepared_snapshot["preload"].get("last_error_code")
            ):
                raise RuntimeError("Strict worker model preload did not complete successfully.")
            return prepared_snapshot

    def _set_model_runtime(
        self,
        *,
        model: dict[str, Any],
        preload: dict[str, Any] | None = None,
    ) -> None:
        with self._lifecycle_lock:
            previous_preload = (
                None if self._model_runtime is None else self._model_runtime.get("preload")
            )
            self._model_runtime = {
                "model": copy.deepcopy(model),
                "preload": copy.deepcopy(preload or previous_preload),
            }

    def _update_model_manager_snapshot(self, model: dict[str, Any] | None) -> None:
        if model is None:
            return
        with self._lifecycle_lock:
            preload = (
                _preload_payload(
                    self.base_config,
                    active=False,
                    completed=False,
                    elapsed_seconds=None,
                )
                if self._model_runtime is None
                else copy.deepcopy(self._model_runtime["preload"])
            )
            self._model_runtime = {"model": copy.deepcopy(model), "preload": preload}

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

        self.prepare_runtime()
        self._maybe_mark_stale_jobs(force=True)
        self.logger.info(
            "Worker started: id=%s db=%s poll_interval=%.2fs",
            self.worker_config.worker_id,
            self.base_config.job_db_path,
            self.worker_config.poll_interval_seconds,
        )

        try:
            while not self._stop_event.is_set():
                processed = self.run_once()

                if self.worker_config.once:
                    break

                if not processed:
                    self._stop_event.wait(max(0.1, self.worker_config.poll_interval_seconds))
        finally:
            self._close_process_executor()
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
        job_config: AppConfig | None = None
        transcriber: LocalTranscriber | None = None
        execution_runtime: RuntimeSettings | None = None

        try:
            with heartbeat:
                self._ensure_run_owned(job.id, run_id, heartbeat, boundary="worker_start")
                self._update_progress(
                    job.id,
                    run_id,
                    "worker",
                    f"Attempt {job.attempt_number} started by {self.worker_config.worker_id}",
                )
                self._update_progress(
                    job.id,
                    run_id,
                    "preparing",
                    "Preparing runtime configuration from saved job settings.",
                )

                self._update_progress(job.id, run_id, "validating", "Validating uploaded media path.")
                input_path = validate_input_file(job.uploaded_path)
                self._ensure_run_owned(job.id, run_id, heartbeat, boundary="input_validated")

                job_config = self._build_job_config(job, run_id)
                recovery_source = self._build_recovery_source(job, input_path)
                if self._job_was_cancelled(job.id):
                    self._finalize_cancellation(job.id, run_id)
                    return

                self._update_progress(
                    job.id,
                    run_id,
                    "processing",
                    "Running transcription pipeline...",
                )
                if self.worker_config.process_isolation:
                    execution = self._execute_isolated_pipeline(
                        job=job,
                        run_id=run_id,
                        input_path=input_path,
                        job_config=job_config,
                        recovery_source=recovery_source,
                        heartbeat=heartbeat,
                    )
                    execution_runtime = execution.runtime
                    self._update_model_manager_snapshot(execution.model_manager)
                else:
                    job_logger = setup_logger(
                        job_config.log_dir,
                        privacy_mode=job_config.privacy_mode,
                    )
                    transcriber_kwargs = {
                        "event_callback": lambda stage, message: self._record_pipeline_event(
                            job.id,
                            run_id,
                            stage,
                            message,
                            heartbeat,
                        ),
                        "plan_callback": lambda plan: self._persist_execution_plan(
                            job.id,
                            run_id,
                            plan,
                            heartbeat,
                        ),
                        "execution_id": run_id,
                    }
                    if self._transcriber_accepts("job_id"):
                        transcriber_kwargs["job_id"] = job.id
                    if self._transcriber_accepts("cancellation_check"):
                        transcriber_kwargs["cancellation_check"] = (
                            lambda: self._job_was_cancelled(job.id)
                        )
                    if self._transcriber_accepts("ownership_check"):
                        transcriber_kwargs["ownership_check"] = lambda: self._run_is_owned(
                            job.id,
                            run_id,
                            heartbeat,
                        )
                    if recovery_source is not None and self._transcriber_accepts(
                        "recovery_source"
                    ):
                        transcriber_kwargs["recovery_source"] = recovery_source
                    if recovery_source is not None and self._transcriber_accepts(
                        "recovery_callback"
                    ):
                        transcriber_kwargs["recovery_callback"] = (
                            lambda report: self._record_recovery_outcome(
                                job.id,
                                run_id,
                                report,
                                heartbeat,
                            )
                        )
                    transcriber = LocalTranscriber(
                        job_config,
                        job_logger,
                        **transcriber_kwargs,
                    )
                    result, saved = transcriber.transcribe_file(input_path)
                    transcriber_runtime = getattr(transcriber, "runtime", None)
                    telemetry = result.pipeline_telemetry
                    execution = TranscriptionExecutionOutput(
                        result_payload=result.to_dict(),
                        exported_files={kind: Path(path) for kind, path in saved.items()},
                        profile_name=result.profile_name,
                        detected_language=result.detected_language,
                        device=result.device,
                        settings=result.settings,
                        execution_time=(
                            telemetry.processing_seconds
                            if telemetry is not None
                            else round(time.perf_counter() - started, 4)
                        ),
                        chunks_processed=(
                            telemetry.chunk_count if telemetry is not None else None
                        ),
                        runtime=transcriber_runtime,
                        model_manager=model_manager_snapshot().to_dict(),
                    )
                    execution_runtime = transcriber_runtime
                    self._update_model_manager_snapshot(execution.model_manager)
                self._ensure_run_owned(job.id, run_id, heartbeat, boundary="pipeline_returned")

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
                self._ensure_run_owned(
                    job.id,
                    run_id,
                    heartbeat,
                    boundary="before_result_publication",
                )
                published = self.artifact_store.publish_transcription_records(
                    job.id,
                    result_payload=execution.result_payload,
                    exported_files=execution.exported_files,
                    run_id=run_id,
                )
                self._ensure_run_owned(
                    job.id,
                    run_id,
                    heartbeat,
                    boundary="after_result_publication",
                )
                export_records = dict(published.exports)
                segmentation_payload = execution.settings.get("segmentation_report")
                repair_payload = execution.settings.get("repair_report")
                if "segmentation_report" not in export_records and isinstance(segmentation_payload, dict):
                    self._ensure_run_owned(
                        job.id,
                        run_id,
                        heartbeat,
                        boundary="before_segmentation_report_publication",
                    )
                    export_records["segmentation_report"] = self.artifact_store.save_json(
                        job.id,
                        kind="segmentation_report",
                        payload=segmentation_payload,
                        filename="segmentation_report.json",
                        run_id=run_id,
                        overwrite=True,
                    )
                if "repair_report" not in export_records and isinstance(repair_payload, dict):
                    self._ensure_run_owned(
                        job.id,
                        run_id,
                        heartbeat,
                        boundary="before_repair_report_publication",
                    )
                    export_records["repair_report"] = self.artifact_store.save_json(
                        job.id,
                        kind="repair_report",
                        payload=repair_payload,
                        filename="repair_report.json",
                        run_id=run_id,
                        overwrite=True,
                    )
                self._ensure_run_owned(job.id, run_id, heartbeat, boundary="before_complete_run")
                completed = self.repository.complete_run(
                    job.id,
                    run_id,
                    worker_id=self.worker_config.worker_id,
                    result_record=published.result,
                    export_records=export_records,
                    segment_count=published.segment_count,
                    profile=execution.profile_name,
                    language=execution.detected_language,
                    device=execution.device,
                    engine=execution.settings.get("engine", job_config.engine or "profile"),
                    settings=execution.settings,
                    execution_time=execution.execution_time,
                    chunks_processed=execution.chunks_processed,
                )
                if completed.active_run_id != run_id or completed.status != "completed":
                    raise PipelineOwnershipLostError(
                        f"Run completion was not committed for owned run {run_id}."
                    )
                self.logger.info(
                    "Job completed: id=%s run_id=%s execution_time=%.2fs",
                    job.id,
                    run_id,
                    execution.execution_time or 0.0,
                )

        except ProcessTerminationError as exc:
            self.logger.critical(
                "ML process termination was not confirmed; leaving run leased for safe "
                "expiry: id=%s run_id=%s pid=%s",
                job.id,
                run_id,
                exc.process_id,
            )
            raise
        except ProcessExecutionAborted as exc:
            self._handle_isolated_abort(job, run_id, heartbeat, exc.reason)
        except PipelineOwnershipLostError as exc:
            self.logger.warning(
                "Fenced worker abandoned revoked run: id=%s run_id=%s reason=%s",
                job.id,
                run_id,
                exc,
            )
        except PipelineCancelledError:
            if self._run_is_owned(job.id, run_id, heartbeat) and self._job_was_cancelled(job.id):
                self._finalize_cancellation(job.id, run_id)
            else:
                self.logger.warning(
                    "Pipeline cancellation observed after ownership loss: id=%s run_id=%s",
                    job.id,
                    run_id,
                )
        except Exception as exc:
            if not self._run_is_owned(job.id, run_id, heartbeat):
                self.logger.warning(
                    "Worker exception ignored after ownership loss: id=%s run_id=%s error=%s",
                    job.id,
                    run_id,
                    exc,
                )
                return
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
            if isinstance(exc, RemotePipelineError) and exc.remote_traceback:
                self.logger.debug(
                    "Isolated pipeline traceback: id=%s run_id=%s\n%s",
                    job.id,
                    run_id,
                    exc.remote_traceback,
                )
            if self._handle_resource_failure(
                job,
                run_id,
                exc,
                job_config=job_config,
                runtime=(
                    execution_runtime
                    if execution_runtime is not None
                    else None
                    if transcriber is None
                    else getattr(transcriber, "runtime", None)
                ),
            ):
                return
            failed = self.repository.fail_run(
                job.id,
                run_id,
                worker_id=self.worker_config.worker_id,
                error_code=failure_code(exc),
                error_message=public_failure_message(exc),
            )
            if failed is None:
                self.logger.warning(
                    "Run failure was fenced out: id=%s run_id=%s",
                    job.id,
                    run_id,
                )
        finally:
            if transcriber is not None:
                close_transcriber = getattr(transcriber, "close", None)
                if callable(close_transcriber):
                    close_transcriber()
            release_torch_memory(self.logger, reason="worker_job_finished")

    def _execute_isolated_pipeline(
        self,
        *,
        job: WebJob,
        run_id: str,
        input_path: Path,
        job_config: AppConfig,
        recovery_source: RecoverySource | None,
        heartbeat: _RunHeartbeat,
    ) -> TranscriptionExecutionOutput:
        executor = self._get_process_executor()
        request = ProcessExecutionRequest(
            config=job_config,
            input_path=input_path,
            job_id=job.id,
            run_id=run_id,
            recovery_source=recovery_source,
            result_path=process_result_path(job_config),
        )
        try:
            return executor.execute(
                request,
                event_callback=lambda stage, message: self._record_pipeline_event(
                    job.id,
                    run_id,
                    stage,
                    message,
                    heartbeat,
                ),
                plan_callback=lambda payload: self._persist_execution_plan_payload(
                    job.id,
                    run_id,
                    payload,
                    heartbeat,
                ),
                recovery_callback=lambda payload: self._record_recovery_payload(
                    job.id,
                    run_id,
                    payload,
                    heartbeat,
                ),
                abort_check=lambda: self._isolated_abort_reason(job.id, run_id, heartbeat),
            )
        except BaseException:
            if not executor.process_alive:
                self._update_model_manager_snapshot(
                    _empty_model_manager_payload(state="empty")
                )
            raise

    def _get_process_executor(self) -> ProcessTranscriptionExecutor:
        with self._lifecycle_lock:
            if self._process_executor is None:
                self._process_executor = ProcessTranscriptionExecutor(
                    poll_interval_seconds=self.worker_config.process_poll_interval_seconds,
                    cancellation_grace_seconds=self.worker_config.cancellation_grace_seconds,
                    terminate_timeout_seconds=self.worker_config.terminate_timeout_seconds,
                    logger=self.logger,
                )
            return self._process_executor

    def _close_process_executor(self) -> None:
        with self._lifecycle_lock:
            executor = self._process_executor
        if executor is not None:
            executor.close()

    def _isolated_abort_reason(
        self,
        job_id: str,
        run_id: str,
        heartbeat: _RunHeartbeat,
    ) -> ExecutionAbortReason | None:
        if heartbeat.ownership_lost:
            return ExecutionAbortReason.OWNERSHIP_LOST
        try:
            current = self.repository.get(job_id)
        except Exception:
            self.logger.exception("Failed to inspect active run state: job_id=%s", job_id)
            return (
                ExecutionAbortReason.WORKER_SHUTDOWN
                if self._stop_event.is_set()
                else None
            )

        if (
            current is None
            or current.active_run_id != run_id
            or current.worker_id != self.worker_config.worker_id
        ):
            return ExecutionAbortReason.OWNERSHIP_LOST
        if current.status in {"cancelling", "cancelled", "pending_deletion"}:
            return ExecutionAbortReason.USER_CANCELLED
        if self._stop_event.is_set():
            return ExecutionAbortReason.WORKER_SHUTDOWN
        if current.status != "running":
            return ExecutionAbortReason.OWNERSHIP_LOST
        return None

    def _handle_isolated_abort(
        self,
        job: WebJob,
        run_id: str,
        heartbeat: _RunHeartbeat,
        reason: ExecutionAbortReason,
    ) -> None:
        if reason == ExecutionAbortReason.USER_CANCELLED:
            if self._run_is_owned(job.id, run_id, heartbeat):
                self._finalize_cancellation(job.id, run_id)
            else:
                self.logger.warning(
                    "Cancellation was fenced out: id=%s run_id=%s",
                    job.id,
                    run_id,
                )
            return
        if reason == ExecutionAbortReason.OWNERSHIP_LOST:
            self.logger.warning(
                "Stopped isolated pipeline after ownership loss: id=%s run_id=%s",
                job.id,
                run_id,
            )
            return

        interrupted = self.repository.interrupt_run_for_shutdown(
            job.id,
            run_id,
            worker_id=self.worker_config.worker_id,
            max_recovery_attempts=(
                self.worker_config.max_recovery_attempts
                if self.worker_config.auto_recovery_enabled
                else 0
            ),
        )
        if interrupted is None:
            self.logger.warning(
                "Worker shutdown transition was fenced out: id=%s run_id=%s",
                job.id,
                run_id,
            )
        elif interrupted.status == "queued":
            self.logger.info(
                "Queued checkpoint recovery after worker shutdown: id=%s source_run=%s "
                "recovery_run=%s",
                job.id,
                run_id,
                interrupted.active_run_id,
            )
        else:
            self.logger.info(
                "Stopped run during worker shutdown: id=%s run_id=%s status=%s",
                job.id,
                run_id,
                interrupted.status,
            )

    def _persist_execution_plan_payload(
        self,
        job_id: str,
        run_id: str,
        payload: dict[str, Any],
        heartbeat: _RunHeartbeat,
    ) -> None:
        plan = execution_plan_from_dict(payload, verify_hash=True)
        self._persist_execution_plan(job_id, run_id, plan, heartbeat)

    def _record_recovery_payload(
        self,
        job_id: str,
        run_id: str,
        payload: dict[str, Any],
        heartbeat: _RunHeartbeat,
    ) -> None:
        report = RecoveryReport(
            source_run_id=str(payload["source_run_id"]),
            reused_chunks=int(payload["reused_chunks"]),
            reused_audio_seconds=float(payload["reused_audio_seconds"]),
            resumed_from_chunk=(
                None
                if payload.get("resumed_from_chunk") is None
                else int(payload["resumed_from_chunk"])
            ),
            fresh_start_reason=(
                None
                if payload.get("fresh_start_reason") is None
                else str(payload["fresh_start_reason"])
            ),
        )
        self._record_recovery_outcome(job_id, run_id, report, heartbeat)

    def _handle_resource_failure(
        self,
        job: WebJob,
        run_id: str,
        exc: BaseException,
        *,
        job_config: AppConfig | None,
        runtime: RuntimeSettings | None,
    ) -> bool:
        """Queue one strictly safer run only for a confirmed CUDA OOM."""

        classified = classify_asr_failure(exc)
        if (
            classified is None
            or not classified.resource_fallback_eligible
            or job_config is None
            or runtime is None
            or not job_config.resource_aware_runtime
        ):
            return False

        # Drop all native references before measuring free VRAM and before a
        # later attempt constructs a different model. This is deliberately
        # process-wide because the local worker executes one heavy job at once.
        clear_model_cache(self.logger)
        release_torch_memory(self.logger, reason="confirmed_cuda_oom")
        hardware = detect_runtime_resources(self.logger)
        decision = ResourceAdmissionPolicy.from_config(job_config).next_fallback(
            runtime,
            hardware=hardware,
            config=job_config,
        )
        error_code = failure_code(classified)
        resource_code = str(getattr(classified, "resource_code", error_code))
        error_message = public_failure_message(classified)
        if decision is None:
            failed = self.repository.fail_run(
                job.id,
                run_id,
                worker_id=self.worker_config.worker_id,
                error_code=error_code,
                error_message=(
                    f"{error_message} No safer automatic runtime is permitted by the "
                    "current explicit configuration."
                ),
            )
            if failed is None:
                self.logger.warning(
                    "Resource failure was fenced out: id=%s run_id=%s",
                    job.id,
                    run_id,
                )
            return True

        evidence = decision.evidence() | {
            "failure_code": error_code,
            "resource_code": resource_code,
            "source_run_id": run_id,
        }
        outcome = self.repository.fail_run_and_queue_resource_fallback(
            job.id,
            run_id,
            worker_id=self.worker_config.worker_id,
            error_code=error_code,
            error_message=error_message,
            fallback_reason=resource_code,
            runtime_overrides=decision.runtime_overrides(),
            resource_evidence=evidence,
            max_fallback_attempts=job_config.resource_fallback_max_attempts,
        )
        if outcome is None:
            self.logger.warning(
                "Resource fallback was fenced out: id=%s run_id=%s",
                job.id,
                run_id,
            )
        elif outcome.queued:
            self.logger.warning(
                "Queued bounded resource fallback: id=%s previous_run=%s "
                "fallback_run=%s step=%d runtime=%s",
                job.id,
                run_id,
                outcome.fallback_run_id,
                outcome.fallback_step,
                decision.runtime_overrides(),
            )
        else:
            self.logger.error(
                "Resource fallback limit exhausted: id=%s run_id=%s attempted_step=%d",
                job.id,
                run_id,
                outcome.fallback_step,
            )
        return True

    def _persist_execution_plan(
        self,
        job_id: str,
        run_id: str,
        plan: ResolvedExecutionPlan,
        heartbeat: _RunHeartbeat,
    ) -> None:
        """Atomically publish and bind the immutable plan before model loading."""

        self._ensure_run_owned(job_id, run_id, heartbeat, boundary="before_execution_plan")
        record = self.artifact_store.save_json(
            job_id,
            kind="execution_plan",
            payload=execution_plan_to_dict(plan),
            filename="execution_plan.json",
            run_id=run_id,
            overwrite=False,
        )
        self._ensure_run_owned(job_id, run_id, heartbeat, boundary="after_execution_plan")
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

    @staticmethod
    def _transcriber_accepts(parameter_name: str) -> bool:
        parameters = inspect.signature(LocalTranscriber).parameters
        return parameter_name in parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )

    def _run_is_owned(
        self,
        job_id: str,
        run_id: str,
        heartbeat: _RunHeartbeat,
    ) -> bool:
        if heartbeat.ownership_lost:
            return False
        try:
            return self.repository.run_is_owned(
                job_id,
                run_id,
                worker_id=self.worker_config.worker_id,
            )
        except Exception:
            self.logger.exception(
                "Could not prove run ownership: job_id=%s run_id=%s",
                job_id,
                run_id,
            )
            return False

    def _ensure_run_owned(
        self,
        job_id: str,
        run_id: str,
        heartbeat: _RunHeartbeat,
        *,
        boundary: str,
    ) -> None:
        if not self._run_is_owned(job_id, run_id, heartbeat):
            raise PipelineOwnershipLostError(
                f"Worker lost ownership of run {run_id} at {boundary}."
            )

    def _record_recovery_outcome(
        self,
        job_id: str,
        run_id: str,
        report: RecoveryReport,
        heartbeat: _RunHeartbeat,
    ) -> None:
        self._ensure_run_owned(job_id, run_id, heartbeat, boundary="before_recovery_outcome")
        recorded = self.repository.record_recovery_outcome(
            job_id,
            run_id,
            worker_id=self.worker_config.worker_id,
            reused_chunks=report.reused_chunks,
            reused_audio_seconds=report.reused_audio_seconds,
            resumed_from_chunk=report.resumed_from_chunk,
            fresh_start_reason=report.fresh_start_reason,
        )
        if not recorded:
            raise PipelineOwnershipLostError(
                f"Recovery outcome was fenced out for run {run_id}."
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
            raise PipelineOwnershipLostError(f"Worker lost ownership of run {run_id}")

    def _record_pipeline_event(
        self,
        job_id: str,
        run_id: str,
        stage: str,
        message: str,
        heartbeat: _RunHeartbeat,
    ) -> None:
        """Persist one pipeline event while renewing the active run lease."""

        try:
            if self._job_was_cancelled(job_id):
                return
            self._ensure_run_owned(job_id, run_id, heartbeat, boundary=f"event:{stage}")
            self._update_progress(job_id, run_id, stage, message)
        except PipelineOwnershipLostError:
            raise
        except Exception:
            self.logger.exception(
                "Failed to record pipeline event: job_id=%s run_id=%s stage=%s",
                job_id,
                run_id,
                stage,
            )

    def _build_job_config(self, job: WebJob, run_id: str) -> AppConfig:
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
        if job.active_run is not None:
            # Runtime fallback values are server-authored run state, not new
            # user overrides. Merge them last while preserving the original
            # explicit_overrides tuple used by admission policy.
            overrides.update(job.active_run.runtime_overrides)

        converted = self._convert_config_overrides(overrides)
        config = replace(self.base_config, **converted) if converted else self.base_config
        run_directory = self.artifact_store.run_directory(job.id, run_id)
        config = replace(
            config,
            output_dir=run_directory / "workspace",
            temp_dir=run_directory / "temp",
            log_dir=run_directory / "logs",
        )
        config.validate()
        return config

    def _build_recovery_source(
        self,
        job: WebJob,
        input_path: Path,
    ) -> RecoverySource | None:
        active_run = job.active_run
        if active_run is None or not active_run.resume_from_run_id:
            return None

        source_run_id = active_run.resume_from_run_id
        source_run = next(
            (candidate for candidate in self.repository.list_runs(job.id) if candidate.id == source_run_id),
            None,
        )
        source_directory = self.artifact_store.run_directory(
            job.id,
            source_run_id,
            create=False,
        )
        pipeline_directory = source_directory / "workspace" / output_directory_name(input_path)
        return RecoverySource(
            job_id=job.id,
            run_id=source_run_id,
            manifest_path=pipeline_directory / "manifest.json",
            checkpoints_dir=pipeline_directory / "checkpoints",
            interrupted_at_utc="" if source_run is None else (source_run.finished_at or ""),
            interrupted_status="" if source_run is None else source_run.status,
            interruption_error_code=None if source_run is None else source_run.error_code,
        )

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
        if self.worker_config.auto_recovery_enabled:
            recover = getattr(self.repository, "recover_stale_running", None)
            if callable(recover):
                try:
                    outcome = recover(
                        older_than_seconds=self.worker_config.stale_job_timeout_seconds,
                        max_recovery_attempts=self.worker_config.max_recovery_attempts,
                    )
                except Exception:
                    self.logger.exception("Failed to recover stale jobs")
                    return

                if outcome.interrupted_runs:
                    self.logger.warning(
                        "Recovered stale runs: interrupted=%d queued=%d cancelled=%d exhausted=%d",
                        outcome.interrupted_runs,
                        outcome.recovery_attempts_created,
                        outcome.cancelled_runs,
                        outcome.exhausted_jobs,
                    )
                return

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
        worker_config=WorkerConfig.from_app_config(
            config,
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
