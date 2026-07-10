from __future__ import annotations

import logging
import signal
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from app.core.config import AppConfig
from app.core.pipeline import LocalTranscriber
from app.core.resource_manager import release_torch_memory
from app.media.file_utils import validate_input_file
from app.storage.artifact_store import ArtifactStore
from app.storage.repository import JobRepository, SQLiteJobRepository, WebJob
from app.ui.logger import setup_logger


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Runtime settings for the local SQLite polling worker."""

    worker_id: str = "local-worker"
    poll_interval_seconds: float = 2.0
    stale_job_timeout_seconds: int = 6 * 60 * 60
    once: bool = False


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
        self._stop_requested = False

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

        self._stop_requested = True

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

        self._mark_stale_jobs_if_supported()
        self.logger.info(
            "Worker started: id=%s db=%s poll_interval=%.2fs",
            self.worker_config.worker_id,
            self.base_config.job_db_path,
            self.worker_config.poll_interval_seconds,
        )

        while not self._stop_requested:
            processed = self.run_once()

            if self.worker_config.once:
                break

            if not processed:
                time.sleep(max(0.1, self.worker_config.poll_interval_seconds))

        self.logger.info("Worker stopped: id=%s", self.worker_config.worker_id)

    def run_once(self) -> bool:
        """Claim and process a single queued job.

        Returns True when a job was claimed, even if the job failed internally.
        Returns False when the queue was empty.
        """

        job = self._claim_next_job()
        if job is None:
            return False

        self._process_claimed_job(job)
        return True

    def _claim_next_job(self) -> WebJob | None:
        try:
            return self.repository.claim_next_queued(worker_id=self.worker_config.worker_id)
        except Exception:
            self.logger.exception("Failed to claim queued job")
            time.sleep(max(0.1, self.worker_config.poll_interval_seconds))
            return None

    def _process_claimed_job(self, job: WebJob) -> None:
        started = time.perf_counter()
        self.logger.info("Processing job: id=%s file=%s", job.id, job.original_filename)

        try:
            self.repository.update(
                job.id,
                status="processing",
                progress_message="Worker claimed job. Preparing runtime...",
                error=None,
            )
            self.repository.add_event(job.id, "worker", f"Started by {self.worker_config.worker_id}")
            self.repository.add_event(
                job.id,
                "preparing",
                "Preparing runtime configuration from saved job settings.",
            )

            job_config = self._build_job_config(job)
            job_logger = setup_logger(job_config.log_dir, privacy_mode=job_config.privacy_mode)
            transcriber = LocalTranscriber(
                job_config,
                job_logger,
                event_callback=lambda stage, message: self._record_pipeline_event(job.id, stage, message),
            )

            if self._job_was_cancelled(job.id):
                self.repository.add_event(job.id, "cancelled", "Worker skipped job after user cancellation.")
                return

            self.repository.add_event(job.id, "validating", "Validating uploaded media path.")
            input_path = validate_input_file(job.uploaded_path)

            if self._job_was_cancelled(job.id):
                self.repository.add_event(
                    job.id,
                    "cancelled",
                    "Worker stopped before transcription pipeline after user cancellation.",
                )
                return

            self.repository.update(
                job.id,
                progress_message="Running transcription pipeline...",
            )
            self.repository.add_event(
                job.id,
                "processing",
                "Worker handed off to the transcription pipeline.",
            )

            result, saved = transcriber.transcribe_file(input_path)

            if self._job_was_cancelled(job.id):
                self.repository.add_event(
                    job.id,
                    "cancelled",
                    "Worker finished current safe section and preserved cancelled status.",
                )
                self.logger.info("Job cancelled after pipeline returned: id=%s", job.id)
                return

            self.repository.add_event(job.id, "exporting", "Saving transcript results and export metadata.")

            telemetry = result.pipeline_telemetry
            execution_time = (
                telemetry.processing_seconds
                if telemetry is not None
                else round(time.perf_counter() - started, 4)
            )
            chunks_processed = telemetry.chunk_count if telemetry is not None else None

            result_payload = result.to_dict()
            result_metadata, artifact_files = self.artifact_store.publish_transcription(
                job.id,
                result_payload=result_payload,
                exported_files=saved,
            )

            self.repository.update(
                job.id,
                status="completed",
                progress_message="Completed",
                result=result_metadata,
                files=artifact_files,
                profile=result.profile_name,
                language=result.detected_language,
                device=result.device,
                engine=result.settings.get("engine", job_config.engine or "profile"),
                settings=result.settings,
                error=None,
            )
            self.repository.add_metrics(
                job.id,
                execution_time=execution_time,
                chunks_processed=chunks_processed,
            )
            self.repository.add_event(job.id, "completed", "Completed")
            self.logger.info("Job completed: id=%s execution_time=%.2fs", job.id, execution_time or 0.0)

        except Exception as exc:
            if self._job_was_cancelled(job.id):
                self.logger.info("Job raised after cancellation; preserving cancelled status: id=%s", job.id)
                self.repository.add_event(job.id, "cancelled", "Pipeline stopped after user cancellation.")
                return

            tb = traceback.format_exc()
            self.logger.error("Job failed: id=%s error=%s", job.id, exc)
            self.logger.debug("Job traceback: id=%s\n%s", job.id, tb)

            self.repository.update(
                job.id,
                status="failed",
                progress_message="Failed",
                error=str(exc),
            )
            self.repository.add_event(job.id, "failed", str(exc))
            self.repository.add_event(job.id, "traceback", tb)
        finally:
            release_torch_memory(self.logger, reason="worker_job_finished")

    def _job_was_cancelled(self, job_id: str) -> bool:
        try:
            current = self.repository.get(job_id)
        except Exception:
            self.logger.exception("Failed to read cancellation state: job_id=%s", job_id)
            return False

        return current is not None and current.status in {"cancelled", "pending_deletion"}

    def _record_pipeline_event(self, job_id: str, stage: str, message: str) -> None:
        """Persist pipeline-level telemetry and keep the job headline fresh.

        The compact frontend reads raw events for the activity monitor, while
        ``progress_message`` powers the small status card at the top of the page.
        Failures in telemetry must never interrupt the transcription pipeline.
        """

        try:
            if self._job_was_cancelled(job_id):
                return

            self.repository.add_event(job_id, stage, message)

            if stage in {
                "preparing",
                "probe",
                "runtime",
                "model",
                "audio",
                "vad",
                "chunking",
                "transcribing",
                "progress",
                "postprocess",
                "retry",
                "speed_governor",
                "context_guard",
                "silence_drop",
                "diarization",
                "alignment",
                "summary",
                "finalizing",
                "exporting",
                "completed",
            }:
                self.repository.update(job_id, progress_message=message)
        except Exception:
            self.logger.exception("Failed to record pipeline event: job_id=%s stage=%s", job_id, stage)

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
    worker_id: str = "local-worker",
    poll_interval_seconds: float = 2.0,
    stale_job_timeout_seconds: int = 6 * 60 * 60,
    once: bool = False,
) -> None:
    """Convenience entry point used by CLI."""

    worker = LocalTranscriptionWorker.from_config(
        config,
        worker_config=WorkerConfig(
            worker_id=worker_id,
            poll_interval_seconds=poll_interval_seconds,
            stale_job_timeout_seconds=stale_job_timeout_seconds,
            once=once,
        ),
    )
    worker.install_signal_handlers()
    worker.run_forever()
