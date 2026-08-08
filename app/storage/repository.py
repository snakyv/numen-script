from __future__ import annotations

import builtins
import hashlib
import mimetypes
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.storage.artifact_store import ArtifactRecord, ArtifactStore, ArtifactStoreError
from app.storage.database import create_sqlite_engine, upgrade_database
from app.storage.job_lifecycle import JobStatus, normalize_job_status, require_transition
from app.storage.models import ArtifactRow, JobEventRow, JobMetricRow, JobRow, JobRunRow


def utc_datetime() -> datetime:
    """Return a timezone-aware UTC datetime."""

    return datetime.now(UTC)


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp for API and UI payloads."""

    return utc_datetime().isoformat()


def _parse_datetime(value: str | datetime | None) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if not value:
        return utc_datetime()
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return utc_datetime()
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _format_datetime(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


_MAX_EVENT_MESSAGE_CHARS = 16_384
_MAX_ERROR_MESSAGE_CHARS = 16_384


def _bounded_text(value: object, *, limit: int) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 14)] + "...[truncated]"


def _new_identifier() -> str:
    return uuid.uuid4().hex


def _artifact_identifier(job_id: str, run_id: str, kind: str) -> str:
    raw = f"{job_id}:{run_id}:{kind}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class StoredArtifact:
    """Artifact metadata exposed by the repository without filesystem access."""

    id: str
    job_id: str
    run_id: str
    kind: str
    relative_path: str
    media_type: str
    size_bytes: int | None
    sha256: str | None
    schema_version: int
    created_at: str


@dataclass(frozen=True, slots=True)
class JobRun:
    """One immutable execution attempt belonging to a user-visible job."""

    id: str
    job_id: str
    attempt_number: int
    status: str
    worker_id: str | None
    created_at: str
    claimed_at: str | None
    started_at: str | None
    finished_at: str | None
    heartbeat_at: str | None
    lease_expires_at: str | None
    progress_stage: str
    progress_percent: int | None
    progress_message: str
    error_code: str | None
    error_message: str | None
    plan_version: str | None = None
    planner_version: str | None = None
    plan_hash: str | None = None
    input_fingerprint: str | None = None
    execution_plan_artifact_id: str | None = None
    resume_from_run_id: str | None = None
    recovery_reason: str | None = None
    reused_chunks: int = 0
    reused_audio_seconds: float = 0.0
    resumed_from_chunk: int | None = None
    fresh_start_reason: str | None = None
    fallback_from_run_id: str | None = None
    fallback_reason: str | None = None
    fallback_step: int | None = None
    runtime_overrides: dict[str, Any] = field(default_factory=dict)
    resource_evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RecoverySweepResult:
    """Outcome of one atomic stale-lease recovery scan."""

    interrupted_runs: int = 0
    recovery_attempts_created: int = 0
    cancelled_runs: int = 0
    exhausted_jobs: int = 0


@dataclass(slots=True)
class WebJob:
    """Persistence-neutral job view consumed by the current web and worker layers."""

    id: str
    status: str
    original_filename: str
    uploaded_path: str
    created_at: str
    updated_at: str
    profile: str = "balanced"
    language: str = "auto"
    device: str = "auto"
    engine: str = "profile"
    progress_message: str = "Queued"
    error: str | None = None
    result: dict[str, Any] | None = None
    files: dict[str, str] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    active_run_id: str | None = None
    attempt_number: int = 1
    worker_id: str | None = None
    heartbeat_at: str | None = None
    lease_expires_at: str | None = None
    artifacts: builtins.list[StoredArtifact] = field(default_factory=list)
    active_run: JobRun | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResourceFallbackResult:
    """Atomic result of failing an owned run and optionally queuing a fallback."""

    job: WebJob
    queued: bool
    previous_run_id: str
    fallback_run_id: str | None
    fallback_step: int


@dataclass(frozen=True, slots=True)
class JobEvent:
    id: int | None
    job_id: str
    run_id: str | None
    stage: str
    message: str
    timestamp: str


@dataclass(frozen=True, slots=True)
class JobMetrics:
    id: int | None
    job_id: str
    run_id: str | None = None
    execution_time: float | None = None
    chunks_processed: int | None = None
    created_at: str = field(default_factory=utc_now)


class JobRepository(ABC):
    """Persistence boundary for durable local transcription jobs."""

    @abstractmethod
    def create(self, job: WebJob) -> WebJob: ...

    @abstractmethod
    def upsert(self, job: WebJob) -> WebJob: ...

    @abstractmethod
    def get(self, job_id: str) -> WebJob | None: ...

    @abstractmethod
    def update(self, job_id: str, **fields: Any) -> WebJob | None: ...

    @abstractmethod
    def list(self, limit: int = 100) -> builtins.list[WebJob]: ...

    @abstractmethod
    def delete(self, job_id: str) -> bool: ...

    @abstractmethod
    def list_pending_deletion(
        self,
        *,
        older_than_seconds: float = 0.0,
        limit: int = 50,
    ) -> builtins.list[WebJob]: ...

    @abstractmethod
    def purge_job_row(self, job_id: str) -> bool: ...

    @abstractmethod
    def cancel_job(self, job_id: str) -> WebJob | None: ...

    @abstractmethod
    def retry_job(self, job_id: str, new_job_id: str | None = None) -> WebJob | None: ...

    @abstractmethod
    def add_event(self, job_id: str, stage: str, message: str) -> JobEvent: ...

    @abstractmethod
    def add_metrics(
        self,
        job_id: str,
        *,
        execution_time: float | None = None,
        chunks_processed: int | None = None,
    ) -> JobMetrics: ...

    @abstractmethod
    def list_events(self, job_id: str, limit: int = 100) -> builtins.list[JobEvent]: ...

    @abstractmethod
    def list_runs(self, job_id: str) -> builtins.list[JobRun]: ...

    @abstractmethod
    def list_artifacts(self, job_id: str, run_id: str | None = None) -> builtins.list[StoredArtifact]: ...

    @abstractmethod
    def get_artifact(self, job_id: str, artifact_id: str) -> StoredArtifact | None: ...

    @abstractmethod
    def claim_next_queued(
        self,
        *,
        worker_id: str = "local",
        lease_seconds: int = 120,
    ) -> WebJob | None: ...

    @abstractmethod
    def heartbeat_run(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        lease_seconds: int,
    ) -> bool: ...

    @abstractmethod
    def run_is_owned(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
    ) -> bool: ...

    @abstractmethod
    def update_progress(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        stage: str,
        message: str,
        progress_percent: int | None = None,
        lease_seconds: int = 120,
    ) -> bool: ...

    @abstractmethod
    def complete_run(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        result_record: ArtifactRecord,
        export_records: dict[str, ArtifactRecord],
        segment_count: int,
        profile: str,
        language: str,
        device: str,
        engine: str,
        settings: dict[str, Any],
        execution_time: float | None,
        chunks_processed: int | None,
    ) -> WebJob: ...

    @abstractmethod
    def fail_run(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        error_code: str,
        error_message: str,
    ) -> WebJob | None: ...

    @abstractmethod
    def fail_run_and_queue_resource_fallback(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        error_code: str,
        error_message: str,
        fallback_reason: str,
        runtime_overrides: dict[str, Any],
        resource_evidence: dict[str, Any],
        max_fallback_attempts: int,
    ) -> ResourceFallbackResult | None: ...

    @abstractmethod
    def interrupt_run_for_shutdown(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        max_recovery_attempts: int,
    ) -> WebJob | None: ...

    @abstractmethod
    def finalize_cancellation(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
    ) -> WebJob | None: ...

    @abstractmethod
    def register_artifact(
        self,
        job_id: str,
        *,
        record: ArtifactRecord,
        run_id: str | None = None,
    ) -> StoredArtifact: ...

    @abstractmethod
    def attach_execution_plan(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        record: ArtifactRecord,
        plan_version: str,
        planner_version: str,
        plan_hash: str,
        input_fingerprint: str,
    ) -> StoredArtifact: ...

    @abstractmethod
    def record_recovery_outcome(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        reused_chunks: int,
        reused_audio_seconds: float,
        resumed_from_chunk: int | None,
        fresh_start_reason: str | None,
    ) -> bool: ...

    @abstractmethod
    def recover_stale_running(
        self,
        *,
        older_than_seconds: int,
        max_recovery_attempts: int,
    ) -> RecoverySweepResult: ...

    @abstractmethod
    def mark_stale_running_as_failed(self, *, older_than_seconds: int) -> int: ...


class SQLiteJobRepository(JobRepository):
    """Alembic-managed SQLite repository with durable attempt leasing."""

    def __init__(self, db_path: Path | str, *, echo: bool = False) -> None:
        self.db_path = Path(db_path).expanduser()
        self.engine: Engine = create_sqlite_engine(self.db_path, echo=echo)
        upgrade_database(self.engine, db_path=self.db_path)
        self.session_factory = sessionmaker(self.engine, expire_on_commit=False, class_=Session)

    def close(self) -> None:
        self.engine.dispose()

    def migrate_legacy_inline_results(
        self,
        artifact_store: ArtifactStore,
        *,
        batch_size: int = 25,
    ) -> int:
        """Materialize old inline results and register all safe legacy references."""

        migrated = 0
        safe_batch_size = max(1, int(batch_size))
        with self.session_factory.begin() as session:
            rows = session.scalars(
                select(JobRow)
                .where(JobRow.legacy_result.is_not(None))
                .order_by(JobRow.created_at.asc())
                .limit(safe_batch_size * 1000)
            ).all()

            for row in rows:
                if not row.active_run_id:
                    continue
                existing_result = session.scalars(
                    select(ArtifactRow).where(
                        ArtifactRow.run_id == row.active_run_id,
                        ArtifactRow.kind == "result",
                    )
                ).first()
                payload = dict(row.legacy_result or {})

                if existing_result is None:
                    if ArtifactStore.is_reference(payload):
                        record = self._record_from_metadata("result", payload)
                    else:
                        record = artifact_store.save_json(
                            row.id,
                            kind="result",
                            payload=payload,
                            filename="result.json",
                            run_id=row.active_run_id,
                        )
                    artifact = self._upsert_artifact_row(
                        session,
                        row.id,
                        row.active_run_id,
                        record,
                    )
                    row.final_result_artifact_id = artifact.id
                    row.segment_count = ArtifactStore.segment_count(payload)
                    metadata = record.to_dict()
                    metadata["segment_count"] = row.segment_count
                    row.legacy_result = metadata
                    migrated += 1

                files = dict(row.legacy_files or {})
                for kind, reference in list(files.items()):
                    if kind == "json":
                        continue
                    if not self._is_safe_job_reference(row.id, reference):
                        continue
                    existing = session.scalars(
                        select(ArtifactRow).where(
                            ArtifactRow.run_id == row.active_run_id,
                            ArtifactRow.kind == kind,
                        )
                    ).first()
                    if existing is not None:
                        continue
                    try:
                        record = artifact_store.inspect_existing(
                            row.id,
                            kind=kind,
                            reference=reference,
                        )
                    except ArtifactStoreError:
                        continue
                    self._upsert_artifact_row(session, row.id, row.active_run_id, record)

        return migrated

    def create(self, job: WebJob) -> WebJob:
        status = normalize_job_status(job.status)
        now = _parse_datetime(job.created_at)
        with self.session_factory.begin() as session:
            if session.get(JobRow, job.id) is not None:
                raise ValueError(f"Job already exists: {job.id}")

            run_id = job.active_run_id or _new_identifier()
            attempt_number = max(1, int(job.attempt_number or 1))
            row = JobRow(
                id=job.id,
                status=status.value,
                created_at=now,
                updated_at=_parse_datetime(job.updated_at),
                file_path=job.uploaded_path,
                params=self._params_from_job(job),
                original_filename=job.original_filename,
                profile=job.profile,
                language=job.language,
                device=job.device,
                engine=job.engine,
                progress_message=job.progress_message,
                error=job.error,
                settings=job.settings or {},
                legacy_result=job.result,
                legacy_files=job.files or {},
                active_run_id=run_id,
                final_result_artifact_id=None,
                segment_count=ArtifactStore.segment_count(job.result),
            )
            run = JobRunRow(
                id=run_id,
                job_id=job.id,
                attempt_number=attempt_number,
                status=status.value,
                worker_id=job.worker_id,
                created_at=now,
                claimed_at=now if status != JobStatus.QUEUED else None,
                started_at=now if status != JobStatus.QUEUED else None,
                finished_at=(
                    _parse_datetime(job.updated_at)
                    if status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
                    else None
                ),
                heartbeat_at=_parse_datetime(job.heartbeat_at) if job.heartbeat_at else None,
                lease_expires_at=(_parse_datetime(job.lease_expires_at) if job.lease_expires_at else None),
                progress_stage=status.value,
                progress_percent=None,
                progress_message=job.progress_message,
                error_code=None,
                error_message=job.error,
            )
            session.add_all([row, run])
            session.flush()
            self._sync_legacy_artifacts(session, row)
            self._add_event_row(session, row, "created", job.progress_message or "Queued")
            session.flush()
            return self._job_from_row(session, row)

    def upsert(self, job: WebJob) -> WebJob:
        existing = self.get(job.id)
        if existing is None:
            return self.create(job)
        updated = self.update(
            job.id,
            original_filename=job.original_filename,
            uploaded_path=job.uploaded_path,
            profile=job.profile,
            language=job.language,
            device=job.device,
            engine=job.engine,
            progress_message=job.progress_message,
            error=job.error,
            result=job.result,
            files=job.files,
            settings=job.settings,
        )
        if updated is None:
            raise RuntimeError(f"Job disappeared during upsert: {job.id}")
        return updated

    def get(self, job_id: str) -> WebJob | None:
        with self.session_factory() as session:
            row = session.get(JobRow, job_id)
            return self._job_from_row(session, row) if row is not None else None

    def update(self, job_id: str, **fields: Any) -> WebJob | None:
        """Compatibility update for metadata and lightweight Stage 1 mirrors."""

        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                return None

            active_run = self._active_run_row(session, row)
            if "status" in fields:
                target = require_transition(row.status, str(fields["status"]))
                row.status = target.value
                if active_run is not None:
                    require_transition(active_run.status, target)
                    active_run.status = target.value
                    active_run.progress_stage = target.value
                    if target in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
                        active_run.finished_at = utc_datetime()
                        active_run.lease_expires_at = None

            scalar_fields = {
                "original_filename",
                "profile",
                "language",
                "device",
                "engine",
                "progress_message",
                "error",
                "settings",
            }
            for key in scalar_fields:
                if key in fields:
                    setattr(row, key, fields[key])
            if "uploaded_path" in fields:
                row.file_path = str(fields["uploaded_path"])
            if "result" in fields:
                row.legacy_result = fields["result"]
                row.segment_count = ArtifactStore.segment_count(fields["result"])
            if "files" in fields:
                row.legacy_files = dict(fields["files"] or {})

            row.params = self._params_from_row(row)
            row.updated_at = utc_datetime()
            if active_run is not None and "progress_message" in fields:
                active_run.progress_message = str(fields["progress_message"])
            self._sync_legacy_artifacts(session, row)
            session.flush()
            return self._job_from_row(session, row)

    def list(self, limit: int = 100) -> builtins.list[WebJob]:
        safe_limit = max(1, int(limit))
        with self.session_factory() as session:
            rows = session.execute(
                select(
                    JobRow.id,
                    JobRow.status,
                    JobRow.original_filename,
                    JobRow.file_path,
                    JobRow.created_at,
                    JobRow.updated_at,
                    JobRow.profile,
                    JobRow.language,
                    JobRow.device,
                    JobRow.engine,
                    JobRow.progress_message,
                    JobRow.error,
                    JobRow.active_run_id,
                    JobRow.final_result_artifact_id,
                    JobRow.segment_count,
                    JobRunRow.attempt_number,
                    JobRunRow.worker_id,
                    JobRunRow.heartbeat_at,
                    JobRunRow.lease_expires_at,
                )
                .outerjoin(JobRunRow, JobRunRow.id == JobRow.active_run_id)
                .order_by(JobRow.created_at.desc())
                .limit(safe_limit)
            ).all()

        return [
            WebJob(
                id=item.id,
                status=item.status,
                original_filename=item.original_filename,
                uploaded_path=item.file_path,
                created_at=_format_datetime(item.created_at) or utc_now(),
                updated_at=_format_datetime(item.updated_at) or utc_now(),
                profile=item.profile,
                language=item.language,
                device=item.device,
                engine=item.engine,
                progress_message=item.progress_message,
                error=item.error,
                result=(
                    {"segment_count": int(item.segment_count or 0)} if item.final_result_artifact_id else None
                ),
                active_run_id=item.active_run_id,
                attempt_number=int(item.attempt_number or 1),
                worker_id=item.worker_id,
                heartbeat_at=_format_datetime(item.heartbeat_at),
                lease_expires_at=_format_datetime(item.lease_expires_at),
            )
            for item in rows
        ]

    def delete(self, job_id: str) -> bool:
        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                return False
            current = normalize_job_status(row.status)
            if current in {JobStatus.RUNNING, JobStatus.CANCELLING}:
                return False
            require_transition(current, JobStatus.PENDING_DELETION)
            row.status = JobStatus.PENDING_DELETION.value
            row.progress_message = "Pending deletion"
            row.updated_at = utc_datetime()
            self._add_event_row(session, row, "pending_deletion", "Job marked for background deletion")
            return True

    def list_pending_deletion(
        self,
        *,
        older_than_seconds: float = 0.0,
        limit: int = 50,
    ) -> builtins.list[WebJob]:
        cutoff = utc_datetime() - timedelta(seconds=max(0.0, older_than_seconds))
        with self.session_factory() as session:
            rows = session.scalars(
                select(JobRow)
                .where(
                    JobRow.status == JobStatus.PENDING_DELETION.value,
                    JobRow.updated_at <= cutoff,
                )
                .order_by(JobRow.updated_at.asc())
                .limit(max(1, int(limit)))
            ).all()
            return [self._job_from_row(session, row) for row in rows]

    def purge_job_row(self, job_id: str) -> bool:
        with self.session_factory.begin() as session:
            result = session.execute(delete(JobRow).where(JobRow.id == job_id))
            return bool(result.rowcount)

    def cancel_job(self, job_id: str) -> WebJob | None:
        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                return None
            run = self._active_run_row(session, row)
            current = normalize_job_status(row.status)

            if current == JobStatus.QUEUED:
                require_transition(current, JobStatus.CANCELLED)
                row.status = JobStatus.CANCELLED.value
                row.progress_message = "Cancelled by user"
                row.error = None
                if run is not None:
                    run.status = JobStatus.CANCELLED.value
                    run.progress_stage = JobStatus.CANCELLED.value
                    run.progress_message = row.progress_message
                    run.finished_at = utc_datetime()
            elif current == JobStatus.RUNNING:
                require_transition(current, JobStatus.CANCELLING)
                row.status = JobStatus.CANCELLING.value
                row.progress_message = "Cancellation requested"
                if run is not None:
                    run.status = JobStatus.CANCELLING.value
                    run.progress_stage = JobStatus.CANCELLING.value
                    run.progress_message = row.progress_message
            elif current in {JobStatus.CANCELLING, JobStatus.CANCELLED, JobStatus.FAILED}:
                return self._job_from_row(session, row)
            else:
                return self._job_from_row(session, row)

            row.updated_at = utc_datetime()
            self._add_event_row(session, row, row.status, row.progress_message)
            session.flush()
            return self._job_from_row(session, row)

    def retry_job(self, job_id: str, new_job_id: str | None = None) -> WebJob | None:
        """Queue a new run under the same job while preserving prior attempts."""

        del new_job_id
        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                return None
            current = normalize_job_status(row.status)
            if current not in {JobStatus.FAILED, JobStatus.CANCELLED}:
                return None
            require_transition(current, JobStatus.QUEUED)

            attempt = (
                int(
                    session.scalar(
                        select(func.coalesce(func.max(JobRunRow.attempt_number), 0)).where(
                            JobRunRow.job_id == job_id
                        )
                    )
                    or 0
                )
                + 1
            )
            run_id = _new_identifier()
            now = utc_datetime()
            run = JobRunRow(
                id=run_id,
                job_id=job_id,
                attempt_number=attempt,
                status=JobStatus.QUEUED.value,
                worker_id=None,
                created_at=now,
                claimed_at=None,
                started_at=None,
                finished_at=None,
                heartbeat_at=None,
                lease_expires_at=None,
                progress_stage=JobStatus.QUEUED.value,
                progress_percent=None,
                progress_message=f"Queued attempt {attempt}",
                error_code=None,
                error_message=None,
            )
            session.add(run)
            session.flush()
            row.status = JobStatus.QUEUED.value
            row.active_run_id = run_id
            row.final_result_artifact_id = None
            row.segment_count = 0
            row.progress_message = run.progress_message
            row.error = None
            row.legacy_result = None
            row.legacy_files = {}
            row.updated_at = now
            self._add_event_row(session, row, "retry", f"Queued attempt {attempt}", run_id=run_id)
            session.flush()
            return self._job_from_row(session, row)

    def add_event(self, job_id: str, stage: str, message: str) -> JobEvent:
        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                raise ValueError(f"Job does not exist: {job_id}")
            event = self._add_event_row(session, row, stage, message)
            session.flush()
            return self._event_from_row(event)

    def add_metrics(
        self,
        job_id: str,
        *,
        execution_time: float | None = None,
        chunks_processed: int | None = None,
    ) -> JobMetrics:
        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                raise ValueError(f"Job does not exist: {job_id}")
            metrics = self._add_metrics_row(
                session,
                row,
                execution_time=execution_time,
                chunks_processed=chunks_processed,
            )
            session.flush()
            return self._metrics_from_row(metrics)

    def list_events(self, job_id: str, limit: int = 100) -> builtins.list[JobEvent]:
        with self.session_factory() as session:
            rows = session.scalars(
                select(JobEventRow)
                .where(JobEventRow.job_id == job_id)
                .order_by(JobEventRow.timestamp.desc(), JobEventRow.id.desc())
                .limit(max(1, int(limit)))
            ).all()
            return [self._event_from_row(row) for row in rows]

    def list_runs(self, job_id: str) -> builtins.list[JobRun]:
        with self.session_factory() as session:
            rows = session.scalars(
                select(JobRunRow).where(JobRunRow.job_id == job_id).order_by(JobRunRow.attempt_number.desc())
            ).all()
            return [self._run_from_row(row) for row in rows]

    def list_artifacts(self, job_id: str, run_id: str | None = None) -> builtins.list[StoredArtifact]:
        with self.session_factory() as session:
            resolved_run_id = run_id
            if resolved_run_id is None:
                job = session.get(JobRow, job_id)
                if job is None:
                    return []
                resolved_run_id = job.active_run_id
            if resolved_run_id is None:
                return []
            rows = session.scalars(
                select(ArtifactRow)
                .where(
                    ArtifactRow.job_id == job_id,
                    ArtifactRow.run_id == resolved_run_id,
                )
                .order_by(ArtifactRow.kind.asc())
            ).all()
            return [self._artifact_from_row(row) for row in rows]

    def get_artifact(self, job_id: str, artifact_id: str) -> StoredArtifact | None:
        with self.session_factory() as session:
            row = session.scalars(
                select(ArtifactRow).where(
                    ArtifactRow.id == artifact_id,
                    ArtifactRow.job_id == job_id,
                )
            ).first()
            return self._artifact_from_row(row) if row is not None else None

    def claim_next_queued(
        self,
        *,
        worker_id: str = "local",
        lease_seconds: int = 120,
    ) -> WebJob | None:
        """Atomically claim exactly one active queued run using UPDATE...RETURNING."""

        now = utc_datetime()
        lease_expires_at = now + timedelta(seconds=max(30, int(lease_seconds)))
        candidate = (
            select(JobRunRow.id)
            .join(JobRow, JobRow.id == JobRunRow.job_id)
            .where(
                JobRunRow.status == JobStatus.QUEUED.value,
                JobRow.status == JobStatus.QUEUED.value,
                JobRow.active_run_id == JobRunRow.id,
            )
            .order_by(JobRow.created_at.asc(), JobRunRow.attempt_number.asc())
            .limit(1)
            .scalar_subquery()
        )

        with self.session_factory.begin() as session:
            claimed = session.execute(
                update(JobRunRow)
                .where(
                    JobRunRow.id == candidate,
                    JobRunRow.status == JobStatus.QUEUED.value,
                )
                .values(
                    status=JobStatus.RUNNING.value,
                    worker_id=worker_id,
                    claimed_at=now,
                    started_at=now,
                    heartbeat_at=now,
                    lease_expires_at=lease_expires_at,
                    progress_stage="claimed",
                    progress_message=f"Claimed by {worker_id}",
                    error_code=None,
                    error_message=None,
                )
                .returning(JobRunRow.id, JobRunRow.job_id)
            ).first()
            if claimed is None:
                return None

            row = session.get(JobRow, claimed.job_id)
            if row is None or row.active_run_id != claimed.id:
                raise RuntimeError("Claimed run has no matching active job")
            require_transition(row.status, JobStatus.RUNNING)
            row.status = JobStatus.RUNNING.value
            row.progress_message = f"Claimed by {worker_id}"
            row.error = None
            row.updated_at = now
            self._add_event_row(session, row, "claimed", row.progress_message, run_id=claimed.id)
            session.flush()
            return self._job_from_row(session, row)

    def heartbeat_run(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        lease_seconds: int,
    ) -> bool:
        now = utc_datetime()
        with self.session_factory.begin() as session:
            try:
                row, run = self._owned_active_run(
                    session,
                    job_id,
                    run_id,
                    worker_id,
                    now=now,
                )
            except RuntimeError:
                return False
            run.heartbeat_at = now
            run.lease_expires_at = now + timedelta(seconds=max(30, int(lease_seconds)))
            row.updated_at = now
            return True

    def run_is_owned(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
    ) -> bool:
        with self.session_factory() as session:
            try:
                self._owned_active_run(
                    session,
                    job_id,
                    run_id,
                    worker_id,
                    now=utc_datetime(),
                )
            except RuntimeError:
                return False
            return True

    def update_progress(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        stage: str,
        message: str,
        progress_percent: int | None = None,
        lease_seconds: int = 120,
    ) -> bool:
        now = utc_datetime()
        with self.session_factory.begin() as session:
            try:
                row, run = self._owned_active_run(
                    session,
                    job_id,
                    run_id,
                    worker_id,
                    now=now,
                )
            except RuntimeError:
                return False

            run.progress_stage = str(stage)[:128] or "progress"
            run.progress_message = str(message)
            run.progress_percent = (
                min(100, max(0, int(progress_percent))) if progress_percent is not None else None
            )
            run.heartbeat_at = now
            run.lease_expires_at = now + timedelta(seconds=max(30, int(lease_seconds)))
            row.progress_message = str(message)
            row.updated_at = now
            self._add_event_row(session, row, stage, message, run_id=run_id)
            return True

    def complete_run(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        result_record: ArtifactRecord,
        export_records: dict[str, ArtifactRecord],
        segment_count: int,
        profile: str,
        language: str,
        device: str,
        engine: str,
        settings: dict[str, Any],
        execution_time: float | None,
        chunks_processed: int | None,
    ) -> WebJob:
        with self.session_factory.begin() as session:
            row, run = self._owned_active_run(session, job_id, run_id, worker_id)
            require_transition(run.status, JobStatus.COMPLETED)
            require_transition(row.status, JobStatus.COMPLETED)

            result_artifact = self._upsert_artifact_row(session, job_id, run_id, result_record)
            for record in export_records.values():
                self._upsert_artifact_row(session, job_id, run_id, record)

            now = utc_datetime()
            run.status = JobStatus.COMPLETED.value
            run.progress_stage = JobStatus.COMPLETED.value
            run.progress_percent = 100
            run.progress_message = "Completed"
            run.finished_at = now
            run.heartbeat_at = now
            run.lease_expires_at = None
            run.error_code = None
            run.error_message = None

            row.status = JobStatus.COMPLETED.value
            row.updated_at = now
            row.progress_message = "Completed"
            row.error = None
            row.final_result_artifact_id = result_artifact.id
            row.segment_count = max(0, int(segment_count))
            row.profile = profile
            row.language = language
            row.device = device
            row.engine = engine
            row.settings = settings or {}
            result_metadata = result_record.to_dict()
            result_metadata["segment_count"] = row.segment_count
            row.legacy_result = result_metadata
            row.legacy_files = {"json": result_record.relative_path} | {
                kind: record.relative_path for kind, record in export_records.items()
            }
            row.params = self._params_from_row(row)

            self._add_metrics_row(
                session,
                row,
                execution_time=execution_time,
                chunks_processed=chunks_processed,
                run_id=run_id,
            )
            self._add_event_row(session, row, "completed", "Completed", run_id=run_id)
            session.flush()
            return self._job_from_row(session, row)

    def fail_run(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        error_code: str,
        error_message: str,
    ) -> WebJob | None:
        with self.session_factory.begin() as session:
            try:
                row, run = self._owned_active_run(session, job_id, run_id, worker_id)
            except RuntimeError:
                return None
            require_transition(run.status, JobStatus.FAILED)
            require_transition(row.status, JobStatus.FAILED)
            now = utc_datetime()
            run.status = JobStatus.FAILED.value
            run.progress_stage = JobStatus.FAILED.value
            run.progress_message = "Failed"
            run.error_code = str(error_code)[:128]
            bounded_error = _bounded_text(error_message, limit=_MAX_ERROR_MESSAGE_CHARS)
            run.error_message = bounded_error
            run.finished_at = now
            run.heartbeat_at = now
            run.lease_expires_at = None
            row.status = JobStatus.FAILED.value
            row.progress_message = "Failed"
            row.error = bounded_error
            row.updated_at = now
            self._add_event_row(session, row, "failed", str(error_message), run_id=run_id)
            session.flush()
            return self._job_from_row(session, row)

    def fail_run_and_queue_resource_fallback(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        error_code: str,
        error_message: str,
        fallback_reason: str,
        runtime_overrides: dict[str, Any],
        resource_evidence: dict[str, Any],
        max_fallback_attempts: int,
    ) -> ResourceFallbackResult | None:
        """Fence the failed attempt and atomically queue one bounded fallback."""

        with self.session_factory.begin() as session:
            try:
                row, run = self._owned_active_run(session, job_id, run_id, worker_id)
            except RuntimeError:
                return None

            now = utc_datetime()
            bounded_error = _bounded_text(error_message, limit=_MAX_ERROR_MESSAGE_CHARS)
            require_transition(run.status, JobStatus.FAILED)
            require_transition(row.status, JobStatus.FAILED)
            run.status = JobStatus.FAILED.value
            run.progress_stage = JobStatus.FAILED.value
            run.progress_message = "Failed: CUDA resource exhausted"
            run.error_code = str(error_code)[:128]
            run.error_message = bounded_error
            run.finished_at = now
            run.heartbeat_at = now
            run.lease_expires_at = None
            row.status = JobStatus.FAILED.value
            row.progress_message = run.progress_message
            row.error = bounded_error
            row.updated_at = now
            self._add_event_row(
                session,
                row,
                "resource_exhausted",
                bounded_error,
                run_id=run_id,
            )

            current_step = max(0, int(run.fallback_step or 0))
            next_step = current_step + 1
            allowed = next_step <= max(0, int(max_fallback_attempts))
            if not allowed:
                session.flush()
                return ResourceFallbackResult(
                    job=self._job_from_row(session, row),
                    queued=False,
                    previous_run_id=run_id,
                    fallback_run_id=None,
                    fallback_step=next_step,
                )

            attempt = (
                int(
                    session.scalar(
                        select(func.coalesce(func.max(JobRunRow.attempt_number), 0)).where(
                            JobRunRow.job_id == job_id
                        )
                    )
                    or 0
                )
                + 1
            )
            fallback_run_id = _new_identifier()
            message = f"Queued resource fallback attempt {attempt} (step {next_step})"
            fallback_run = JobRunRow(
                id=fallback_run_id,
                job_id=job_id,
                attempt_number=attempt,
                status=JobStatus.QUEUED.value,
                worker_id=None,
                created_at=now,
                claimed_at=None,
                started_at=None,
                finished_at=None,
                heartbeat_at=None,
                lease_expires_at=None,
                progress_stage="resource_fallback",
                progress_percent=None,
                progress_message=message,
                error_code=None,
                error_message=None,
                fallback_from_run_id=run_id,
                fallback_reason=str(fallback_reason)[:128],
                fallback_step=next_step,
                runtime_overrides=dict(runtime_overrides),
                resource_evidence=dict(resource_evidence),
            )
            session.add(fallback_run)
            session.flush()

            require_transition(row.status, JobStatus.QUEUED)
            row.status = JobStatus.QUEUED.value
            row.active_run_id = fallback_run_id
            row.final_result_artifact_id = None
            row.segment_count = 0
            row.progress_message = message
            row.error = None
            row.legacy_result = None
            row.legacy_files = {}
            row.updated_at = now
            self._add_event_row(
                session,
                row,
                "resource_fallback",
                message,
                run_id=fallback_run_id,
            )
            session.flush()
            return ResourceFallbackResult(
                job=self._job_from_row(session, row),
                queued=True,
                previous_run_id=run_id,
                fallback_run_id=fallback_run_id,
                fallback_step=next_step,
            )

    def interrupt_run_for_shutdown(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        max_recovery_attempts: int,
    ) -> WebJob | None:
        """Fence a stopped child and atomically queue checkpoint recovery.

        The caller may invoke this only after the isolated ML process has
        exited, making ``finished_at`` the trusted last-write fence for recovery.
        """

        with self.session_factory.begin() as session:
            try:
                row, run = self._owned_active_run(session, job_id, run_id, worker_id)
            except RuntimeError:
                return None

            now = utc_datetime()
            if normalize_job_status(row.status) == JobStatus.CANCELLING:
                require_transition(run.status, JobStatus.CANCELLED)
                require_transition(row.status, JobStatus.CANCELLED)
                run.status = JobStatus.CANCELLED.value
                run.progress_stage = JobStatus.CANCELLED.value
                run.progress_message = "Cancelled by user during worker shutdown"
                run.finished_at = now
                run.heartbeat_at = now
                run.lease_expires_at = None
                row.status = JobStatus.CANCELLED.value
                row.progress_message = run.progress_message
                row.error = None
                row.updated_at = now
                self._add_event_row(
                    session,
                    row,
                    "cancelled",
                    run.progress_message,
                    run_id=run_id,
                )
                session.flush()
                return self._job_from_row(session, row)

            message = "Interrupted by controlled worker shutdown"
            require_transition(run.status, JobStatus.FAILED)
            require_transition(row.status, JobStatus.FAILED)
            run.status = JobStatus.FAILED.value
            run.progress_stage = JobStatus.FAILED.value
            run.progress_message = message
            run.error_code = "worker_shutdown"
            run.error_message = message
            run.finished_at = now
            run.heartbeat_at = now
            run.lease_expires_at = None
            row.status = JobStatus.FAILED.value
            row.progress_message = message
            row.error = message
            row.updated_at = now
            self._add_event_row(session, row, "worker_shutdown", message, run_id=run_id)

            prior_recoveries = int(
                session.scalar(
                    select(func.count(JobRunRow.id)).where(
                        JobRunRow.job_id == job_id,
                        JobRunRow.recovery_reason.is_not(None),
                    )
                )
                or 0
            )
            if prior_recoveries >= max(0, int(max_recovery_attempts)):
                session.flush()
                return self._job_from_row(session, row)

            attempt = (
                int(
                    session.scalar(
                        select(func.coalesce(func.max(JobRunRow.attempt_number), 0)).where(
                            JobRunRow.job_id == job_id
                        )
                    )
                    or 0
                )
                + 1
            )
            recovery_run_id = _new_identifier()
            recovery_message = f"Queued recovery attempt {attempt} after worker shutdown"
            recovery_run = JobRunRow(
                id=recovery_run_id,
                job_id=job_id,
                attempt_number=attempt,
                status=JobStatus.QUEUED.value,
                worker_id=None,
                created_at=now,
                claimed_at=None,
                started_at=None,
                finished_at=None,
                heartbeat_at=None,
                lease_expires_at=None,
                progress_stage="recovering",
                progress_percent=None,
                progress_message=recovery_message,
                error_code=None,
                error_message=None,
                resume_from_run_id=run_id,
                recovery_reason="worker_shutdown",
                reused_chunks=0,
                reused_audio_seconds=0.0,
                resumed_from_chunk=None,
                fresh_start_reason=None,
                fallback_from_run_id=run.fallback_from_run_id,
                fallback_reason=run.fallback_reason,
                fallback_step=run.fallback_step,
                runtime_overrides=dict(run.runtime_overrides or {}),
                resource_evidence=dict(run.resource_evidence or {}),
            )
            session.add(recovery_run)
            session.flush()

            require_transition(row.status, JobStatus.QUEUED)
            row.status = JobStatus.QUEUED.value
            row.active_run_id = recovery_run_id
            row.final_result_artifact_id = None
            row.segment_count = 0
            row.progress_message = recovery_message
            row.error = None
            row.legacy_result = None
            row.legacy_files = {}
            row.updated_at = now
            self._add_event_row(
                session,
                row,
                "recovery_queued",
                recovery_message,
                run_id=recovery_run_id,
            )
            session.flush()
            return self._job_from_row(session, row)

    def finalize_cancellation(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
    ) -> WebJob | None:
        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)
            run = session.get(JobRunRow, run_id)
            if row is None or run is None or run.job_id != job_id:
                return None
            if (
                normalize_job_status(row.status) == JobStatus.CANCELLED
                and row.active_run_id == run_id
                and run.worker_id == worker_id
            ):
                return self._job_from_row(session, row)
            try:
                row, run = self._owned_active_run(
                    session,
                    job_id,
                    run_id,
                    worker_id,
                    now=utc_datetime(),
                )
            except RuntimeError:
                return None
            require_transition(run.status, JobStatus.CANCELLED)
            require_transition(row.status, JobStatus.CANCELLED)
            now = utc_datetime()
            run.status = JobStatus.CANCELLED.value
            run.progress_stage = JobStatus.CANCELLED.value
            run.progress_message = "Cancelled by user"
            run.finished_at = now
            run.heartbeat_at = now
            run.lease_expires_at = None
            row.status = JobStatus.CANCELLED.value
            row.progress_message = "Cancelled by user"
            row.error = None
            row.updated_at = now
            self._add_event_row(session, row, "cancelled", row.progress_message, run_id=run_id)
            session.flush()
            return self._job_from_row(session, row)

    def register_artifact(
        self,
        job_id: str,
        *,
        record: ArtifactRecord,
        run_id: str | None = None,
    ) -> StoredArtifact:
        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                raise ValueError(f"Job does not exist: {job_id}")
            resolved_run_id = run_id or row.active_run_id
            if resolved_run_id is None:
                raise ValueError(f"Job has no active run: {job_id}")
            artifact = self._upsert_artifact_row(session, job_id, resolved_run_id, record)
            files = dict(row.legacy_files or {})
            if record.kind == "result":
                row.final_result_artifact_id = artifact.id
                files["json"] = record.relative_path
            else:
                files[record.kind] = record.relative_path
            row.legacy_files = files
            row.updated_at = utc_datetime()
            session.flush()
            return self._artifact_from_row(artifact)

    def attach_execution_plan(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        record: ArtifactRecord,
        plan_version: str,
        planner_version: str,
        plan_hash: str,
        input_fingerprint: str,
    ) -> StoredArtifact:
        """Persist and bind one immutable execution plan to an owned run."""

        with self.session_factory.begin() as session:
            row, run = self._owned_active_run(session, job_id, run_id, worker_id)
            if normalize_job_status(run.status) != JobStatus.RUNNING:
                raise RuntimeError("Execution plans can only be attached to a running owned run")
            if run.plan_hash is not None and run.plan_hash != plan_hash:
                raise RuntimeError("A different execution plan is already attached to this run")

            artifact = self._upsert_artifact_row(session, job_id, run_id, record)
            run.plan_version = str(plan_version)[:32]
            run.planner_version = str(planner_version)[:64]
            run.plan_hash = str(plan_hash)[:64]
            run.input_fingerprint = str(input_fingerprint)[:64]
            run.execution_plan_artifact_id = artifact.id
            row.updated_at = utc_datetime()
            self._add_event_row(
                session,
                row,
                "execution_plan",
                f"Execution plan resolved: {run.plan_hash}",
                run_id=run_id,
            )
            session.flush()
            return self._artifact_from_row(artifact)

    def record_recovery_outcome(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        reused_chunks: int,
        reused_audio_seconds: float,
        resumed_from_chunk: int | None,
        fresh_start_reason: str | None,
    ) -> bool:
        now = utc_datetime()
        with self.session_factory.begin() as session:
            try:
                row, run = self._owned_active_run(
                    session,
                    job_id,
                    run_id,
                    worker_id,
                    now=now,
                )
            except RuntimeError:
                return False
            run.reused_chunks = max(0, int(reused_chunks))
            run.reused_audio_seconds = max(0.0, float(reused_audio_seconds))
            run.resumed_from_chunk = (
                None if resumed_from_chunk is None else max(1, int(resumed_from_chunk))
            )
            run.fresh_start_reason = (
                None if fresh_start_reason is None else str(fresh_start_reason)[:128]
            )
            if run.reused_chunks:
                message = (
                    f"Reused {run.reused_chunks} committed chunks "
                    f"({run.reused_audio_seconds:.1f}s)."
                )
            else:
                message = (
                    "Recovery started from the beginning"
                    if run.fresh_start_reason is None
                    else f"Recovery started fresh: {run.fresh_start_reason}"
                )
            run.progress_stage = "recovering"
            run.progress_message = message
            row.progress_message = message
            row.updated_at = now
            self._add_event_row(session, row, "recovering", message, run_id=run_id)
            return True

    def recover_stale_running(
        self,
        *,
        older_than_seconds: int,
        max_recovery_attempts: int,
    ) -> RecoverySweepResult:
        return self._sweep_stale_running(
            older_than_seconds=older_than_seconds,
            max_recovery_attempts=max(0, int(max_recovery_attempts)),
        )

    def mark_stale_running_as_failed(self, *, older_than_seconds: int) -> int:
        return self._sweep_stale_running(
            older_than_seconds=older_than_seconds,
            max_recovery_attempts=0,
        ).interrupted_runs

    def _sweep_stale_running(
        self,
        *,
        older_than_seconds: int,
        max_recovery_attempts: int,
    ) -> RecoverySweepResult:
        now = utc_datetime()
        cutoff = now - timedelta(seconds=max(0, int(older_than_seconds)))
        interrupted = 0
        recovered = 0
        cancelled = 0
        exhausted = 0
        stale_condition = or_(
            JobRunRow.lease_expires_at < now,
            (
                JobRunRow.lease_expires_at.is_(None)
                & (
                    func.coalesce(
                        JobRunRow.heartbeat_at,
                        JobRunRow.started_at,
                        JobRunRow.created_at,
                    )
                    < cutoff
                )
            ),
        )
        with self.session_factory.begin() as session:
            candidates = session.execute(
                select(
                    JobRunRow.id,
                    JobRunRow.job_id,
                    JobRunRow.status,
                    JobRunRow.lease_expires_at,
                    JobRunRow.heartbeat_at,
                    JobRunRow.started_at,
                    JobRunRow.created_at,
                )
                .join(JobRow, JobRow.active_run_id == JobRunRow.id)
                .where(
                    JobRunRow.status.in_([JobStatus.RUNNING.value, JobStatus.CANCELLING.value]),
                    stale_condition,
                )
            ).all()
            for (
                run_id,
                job_id,
                status,
                lease_expires_at,
                heartbeat_at,
                started_at,
                created_at,
            ) in candidates:
                row = session.get(JobRow, job_id)
                source_run = session.get(JobRunRow, run_id)
                if (
                    row is None
                    or source_run is None
                    or row.active_run_id != run_id
                    or normalize_job_status(row.status)
                    not in {JobStatus.RUNNING, JobStatus.CANCELLING}
                ):
                    continue
                target = (
                    JobStatus.CANCELLED
                    if normalize_job_status(status) == JobStatus.CANCELLING
                    else JobStatus.FAILED
                )
                message = (
                    "Cancelled after worker interruption"
                    if target == JobStatus.CANCELLED
                    else "Failed: worker lease expired"
                )
                error_message = (
                    "The worker stopped heartbeating before the lease expired."
                    if target == JobStatus.FAILED
                    else None
                )
                ownership_lost_at = (
                    _parse_datetime(lease_expires_at)
                    if lease_expires_at is not None
                    else _parse_datetime(heartbeat_at or started_at or created_at)
                    + timedelta(seconds=max(0, int(older_than_seconds)))
                )
                ownership_lost_at = min(now, ownership_lost_at)
                claimed = session.execute(
                    update(JobRunRow)
                    .where(
                        JobRunRow.id == run_id,
                        JobRunRow.job_id == job_id,
                        JobRunRow.status == status,
                        stale_condition,
                    )
                    .values(
                        status=target.value,
                        progress_stage=target.value,
                        progress_message=message,
                        error_code=(
                            "worker_lease_expired" if target == JobStatus.FAILED else None
                        ),
                        error_message=error_message,
                        # The lease expiry is the fencing instant. Recording the
                        # later sweep time would incorrectly trust files written
                        # by a stale process in the gap before recovery scanning.
                        finished_at=ownership_lost_at,
                        lease_expires_at=None,
                    )
                    .execution_options(synchronize_session=False)
                )
                if not claimed.rowcount:
                    continue

                row.status = target.value
                row.progress_message = message
                row.error = error_message
                row.updated_at = now
                self._add_event_row(session, row, target.value, message, run_id=run_id)
                session.flush()
                interrupted += 1

                if target == JobStatus.CANCELLED:
                    cancelled += 1
                    continue

                prior_recoveries = int(
                    session.scalar(
                        select(func.count(JobRunRow.id)).where(
                            JobRunRow.job_id == job_id,
                            JobRunRow.recovery_reason.is_not(None),
                        )
                    )
                    or 0
                )
                if prior_recoveries >= max_recovery_attempts:
                    exhausted += 1
                    continue

                attempt = (
                    int(
                        session.scalar(
                            select(func.coalesce(func.max(JobRunRow.attempt_number), 0)).where(
                                JobRunRow.job_id == job_id
                            )
                        )
                        or 0
                    )
                    + 1
                )
                recovery_run_id = _new_identifier()
                recovery_message = "Recovering interrupted transcription"
                recovery_run = JobRunRow(
                    id=recovery_run_id,
                    job_id=job_id,
                    attempt_number=attempt,
                    status=JobStatus.QUEUED.value,
                    worker_id=None,
                    created_at=now,
                    claimed_at=None,
                    started_at=None,
                    finished_at=None,
                    heartbeat_at=None,
                    lease_expires_at=None,
                    progress_stage="recovering",
                    progress_percent=None,
                    progress_message=recovery_message,
                    error_code=None,
                    error_message=None,
                    resume_from_run_id=run_id,
                    recovery_reason="worker_lease_expired",
                    reused_chunks=0,
                    reused_audio_seconds=0.0,
                    resumed_from_chunk=None,
                    fresh_start_reason=None,
                    fallback_from_run_id=source_run.fallback_from_run_id,
                    fallback_reason=source_run.fallback_reason,
                    fallback_step=source_run.fallback_step,
                    runtime_overrides=dict(source_run.runtime_overrides or {}),
                    resource_evidence=dict(source_run.resource_evidence or {}),
                )
                session.add(recovery_run)
                session.flush()

                require_transition(row.status, JobStatus.QUEUED)
                row.status = JobStatus.QUEUED.value
                row.active_run_id = recovery_run_id
                row.final_result_artifact_id = None
                row.segment_count = 0
                row.progress_message = recovery_message
                row.error = None
                row.legacy_result = None
                row.legacy_files = {}
                row.updated_at = now
                self._add_event_row(
                    session,
                    row,
                    "recovery_queued",
                    f"Queued recovery attempt {attempt} after worker lease expiry.",
                    run_id=recovery_run_id,
                )
                session.flush()
                recovered += 1

        return RecoverySweepResult(
            interrupted_runs=interrupted,
            recovery_attempts_created=recovered,
            cancelled_runs=cancelled,
            exhausted_jobs=exhausted,
        )

    def _owned_active_run(
        self,
        session: Session,
        job_id: str,
        run_id: str,
        worker_id: str,
        *,
        now: datetime | None = None,
    ) -> tuple[JobRow, JobRunRow]:
        row = session.get(JobRow, job_id)
        run = session.get(JobRunRow, run_id)
        checked_at = now or utc_datetime()
        if (
            row is None
            or run is None
            or run.job_id != job_id
            or row.active_run_id != run_id
            or run.worker_id != worker_id
            or normalize_job_status(row.status)
            not in {JobStatus.RUNNING, JobStatus.CANCELLING}
            or normalize_job_status(run.status)
            not in {JobStatus.RUNNING, JobStatus.CANCELLING}
            or run.lease_expires_at is None
            or _parse_datetime(run.lease_expires_at) <= checked_at
        ):
            raise RuntimeError("Worker does not own the active run")
        return row, run

    def _active_run_row(self, session: Session, row: JobRow) -> JobRunRow | None:
        return session.get(JobRunRow, row.active_run_id) if row.active_run_id else None

    def _job_from_row(self, session: Session, row: JobRow) -> WebJob:
        run = self._active_run_row(session, row)
        artifacts = []
        if row.active_run_id:
            artifacts = session.scalars(
                select(ArtifactRow)
                .where(ArtifactRow.run_id == row.active_run_id)
                .order_by(ArtifactRow.kind.asc())
            ).all()

        result_row = next(
            (
                artifact
                for artifact in artifacts
                if artifact.id == row.final_result_artifact_id or artifact.kind == "result"
            ),
            None,
        )
        result = self._result_metadata(result_row, row.segment_count) if result_row else None
        if result is None and row.legacy_result:
            result = dict(row.legacy_result)

        files = dict(row.legacy_files or {})
        files.update(
            {artifact.kind: artifact.relative_path for artifact in artifacts if artifact.kind != "result"}
        )
        if result_row is not None:
            files["json"] = result_row.relative_path

        active_run = self._run_from_row(run) if run is not None else None
        return WebJob(
            id=row.id,
            status=row.status,
            original_filename=row.original_filename,
            uploaded_path=row.file_path,
            created_at=_format_datetime(row.created_at) or utc_now(),
            updated_at=_format_datetime(row.updated_at) or utc_now(),
            profile=row.profile,
            language=row.language,
            device=row.device,
            engine=row.engine,
            progress_message=row.progress_message,
            error=row.error,
            result=result,
            files=files,
            settings=dict(row.settings or {}),
            active_run_id=row.active_run_id,
            attempt_number=run.attempt_number if run is not None else 1,
            worker_id=run.worker_id if run is not None else None,
            heartbeat_at=_format_datetime(run.heartbeat_at) if run is not None else None,
            lease_expires_at=_format_datetime(run.lease_expires_at) if run is not None else None,
            artifacts=[self._artifact_from_row(artifact) for artifact in artifacts],
            active_run=active_run,
        )

    def _sync_legacy_artifacts(self, session: Session, row: JobRow) -> None:
        if not row.active_run_id:
            return
        if ArtifactStore.is_reference(row.legacy_result or {}):
            record = self._record_from_metadata("result", dict(row.legacy_result or {}))
            artifact = self._upsert_artifact_row(session, row.id, row.active_run_id, record)
            row.final_result_artifact_id = artifact.id
        for kind, reference in dict(row.legacy_files or {}).items():
            if kind == "json" or not self._is_safe_job_reference(row.id, reference):
                continue
            media_type = mimetypes.guess_type(reference)[0] or "application/octet-stream"
            record = ArtifactRecord(
                kind=kind,
                relative_path=reference,
                size_bytes=0,
                sha256="",
                media_type=media_type,
            )
            self._upsert_artifact_row(session, row.id, row.active_run_id, record)

    def _upsert_artifact_row(
        self,
        session: Session,
        job_id: str,
        run_id: str,
        record: ArtifactRecord,
    ) -> ArtifactRow:
        existing = session.scalars(
            select(ArtifactRow).where(
                ArtifactRow.run_id == run_id,
                ArtifactRow.kind == record.kind,
            )
        ).first()
        if existing is None:
            existing = ArtifactRow(
                id=_artifact_identifier(job_id, run_id, record.kind),
                job_id=job_id,
                run_id=run_id,
                kind=record.kind,
                relative_path=record.relative_path,
                media_type=record.media_type,
                size_bytes=record.size_bytes,
                sha256=record.sha256,
                schema_version=record.schema_version,
                created_at=utc_datetime(),
            )
            session.add(existing)
        else:
            existing.relative_path = record.relative_path
            existing.media_type = record.media_type
            existing.size_bytes = record.size_bytes
            existing.sha256 = record.sha256
            existing.schema_version = record.schema_version
        session.flush()
        return existing

    def _add_event_row(
        self,
        session: Session,
        row: JobRow,
        stage: str,
        message: str,
        *,
        run_id: str | None = None,
    ) -> JobEventRow:
        event = JobEventRow(
            job_id=row.id,
            run_id=run_id if run_id is not None else row.active_run_id,
            stage=str(stage)[:128] or "event",
            message=_bounded_text(message, limit=_MAX_EVENT_MESSAGE_CHARS),
            timestamp=utc_datetime(),
        )
        session.add(event)
        return event

    def _add_metrics_row(
        self,
        session: Session,
        row: JobRow,
        *,
        execution_time: float | None,
        chunks_processed: int | None,
        run_id: str | None = None,
    ) -> JobMetricRow:
        metrics = JobMetricRow(
            job_id=row.id,
            run_id=run_id if run_id is not None else row.active_run_id,
            execution_time=execution_time,
            chunks_processed=chunks_processed,
            created_at=utc_datetime(),
        )
        session.add(metrics)
        return metrics

    @staticmethod
    def _params_from_job(job: WebJob) -> dict[str, Any]:
        return {
            "profile": job.profile,
            "language": job.language,
            "device": job.device,
            "engine": job.engine,
            "settings": job.settings or {},
            "original_filename": job.original_filename,
        }

    @staticmethod
    def _params_from_row(row: JobRow) -> dict[str, Any]:
        return {
            "profile": row.profile,
            "language": row.language,
            "device": row.device,
            "engine": row.engine,
            "settings": row.settings or {},
            "original_filename": row.original_filename,
        }

    @staticmethod
    def _record_from_metadata(kind: str, metadata: dict[str, Any]) -> ArtifactRecord:
        return ArtifactRecord(
            kind=kind,
            relative_path=str(metadata["relative_path"]),
            size_bytes=max(0, int(metadata.get("size_bytes") or 0)),
            sha256=str(metadata.get("sha256") or ""),
            media_type=str(metadata.get("media_type") or "application/octet-stream"),
            schema_version=max(1, int(metadata.get("schema_version") or 1)),
        )

    @staticmethod
    def _is_safe_job_reference(job_id: str, reference: object) -> bool:
        if not isinstance(reference, str):
            return False
        pure = PurePosixPath(reference.replace("\\", "/"))
        return (
            bool(pure.parts) and not pure.is_absolute() and ".." not in pure.parts and pure.parts[0] == job_id
        )

    @staticmethod
    def _result_metadata(row: ArtifactRow, segment_count: int) -> dict[str, Any]:
        return {
            "kind": "result",
            "relative_path": row.relative_path,
            "size_bytes": row.size_bytes or 0,
            "sha256": row.sha256 or "",
            "media_type": row.media_type,
            "schema_version": row.schema_version,
            "segment_count": max(0, int(segment_count)),
        }

    @staticmethod
    def _run_from_row(row: JobRunRow) -> JobRun:
        return JobRun(
            id=row.id,
            job_id=row.job_id,
            attempt_number=row.attempt_number,
            status=row.status,
            worker_id=row.worker_id,
            created_at=_format_datetime(row.created_at) or utc_now(),
            claimed_at=_format_datetime(row.claimed_at),
            started_at=_format_datetime(row.started_at),
            finished_at=_format_datetime(row.finished_at),
            heartbeat_at=_format_datetime(row.heartbeat_at),
            lease_expires_at=_format_datetime(row.lease_expires_at),
            progress_stage=row.progress_stage,
            progress_percent=row.progress_percent,
            progress_message=row.progress_message,
            error_code=row.error_code,
            error_message=row.error_message,
            plan_version=row.plan_version,
            planner_version=row.planner_version,
            plan_hash=row.plan_hash,
            input_fingerprint=row.input_fingerprint,
            execution_plan_artifact_id=row.execution_plan_artifact_id,
            resume_from_run_id=row.resume_from_run_id,
            recovery_reason=row.recovery_reason,
            reused_chunks=max(0, int(row.reused_chunks or 0)),
            reused_audio_seconds=max(0.0, float(row.reused_audio_seconds or 0.0)),
            resumed_from_chunk=row.resumed_from_chunk,
            fresh_start_reason=row.fresh_start_reason,
            fallback_from_run_id=row.fallback_from_run_id,
            fallback_reason=row.fallback_reason,
            fallback_step=row.fallback_step,
            runtime_overrides=dict(row.runtime_overrides or {}),
            resource_evidence=dict(row.resource_evidence or {}),
        )

    @staticmethod
    def _artifact_from_row(row: ArtifactRow) -> StoredArtifact:
        return StoredArtifact(
            id=row.id,
            job_id=row.job_id,
            run_id=row.run_id,
            kind=row.kind,
            relative_path=row.relative_path,
            media_type=row.media_type,
            size_bytes=row.size_bytes,
            sha256=row.sha256,
            schema_version=row.schema_version,
            created_at=_format_datetime(row.created_at) or utc_now(),
        )

    @staticmethod
    def _event_from_row(row: JobEventRow) -> JobEvent:
        return JobEvent(
            id=row.id,
            job_id=row.job_id,
            run_id=row.run_id,
            stage=row.stage,
            message=row.message,
            timestamp=_format_datetime(row.timestamp) or utc_now(),
        )

    @staticmethod
    def _metrics_from_row(row: JobMetricRow) -> JobMetrics:
        return JobMetrics(
            id=row.id,
            job_id=row.job_id,
            run_id=row.run_id,
            execution_time=row.execution_time,
            chunks_processed=row.chunks_processed,
            created_at=_format_datetime(row.created_at) or utc_now(),
        )


class InMemoryJobRepository(JobRepository):
    """Deterministic test double implementing the durable lifecycle contract."""

    def __init__(self) -> None:
        self._jobs: dict[str, WebJob] = {}
        self._runs: dict[str, builtins.list[JobRun]] = {}
        self._artifacts: dict[tuple[str, str], builtins.list[StoredArtifact]] = {}
        self._events: builtins.list[JobEvent] = []
        self._metrics: builtins.list[JobMetrics] = []

    def create(self, job: WebJob) -> WebJob:
        if job.id in self._jobs:
            raise ValueError(f"Job already exists: {job.id}")

        status = normalize_job_status(job.status)
        run_id = job.active_run_id or _new_identifier()
        now = job.created_at or utc_now()
        started = now if status != JobStatus.QUEUED else None
        finished = (
            job.updated_at if status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED} else None
        )
        run = JobRun(
            id=run_id,
            job_id=job.id,
            attempt_number=max(1, int(job.attempt_number or 1)),
            status=status.value,
            worker_id=job.worker_id,
            created_at=now,
            claimed_at=started,
            started_at=started,
            finished_at=finished,
            heartbeat_at=job.heartbeat_at,
            lease_expires_at=job.lease_expires_at,
            progress_stage=status.value,
            progress_percent=100 if status == JobStatus.COMPLETED else None,
            progress_message=job.progress_message,
            error_code=None,
            error_message=job.error,
        )
        job.status = status.value
        job.active_run_id = run_id
        job.attempt_number = run.attempt_number
        job.active_run = run
        job.artifacts = []
        self._jobs[job.id] = job
        self._runs[job.id] = [run]
        self._artifacts[(job.id, run_id)] = []
        self.add_event(job.id, "created", job.progress_message)
        return job

    def upsert(self, job: WebJob) -> WebJob:
        if job.id not in self._jobs:
            return self.create(job)
        updated = self.update(
            job.id,
            original_filename=job.original_filename,
            uploaded_path=job.uploaded_path,
            profile=job.profile,
            language=job.language,
            device=job.device,
            engine=job.engine,
            progress_message=job.progress_message,
            error=job.error,
            result=job.result,
            files=job.files,
            settings=job.settings,
        )
        if updated is None:
            raise RuntimeError(f"Job disappeared during upsert: {job.id}")
        return updated

    def get(self, job_id: str) -> WebJob | None:
        return self._jobs.get(job_id)

    def update(self, job_id: str, **fields: Any) -> WebJob | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None

        if "status" in fields:
            target = require_transition(job.status, str(fields["status"]))
            job.status = target.value
            run = self._active_run(job_id)
            if run is not None:
                require_transition(run.status, target)
                changes: dict[str, Any] = {
                    "status": target.value,
                    "progress_stage": target.value,
                }
                if target in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
                    changes["finished_at"] = utc_now()
                    changes["lease_expires_at"] = None
                self._replace_run(job_id, run.id, **changes)

        for key, value in fields.items():
            if key == "status":
                continue
            if key == "uploaded_path":
                job.uploaded_path = str(value)
            elif hasattr(job, key):
                setattr(job, key, value)
        job.updated_at = utc_now()
        if "progress_message" in fields and job.active_run_id:
            self._replace_run(
                job_id,
                job.active_run_id,
                progress_message=str(fields["progress_message"]),
            )
        return job

    def list(self, limit: int = 100) -> builtins.list[WebJob]:
        return sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)[:limit]

    def delete(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or normalize_job_status(job.status) in {JobStatus.RUNNING, JobStatus.CANCELLING}:
            return False
        job.status = require_transition(job.status, JobStatus.PENDING_DELETION).value
        job.progress_message = "Pending deletion"
        job.updated_at = utc_now()
        self.add_event(job_id, "pending_deletion", "Job marked for background deletion")
        return True

    def list_pending_deletion(
        self,
        *,
        older_than_seconds: float = 0.0,
        limit: int = 50,
    ) -> builtins.list[WebJob]:
        cutoff = utc_datetime() - timedelta(seconds=max(0.0, older_than_seconds))
        return [
            job
            for job in self.list(limit=limit)
            if job.status == JobStatus.PENDING_DELETION.value and _parse_datetime(job.updated_at) <= cutoff
        ]

    def purge_job_row(self, job_id: str) -> bool:
        if self._jobs.pop(job_id, None) is None:
            return False
        runs = self._runs.pop(job_id, [])
        for run in runs:
            self._artifacts.pop((job_id, run.id), None)
        self._events = [item for item in self._events if item.job_id != job_id]
        self._metrics = [item for item in self._metrics if item.job_id != job_id]
        return True

    def cancel_job(self, job_id: str) -> WebJob | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        current = normalize_job_status(job.status)
        run = self._active_run(job_id)

        if current == JobStatus.QUEUED:
            require_transition(current, JobStatus.CANCELLED)
            job.status = JobStatus.CANCELLED.value
            job.progress_message = "Cancelled by user"
            if run is not None:
                self._replace_run(
                    job_id,
                    run.id,
                    status=JobStatus.CANCELLED.value,
                    progress_stage=JobStatus.CANCELLED.value,
                    progress_message=job.progress_message,
                    finished_at=utc_now(),
                    lease_expires_at=None,
                )
        elif current == JobStatus.RUNNING:
            require_transition(current, JobStatus.CANCELLING)
            job.status = JobStatus.CANCELLING.value
            job.progress_message = "Cancellation requested"
            if run is not None:
                self._replace_run(
                    job_id,
                    run.id,
                    status=JobStatus.CANCELLING.value,
                    progress_stage=JobStatus.CANCELLING.value,
                    progress_message=job.progress_message,
                )
        else:
            return job

        job.updated_at = utc_now()
        self.add_event(job_id, job.status, job.progress_message)
        return job

    def retry_job(self, job_id: str, new_job_id: str | None = None) -> WebJob | None:
        del new_job_id
        job = self._jobs.get(job_id)
        if job is None or normalize_job_status(job.status) not in {JobStatus.FAILED, JobStatus.CANCELLED}:
            return None
        require_transition(job.status, JobStatus.QUEUED)

        attempt = max((run.attempt_number for run in self._runs[job_id]), default=0) + 1
        run_id = _new_identifier()
        now = utc_now()
        run = JobRun(
            id=run_id,
            job_id=job_id,
            attempt_number=attempt,
            status=JobStatus.QUEUED.value,
            worker_id=None,
            created_at=now,
            claimed_at=None,
            started_at=None,
            finished_at=None,
            heartbeat_at=None,
            lease_expires_at=None,
            progress_stage=JobStatus.QUEUED.value,
            progress_percent=None,
            progress_message=f"Queued attempt {attempt}",
            error_code=None,
            error_message=None,
        )
        self._runs[job_id].append(run)
        self._artifacts[(job_id, run_id)] = []
        job.status = JobStatus.QUEUED.value
        job.active_run_id = run_id
        job.attempt_number = attempt
        job.worker_id = None
        job.heartbeat_at = None
        job.lease_expires_at = None
        job.active_run = run
        job.artifacts = []
        job.result = None
        job.files = {}
        job.error = None
        job.progress_message = run.progress_message
        job.updated_at = now
        self.add_event(job_id, "retry", run.progress_message)
        return job

    def add_event(self, job_id: str, stage: str, message: str) -> JobEvent:
        job = self._jobs[job_id]
        event = JobEvent(
            len(self._events) + 1,
            job_id,
            job.active_run_id,
            str(stage)[:128] or "event",
            _bounded_text(message, limit=_MAX_EVENT_MESSAGE_CHARS),
            utc_now(),
        )
        self._events.append(event)
        return event

    def add_metrics(
        self,
        job_id: str,
        *,
        execution_time: float | None = None,
        chunks_processed: int | None = None,
    ) -> JobMetrics:
        job = self._jobs[job_id]
        metrics = JobMetrics(
            len(self._metrics) + 1,
            job_id,
            job.active_run_id,
            execution_time,
            chunks_processed,
        )
        self._metrics.append(metrics)
        return metrics

    def list_events(self, job_id: str, limit: int = 100) -> builtins.list[JobEvent]:
        matching = [item for item in self._events if item.job_id == job_id]
        return list(reversed(matching[-max(1, int(limit)) :]))

    def list_runs(self, job_id: str) -> builtins.list[JobRun]:
        return sorted(
            self._runs.get(job_id, []),
            key=lambda run: run.attempt_number,
            reverse=True,
        )

    def list_artifacts(self, job_id: str, run_id: str | None = None) -> builtins.list[StoredArtifact]:
        job = self._jobs.get(job_id)
        if job is None:
            return []
        resolved_run_id = run_id or job.active_run_id
        if resolved_run_id is None:
            return []
        return sorted(
            self._artifacts.get((job_id, resolved_run_id), []),
            key=lambda artifact: artifact.kind,
        )

    def get_artifact(self, job_id: str, artifact_id: str) -> StoredArtifact | None:
        for (stored_job_id, _run_id), artifacts in self._artifacts.items():
            if stored_job_id != job_id:
                continue
            for artifact in artifacts:
                if artifact.id == artifact_id:
                    return artifact
        return None

    def claim_next_queued(
        self,
        *,
        worker_id: str = "local",
        lease_seconds: int = 120,
    ) -> WebJob | None:
        queued = [job for job in self._jobs.values() if job.status == JobStatus.QUEUED.value]
        if not queued:
            return None
        job = min(queued, key=lambda item: item.created_at)
        run = self._active_run(job.id)
        if run is None or normalize_job_status(run.status) != JobStatus.QUEUED:
            return None

        now = utc_now()
        lease_expires_at = (utc_datetime() + timedelta(seconds=max(30, int(lease_seconds)))).isoformat()
        require_transition(job.status, JobStatus.RUNNING)
        self._replace_run(
            job.id,
            run.id,
            status=JobStatus.RUNNING.value,
            worker_id=worker_id,
            claimed_at=now,
            started_at=now,
            heartbeat_at=now,
            lease_expires_at=lease_expires_at,
            progress_stage="claimed",
            progress_message=f"Claimed by {worker_id}",
            error_code=None,
            error_message=None,
        )
        job.status = JobStatus.RUNNING.value
        job.worker_id = worker_id
        job.heartbeat_at = now
        job.lease_expires_at = lease_expires_at
        job.progress_message = f"Claimed by {worker_id}"
        job.error = None
        job.updated_at = now
        self.add_event(job.id, "claimed", job.progress_message)
        return job

    def heartbeat_run(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        lease_seconds: int,
    ) -> bool:
        job = self._jobs.get(job_id)
        run = self._find_run(job_id, run_id)
        if (
            job is None
            or run is None
            or job.active_run_id != run_id
            or run.worker_id != worker_id
            or normalize_job_status(run.status) not in {JobStatus.RUNNING, JobStatus.CANCELLING}
            or run.lease_expires_at is None
            or _parse_datetime(run.lease_expires_at) <= utc_datetime()
        ):
            return False
        now = utc_now()
        lease_expires_at = (utc_datetime() + timedelta(seconds=max(30, int(lease_seconds)))).isoformat()
        self._replace_run(
            job_id,
            run_id,
            heartbeat_at=now,
            lease_expires_at=lease_expires_at,
        )
        job.heartbeat_at = now
        job.lease_expires_at = lease_expires_at
        return True

    def run_is_owned(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
    ) -> bool:
        try:
            self._owned_run(job_id, run_id, worker_id)
        except RuntimeError:
            return False
        return True

    def update_progress(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        stage: str,
        message: str,
        progress_percent: int | None = None,
        lease_seconds: int = 120,
    ) -> bool:
        if not self.heartbeat_run(
            job_id,
            run_id,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
        ):
            return False
        job = self._jobs[job_id]
        percent = min(100, max(0, int(progress_percent))) if progress_percent is not None else None
        self._replace_run(
            job_id,
            run_id,
            progress_stage=str(stage)[:128] or "progress",
            progress_percent=percent,
            progress_message=str(message),
        )
        job.progress_message = str(message)
        job.updated_at = utc_now()
        self.add_event(job_id, stage, message)
        return True

    def complete_run(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        result_record: ArtifactRecord,
        export_records: dict[str, ArtifactRecord],
        segment_count: int,
        profile: str,
        language: str,
        device: str,
        engine: str,
        settings: dict[str, Any],
        execution_time: float | None,
        chunks_processed: int | None,
    ) -> WebJob:
        job, run = self._owned_run(job_id, run_id, worker_id)
        require_transition(job.status, JobStatus.COMPLETED)
        require_transition(run.status, JobStatus.COMPLETED)
        self.register_artifact(job_id, record=result_record, run_id=run_id)
        for record in export_records.values():
            self.register_artifact(job_id, record=record, run_id=run_id)

        now = utc_now()
        self._replace_run(
            job_id,
            run_id,
            status=JobStatus.COMPLETED.value,
            progress_stage=JobStatus.COMPLETED.value,
            progress_percent=100,
            progress_message="Completed",
            finished_at=now,
            heartbeat_at=now,
            lease_expires_at=None,
            error_code=None,
            error_message=None,
        )
        job.status = JobStatus.COMPLETED.value
        job.progress_message = "Completed"
        job.error = None
        job.result = result_record.to_dict() | {"segment_count": max(0, int(segment_count))}
        job.files = {"json": result_record.relative_path} | {
            kind: record.relative_path for kind, record in export_records.items()
        }
        job.profile = profile
        job.language = language
        job.device = device
        job.engine = engine
        job.settings = dict(settings or {})
        job.updated_at = now
        self.add_metrics(
            job_id,
            execution_time=execution_time,
            chunks_processed=chunks_processed,
        )
        self.add_event(job_id, "completed", "Completed")
        return job

    def fail_run(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        error_code: str,
        error_message: str,
    ) -> WebJob | None:
        try:
            job, run = self._owned_run(job_id, run_id, worker_id)
        except RuntimeError:
            return None
        require_transition(job.status, JobStatus.FAILED)
        require_transition(run.status, JobStatus.FAILED)
        now = utc_now()
        bounded_error = _bounded_text(
            error_message,
            limit=_MAX_ERROR_MESSAGE_CHARS,
        )
        self._replace_run(
            job_id,
            run_id,
            status=JobStatus.FAILED.value,
            progress_stage=JobStatus.FAILED.value,
            progress_message="Failed",
            error_code=str(error_code)[:128],
            error_message=bounded_error,
            finished_at=now,
            heartbeat_at=now,
            lease_expires_at=None,
        )
        job.status = JobStatus.FAILED.value
        job.error = bounded_error
        job.progress_message = "Failed"
        job.updated_at = now
        self.add_event(job_id, "failed", bounded_error)
        return job

    def fail_run_and_queue_resource_fallback(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        error_code: str,
        error_message: str,
        fallback_reason: str,
        runtime_overrides: dict[str, Any],
        resource_evidence: dict[str, Any],
        max_fallback_attempts: int,
    ) -> ResourceFallbackResult | None:
        """Mirror the SQLite atomic resource-fallback transition for tests."""

        try:
            job, run = self._owned_run(job_id, run_id, worker_id)
        except RuntimeError:
            return None

        require_transition(job.status, JobStatus.FAILED)
        require_transition(run.status, JobStatus.FAILED)
        now = utc_now()
        bounded_error = _bounded_text(error_message, limit=_MAX_ERROR_MESSAGE_CHARS)
        self._replace_run(
            job_id,
            run_id,
            status=JobStatus.FAILED.value,
            progress_stage=JobStatus.FAILED.value,
            progress_message="Failed: CUDA resource exhausted",
            error_code=str(error_code)[:128],
            error_message=bounded_error,
            finished_at=now,
            heartbeat_at=now,
            lease_expires_at=None,
        )
        job.status = JobStatus.FAILED.value
        job.error = bounded_error
        job.progress_message = "Failed: CUDA resource exhausted"
        job.updated_at = now
        self.add_event(job_id, "resource_exhausted", bounded_error)

        next_step = max(0, int(run.fallback_step or 0)) + 1
        if next_step > max(0, int(max_fallback_attempts)):
            return ResourceFallbackResult(
                job=job,
                queued=False,
                previous_run_id=run_id,
                fallback_run_id=None,
                fallback_step=next_step,
            )

        attempt = max(item.attempt_number for item in self._runs[job_id]) + 1
        fallback_run_id = _new_identifier()
        message = f"Queued resource fallback attempt {attempt} (step {next_step})"
        fallback_run = JobRun(
            id=fallback_run_id,
            job_id=job_id,
            attempt_number=attempt,
            status=JobStatus.QUEUED.value,
            worker_id=None,
            created_at=now,
            claimed_at=None,
            started_at=None,
            finished_at=None,
            heartbeat_at=None,
            lease_expires_at=None,
            progress_stage="resource_fallback",
            progress_percent=None,
            progress_message=message,
            error_code=None,
            error_message=None,
            fallback_from_run_id=run_id,
            fallback_reason=str(fallback_reason)[:128],
            fallback_step=next_step,
            runtime_overrides=dict(runtime_overrides),
            resource_evidence=dict(resource_evidence),
        )
        self._runs[job_id].append(fallback_run)
        self._artifacts[(job_id, fallback_run_id)] = []

        require_transition(job.status, JobStatus.QUEUED)
        job.status = JobStatus.QUEUED.value
        job.active_run_id = fallback_run_id
        job.attempt_number = attempt
        job.worker_id = None
        job.heartbeat_at = None
        job.lease_expires_at = None
        job.active_run = fallback_run
        job.artifacts = []
        job.result = None
        job.files = {}
        job.error = None
        job.progress_message = message
        job.updated_at = now
        self.add_event(job_id, "resource_fallback", message)
        return ResourceFallbackResult(
            job=job,
            queued=True,
            previous_run_id=run_id,
            fallback_run_id=fallback_run_id,
            fallback_step=next_step,
        )

    def interrupt_run_for_shutdown(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        max_recovery_attempts: int,
    ) -> WebJob | None:
        """Mirror the SQLite controlled-shutdown transition for tests."""

        try:
            job, run = self._owned_run(job_id, run_id, worker_id)
        except RuntimeError:
            return None

        now = utc_now()
        if normalize_job_status(job.status) == JobStatus.CANCELLING:
            require_transition(run.status, JobStatus.CANCELLED)
            require_transition(job.status, JobStatus.CANCELLED)
            message = "Cancelled by user during worker shutdown"
            self._replace_run(
                job_id,
                run_id,
                status=JobStatus.CANCELLED.value,
                progress_stage=JobStatus.CANCELLED.value,
                progress_message=message,
                finished_at=now,
                heartbeat_at=now,
                lease_expires_at=None,
            )
            job.status = JobStatus.CANCELLED.value
            job.progress_message = message
            job.error = None
            job.updated_at = now
            self.add_event(job_id, "cancelled", message)
            return job

        message = "Interrupted by controlled worker shutdown"
        require_transition(run.status, JobStatus.FAILED)
        require_transition(job.status, JobStatus.FAILED)
        self._replace_run(
            job_id,
            run_id,
            status=JobStatus.FAILED.value,
            progress_stage=JobStatus.FAILED.value,
            progress_message=message,
            error_code="worker_shutdown",
            error_message=message,
            finished_at=now,
            heartbeat_at=now,
            lease_expires_at=None,
        )
        job.status = JobStatus.FAILED.value
        job.progress_message = message
        job.error = message
        job.updated_at = now
        self.add_event(job_id, "worker_shutdown", message)

        prior_recoveries = sum(
            1 for item in self._runs[job_id] if item.recovery_reason is not None
        )
        if prior_recoveries >= max(0, int(max_recovery_attempts)):
            return job

        attempt = max(item.attempt_number for item in self._runs[job_id]) + 1
        recovery_run_id = _new_identifier()
        recovery_message = f"Queued recovery attempt {attempt} after worker shutdown"
        recovery_run = JobRun(
            id=recovery_run_id,
            job_id=job_id,
            attempt_number=attempt,
            status=JobStatus.QUEUED.value,
            worker_id=None,
            created_at=now,
            claimed_at=None,
            started_at=None,
            finished_at=None,
            heartbeat_at=None,
            lease_expires_at=None,
            progress_stage="recovering",
            progress_percent=None,
            progress_message=recovery_message,
            error_code=None,
            error_message=None,
            resume_from_run_id=run_id,
            recovery_reason="worker_shutdown",
            fallback_from_run_id=run.fallback_from_run_id,
            fallback_reason=run.fallback_reason,
            fallback_step=run.fallback_step,
            runtime_overrides=dict(run.runtime_overrides),
            resource_evidence=dict(run.resource_evidence),
        )
        self._runs[job_id].append(recovery_run)
        self._artifacts[(job_id, recovery_run_id)] = []

        require_transition(job.status, JobStatus.QUEUED)
        job.status = JobStatus.QUEUED.value
        job.active_run_id = recovery_run_id
        job.attempt_number = attempt
        job.worker_id = None
        job.heartbeat_at = None
        job.lease_expires_at = None
        job.active_run = recovery_run
        job.artifacts = []
        job.result = None
        job.files = {}
        job.error = None
        job.progress_message = recovery_message
        job.updated_at = now
        self.add_event(job_id, "recovery_queued", recovery_message)
        return job

    def finalize_cancellation(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
    ) -> WebJob | None:
        try:
            job, run = self._owned_run(job_id, run_id, worker_id)
        except RuntimeError:
            return None
        if normalize_job_status(job.status) == JobStatus.CANCELLED:
            return job
        require_transition(job.status, JobStatus.CANCELLED)
        require_transition(run.status, JobStatus.CANCELLED)
        now = utc_now()
        self._replace_run(
            job_id,
            run_id,
            status=JobStatus.CANCELLED.value,
            progress_stage=JobStatus.CANCELLED.value,
            progress_message="Cancelled by user",
            finished_at=now,
            heartbeat_at=now,
            lease_expires_at=None,
        )
        job.status = JobStatus.CANCELLED.value
        job.progress_message = "Cancelled by user"
        job.error = None
        job.updated_at = now
        self.add_event(job_id, "cancelled", job.progress_message)
        return job

    def register_artifact(
        self,
        job_id: str,
        *,
        record: ArtifactRecord,
        run_id: str | None = None,
    ) -> StoredArtifact:
        job = self._jobs[job_id]
        resolved_run_id = run_id or job.active_run_id
        if resolved_run_id is None or self._find_run(job_id, resolved_run_id) is None:
            raise ValueError(f"Unknown run for job {job_id}: {resolved_run_id}")
        key = (job_id, resolved_run_id)
        artifacts = self._artifacts.setdefault(key, [])
        existing = next((item for item in artifacts if item.kind == record.kind), None)
        artifact = StoredArtifact(
            id=_artifact_identifier(job_id, resolved_run_id, record.kind),
            job_id=job_id,
            run_id=resolved_run_id,
            kind=record.kind,
            relative_path=record.relative_path,
            media_type=record.media_type,
            size_bytes=record.size_bytes,
            sha256=record.sha256,
            schema_version=record.schema_version,
            created_at=existing.created_at if existing is not None else utc_now(),
        )
        if existing is None:
            artifacts.append(artifact)
        else:
            artifacts[artifacts.index(existing)] = artifact

        if resolved_run_id == job.active_run_id:
            job.artifacts = sorted(artifacts, key=lambda item: item.kind)
            if record.kind == "result":
                job.result = record.to_dict()
                job.files["json"] = record.relative_path
            else:
                job.files[record.kind] = record.relative_path
        return artifact

    def attach_execution_plan(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        record: ArtifactRecord,
        plan_version: str,
        planner_version: str,
        plan_hash: str,
        input_fingerprint: str,
    ) -> StoredArtifact:
        job, run = self._owned_run(job_id, run_id, worker_id)
        if normalize_job_status(run.status) != JobStatus.RUNNING:
            raise RuntimeError("Execution plans can only be attached to a running owned run")
        if run.plan_hash is not None and run.plan_hash != plan_hash:
            raise RuntimeError("A different execution plan is already attached to this run")
        artifact = self.register_artifact(job_id, record=record, run_id=run_id)
        self._replace_run(
            job_id,
            run_id,
            plan_version=str(plan_version)[:32],
            planner_version=str(planner_version)[:64],
            plan_hash=str(plan_hash)[:64],
            input_fingerprint=str(input_fingerprint)[:64],
            execution_plan_artifact_id=artifact.id,
        )
        job.updated_at = utc_now()
        self.add_event(job_id, "execution_plan", f"Execution plan resolved: {plan_hash}")
        return artifact

    def record_recovery_outcome(
        self,
        job_id: str,
        run_id: str,
        *,
        worker_id: str,
        reused_chunks: int,
        reused_audio_seconds: float,
        resumed_from_chunk: int | None,
        fresh_start_reason: str | None,
    ) -> bool:
        try:
            job, _run = self._owned_run(job_id, run_id, worker_id)
        except RuntimeError:
            return False
        chunks = max(0, int(reused_chunks))
        audio_seconds = max(0.0, float(reused_audio_seconds))
        resumed = None if resumed_from_chunk is None else max(1, int(resumed_from_chunk))
        fresh_reason = None if fresh_start_reason is None else str(fresh_start_reason)[:128]
        message = (
            f"Reused {chunks} committed chunks ({audio_seconds:.1f}s)."
            if chunks
            else "Recovery started from the beginning"
            if fresh_reason is None
            else f"Recovery started fresh: {fresh_reason}"
        )
        self._replace_run(
            job_id,
            run_id,
            reused_chunks=chunks,
            reused_audio_seconds=audio_seconds,
            resumed_from_chunk=resumed,
            fresh_start_reason=fresh_reason,
            progress_stage="recovering",
            progress_message=message,
        )
        job.progress_message = message
        job.updated_at = utc_now()
        self.add_event(job_id, "recovering", message)
        return True

    def recover_stale_running(
        self,
        *,
        older_than_seconds: int,
        max_recovery_attempts: int,
    ) -> RecoverySweepResult:
        return self._sweep_stale_running(
            older_than_seconds=older_than_seconds,
            max_recovery_attempts=max(0, int(max_recovery_attempts)),
        )

    def mark_stale_running_as_failed(self, *, older_than_seconds: int) -> int:
        return self._sweep_stale_running(
            older_than_seconds=older_than_seconds,
            max_recovery_attempts=0,
        ).interrupted_runs

    def _sweep_stale_running(
        self,
        *,
        older_than_seconds: int,
        max_recovery_attempts: int,
    ) -> RecoverySweepResult:
        now = utc_datetime()
        cutoff = now - timedelta(seconds=max(0, int(older_than_seconds)))
        interrupted = 0
        recovered = 0
        cancelled = 0
        exhausted = 0
        for job in list(self._jobs.values()):
            run = self._active_run(job.id)
            if run is None or normalize_job_status(run.status) not in {
                JobStatus.RUNNING,
                JobStatus.CANCELLING,
            }:
                continue
            lease_expired = bool(run.lease_expires_at and _parse_datetime(run.lease_expires_at) < now)
            reference_time = run.heartbeat_at or run.started_at or run.created_at
            heartbeat_stale = not run.lease_expires_at and _parse_datetime(reference_time) < cutoff
            if not lease_expired and not heartbeat_stale:
                continue

            target = (
                JobStatus.CANCELLED
                if normalize_job_status(run.status) == JobStatus.CANCELLING
                else JobStatus.FAILED
            )
            message = (
                "Cancelled after worker interruption"
                if target == JobStatus.CANCELLED
                else "Failed: worker lease expired"
            )
            error_message = (
                "The worker stopped heartbeating before the lease expired."
                if target == JobStatus.FAILED
                else None
            )
            ownership_lost_at = (
                _parse_datetime(run.lease_expires_at)
                if run.lease_expires_at is not None
                else _parse_datetime(reference_time)
                + timedelta(seconds=max(0, int(older_than_seconds)))
            )
            ownership_lost_at = min(now, ownership_lost_at)
            self._replace_run(
                job.id,
                run.id,
                status=target.value,
                progress_stage=target.value,
                progress_message=message,
                error_code="worker_lease_expired" if target == JobStatus.FAILED else None,
                error_message=error_message,
                finished_at=_format_datetime(ownership_lost_at),
                lease_expires_at=None,
            )
            job.status = target.value
            job.progress_message = message
            job.error = error_message
            job.updated_at = utc_now()
            self.add_event(job.id, target.value, message)
            interrupted += 1

            if target == JobStatus.CANCELLED:
                cancelled += 1
                continue
            prior_recoveries = sum(
                1 for item in self._runs[job.id] if item.recovery_reason is not None
            )
            if prior_recoveries >= max_recovery_attempts:
                exhausted += 1
                continue

            attempt = max(item.attempt_number for item in self._runs[job.id]) + 1
            recovery_run_id = _new_identifier()
            recovery_message = "Recovering interrupted transcription"
            recovery_run = JobRun(
                id=recovery_run_id,
                job_id=job.id,
                attempt_number=attempt,
                status=JobStatus.QUEUED.value,
                worker_id=None,
                created_at=utc_now(),
                claimed_at=None,
                started_at=None,
                finished_at=None,
                heartbeat_at=None,
                lease_expires_at=None,
                progress_stage="recovering",
                progress_percent=None,
                progress_message=recovery_message,
                error_code=None,
                error_message=None,
                resume_from_run_id=run.id,
                recovery_reason="worker_lease_expired",
                fallback_from_run_id=run.fallback_from_run_id,
                fallback_reason=run.fallback_reason,
                fallback_step=run.fallback_step,
                runtime_overrides=dict(run.runtime_overrides),
                resource_evidence=dict(run.resource_evidence),
            )
            self._runs[job.id].append(recovery_run)
            self._artifacts[(job.id, recovery_run_id)] = []
            require_transition(job.status, JobStatus.QUEUED)
            job.status = JobStatus.QUEUED.value
            job.active_run_id = recovery_run_id
            job.attempt_number = attempt
            job.worker_id = None
            job.heartbeat_at = None
            job.lease_expires_at = None
            job.active_run = recovery_run
            job.artifacts = []
            job.result = None
            job.files = {}
            job.error = None
            job.progress_message = recovery_message
            job.updated_at = utc_now()
            self.add_event(job.id, "recovery_queued", f"Queued recovery attempt {attempt}.")
            recovered += 1

        return RecoverySweepResult(
            interrupted_runs=interrupted,
            recovery_attempts_created=recovered,
            cancelled_runs=cancelled,
            exhausted_jobs=exhausted,
        )

    def _active_run(self, job_id: str) -> JobRun | None:
        job = self._jobs.get(job_id)
        return self._find_run(job_id, job.active_run_id) if job and job.active_run_id else None

    def _find_run(self, job_id: str, run_id: str | None) -> JobRun | None:
        if run_id is None:
            return None
        return next((run for run in self._runs.get(job_id, []) if run.id == run_id), None)

    def _replace_run(self, job_id: str, run_id: str, **changes: Any) -> JobRun:
        runs = self._runs.get(job_id, [])
        for index, run in enumerate(runs):
            if run.id != run_id:
                continue
            updated = replace(run, **changes)
            runs[index] = updated
            job = self._jobs[job_id]
            if job.active_run_id == run_id:
                job.active_run = updated
                job.attempt_number = updated.attempt_number
                job.worker_id = updated.worker_id
                job.heartbeat_at = updated.heartbeat_at
                job.lease_expires_at = updated.lease_expires_at
            return updated
        raise RuntimeError(f"Run does not exist: {job_id}/{run_id}")

    def _owned_run(self, job_id: str, run_id: str, worker_id: str) -> tuple[WebJob, JobRun]:
        job = self._jobs.get(job_id)
        run = self._find_run(job_id, run_id)
        if (
            job is None
            or run is None
            or job.active_run_id != run_id
            or run.worker_id != worker_id
            or normalize_job_status(job.status)
            not in {JobStatus.RUNNING, JobStatus.CANCELLING}
            or normalize_job_status(run.status)
            not in {JobStatus.RUNNING, JobStatus.CANCELLING}
            or run.lease_expires_at is None
            or _parse_datetime(run.lease_expires_at) <= utc_datetime()
        ):
            raise RuntimeError("Worker does not own the active run")
        return job, run


# Backward-compatible ORM imports used by existing tests and external scripts.
__all__ = [
    "ArtifactRow",
    "InMemoryJobRepository",
    "JobEvent",
    "JobEventRow",
    "JobMetricRow",
    "JobMetrics",
    "JobRepository",
    "JobRow",
    "JobRun",
    "JobRunRow",
    "RecoverySweepResult",
    "ResourceFallbackResult",
    "SQLiteJobRepository",
    "StoredArtifact",
    "WebJob",
    "utc_datetime",
    "utc_now",
]
