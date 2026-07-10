from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, delete, event, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker
from sqlalchemy.types import JSON

from app.storage.artifact_store import ArtifactStore

JobStatus = Literal[
    "queued",
    "running",
    "processing",
    "done",
    "completed",
    "failed",
    "cancelled",
    "pending_deletion",
]


def _configure_sqlite_connection(dbapi_connection: Any, _connection_record: Any) -> None:
    """Apply mandatory SQLite safety and concurrency pragmas per connection."""

    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
    finally:
        cursor.close()


def utc_datetime() -> datetime:
    """Return a timezone-aware UTC datetime."""

    return datetime.now(UTC)


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp for UI-facing payloads."""

    return utc_datetime().isoformat(timespec="seconds")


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


def _format_datetime(value: datetime | None) -> str:
    if value is None:
        return utc_now()

    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)

    return value.astimezone(UTC).isoformat(timespec="seconds")


@dataclass(slots=True)
class WebJob:
    """UI/API DTO for a transcription job.

    The web templates and current API already operate on this shape. Keeping it
    as a dataclass lets us swap persistence backends without leaking SQLAlchemy
    ORM objects into the rest of the application.
    """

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class JobEvent:
    id: int | None
    job_id: str
    stage: str
    message: str
    timestamp: str


@dataclass(frozen=True, slots=True)
class JobMetrics:
    id: int | None
    job_id: str
    execution_time: float | None = None
    chunks_processed: int | None = None
    created_at: str = field(default_factory=utc_now)


class Base(DeclarativeBase):
    pass


class JobRow(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)

    # Required production state fields.
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # UI/API compatibility fields.
    original_filename: Mapped[str] = mapped_column(Text, nullable=False)
    profile: Mapped[str] = mapped_column(String(64), default="balanced", nullable=False)
    language: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    device: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    engine: Mapped[str] = mapped_column(String(32), default="profile", nullable=False)
    progress_message: Mapped[str] = mapped_column(Text, default="Queued", nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    files: Mapped[dict[str, str]] = mapped_column(JSON, default=dict, nullable=False)
    settings: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    events: Mapped[list[JobEventRow]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    metrics: Mapped[list[JobMetricRow]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class JobEventRow(Base):
    __tablename__ = "job_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(64), ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    stage: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)

    job: Mapped[JobRow] = relationship(back_populates="events")


class JobMetricRow(Base):
    __tablename__ = "job_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(64), ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    execution_time: Mapped[float | None] = mapped_column(nullable=True)
    chunks_processed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)

    job: Mapped[JobRow] = relationship(back_populates="metrics")


class JobRepository(ABC):
    """Persistence boundary for web/API transcription jobs.

    Implementations must keep this interface stable so the web layer can move
    from SQLite to PostgreSQL without changing route handlers or templates.
    """

    @abstractmethod
    def create(self, job: WebJob) -> WebJob:
        raise NotImplementedError

    @abstractmethod
    def upsert(self, job: WebJob) -> WebJob:
        raise NotImplementedError

    @abstractmethod
    def get(self, job_id: str) -> WebJob | None:
        raise NotImplementedError

    @abstractmethod
    def update(self, job_id: str, **fields: Any) -> WebJob | None:
        raise NotImplementedError

    @abstractmethod
    def list(self, limit: int = 100) -> list[WebJob]:
        raise NotImplementedError

    @abstractmethod
    def delete(self, job_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def list_pending_deletion(self, *, older_than_seconds: float = 0.0, limit: int = 50) -> list[WebJob]:
        raise NotImplementedError

    @abstractmethod
    def purge_job_row(self, job_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def cancel_job(self, job_id: str) -> WebJob | None:
        raise NotImplementedError

    @abstractmethod
    def retry_job(self, job_id: str, new_job_id: str) -> WebJob | None:
        raise NotImplementedError

    @abstractmethod
    def add_event(self, job_id: str, stage: str, message: str) -> JobEvent:
        raise NotImplementedError

    @abstractmethod
    def add_metrics(
        self,
        job_id: str,
        *,
        execution_time: float | None = None,
        chunks_processed: int | None = None,
    ) -> JobMetrics:
        raise NotImplementedError

    @abstractmethod
    def list_events(self, job_id: str, limit: int = 100) -> list[JobEvent]:
        raise NotImplementedError

    @abstractmethod
    def claim_next_queued(self, *, worker_id: str = "local") -> WebJob | None:
        raise NotImplementedError

    @abstractmethod
    def mark_stale_running_as_failed(self, *, older_than_seconds: int) -> int:
        raise NotImplementedError


class SQLiteJobRepository(JobRepository):
    """SQLite-backed job repository using SQLAlchemy 2.0.

    SQLite is intentionally used as the local production-safety baseline: it is
    transactional, resilient to process restarts, and close enough to a relational
    PostgreSQL model to preserve a clean migration path.
    """

    def __init__(self, db_path: Path | str, *, echo: bool = False) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.engine: Engine = create_engine(
            f"sqlite:///{self.db_path.as_posix()}",
            echo=echo,
            future=True,
            connect_args={"check_same_thread": False, "timeout": 5.0},
        )
        event.listen(self.engine, "connect", _configure_sqlite_connection)
        self.session_factory = sessionmaker(self.engine, expire_on_commit=False, class_=Session)
        Base.metadata.create_all(self.engine)

    def close(self) -> None:
        """Dispose pooled SQLite connections owned by this repository."""

        self.engine.dispose()

    def migrate_legacy_inline_results(
        self,
        artifact_store: ArtifactStore,
        *,
        batch_size: int = 25,
    ) -> int:
        """Move legacy inline transcript JSON into ArtifactStore in small batches."""

        migrated = 0
        safe_batch_size = max(1, int(batch_size))

        while True:
            with self.session_factory.begin() as session:
                rows = session.scalars(
                    select(JobRow)
                    .where(
                        JobRow.result.is_not(None),
                        func.json_extract(JobRow.result, "$.relative_path").is_(None),
                    )
                    .order_by(JobRow.created_at.asc())
                    .limit(safe_batch_size)
                ).all()

                if not rows:
                    break

                for row in rows:
                    payload = dict(row.result or {})
                    record = artifact_store.save_json(
                        row.id,
                        kind="result",
                        payload=payload,
                        filename="result.json",
                    )
                    metadata = record.to_dict()
                    metadata["segment_count"] = ArtifactStore.segment_count(payload)
                    files = dict(row.files or {})
                    files["json"] = record.relative_path
                    row.result = metadata
                    row.files = files
                    row.updated_at = utc_datetime()
                    migrated += 1

        return migrated

    def create(self, job: WebJob) -> WebJob:
        with self.session_factory.begin() as session:
            existing = session.get(JobRow, job.id)
            if existing is not None:
                raise ValueError(f"Job already exists: {job.id}")

            row = self._row_from_job(job)
            session.add(row)
            session.flush()
            self._add_event_row(session, job.id, "created", job.progress_message or "Queued")

        return job

    def upsert(self, job: WebJob) -> WebJob:
        with self.session_factory.begin() as session:
            existing = session.get(JobRow, job.id)
            job.updated_at = utc_now()

            if existing is None:
                session.add(self._row_from_job(job))
            else:
                self._apply_job_to_row(existing, job)

            self._add_event_row(session, job.id, "upsert", job.progress_message or job.status)

        return job

    def get(self, job_id: str) -> WebJob | None:
        with self.session_factory() as session:
            row = session.get(JobRow, job_id)
            return self._job_from_row(row) if row is not None else None

    def update(self, job_id: str, **fields: Any) -> WebJob | None:
        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)

            if row is None:
                return None

            allowed = {
                "status",
                "original_filename",
                "uploaded_path",
                "profile",
                "language",
                "device",
                "engine",
                "progress_message",
                "error",
                "result",
                "files",
                "settings",
            }

            for key, value in fields.items():
                if key == "uploaded_path":
                    row.file_path = str(value)
                elif key in allowed and hasattr(row, key):
                    setattr(row, key, value)

            row.updated_at = utc_datetime()

            stage = str(fields.get("status") or fields.get("stage") or "update")
            message = str(fields.get("progress_message") or fields.get("error") or stage)
            self._add_event_row(session, job_id, stage, message)
            session.flush()
            return self._job_from_row(row)

    def list(self, limit: int = 100) -> list[WebJob]:
        """Return a lightweight collection projection without loading result JSON."""

        safe_limit = max(1, int(limit))
        segment_count = func.coalesce(
            func.json_extract(JobRow.result, "$.segment_count"),
            0,
        ).label("segment_count")
        has_result = JobRow.result.is_not(None).label("has_result")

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
                    segment_count,
                    has_result,
                )
                .order_by(JobRow.created_at.desc())
                .limit(safe_limit)
            ).all()

        return [
            WebJob(
                id=row.id,
                status=row.status,
                original_filename=row.original_filename,
                uploaded_path=row.file_path,
                created_at=_format_datetime(row.created_at),
                updated_at=_format_datetime(row.updated_at),
                profile=row.profile,
                language=row.language,
                device=row.device,
                engine=row.engine,
                progress_message=row.progress_message,
                error=row.error,
                result={"segment_count": int(row.segment_count or 0)} if row.has_result else None,
            )
            for row in rows
        ]

    def delete(self, job_id: str) -> bool:
        """Mark a job for asynchronous physical deletion.

        API delete is intentionally two-phase: route handlers should not remove
        files while a worker may still hold file descriptors. The background GC
        worker later removes filesystem artifacts and calls purge_job_row().
        """

        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                return False

            settings = dict(row.settings or {})
            deletion = dict(settings.get("deletion") or {})
            deletion.setdefault("previous_status", row.status)
            deletion["requested_at"] = _format_datetime(utc_datetime())
            settings["deletion"] = deletion

            row.status = "pending_deletion"
            row.progress_message = "Pending deletion"
            row.error = None
            row.settings = settings
            row.updated_at = utc_datetime()
            self._add_event_row(session, job_id, "pending_deletion", "Job marked for background deletion")
            session.flush()
            return True

    def list_pending_deletion(self, *, older_than_seconds: float = 0.0, limit: int = 50) -> list[WebJob]:
        cutoff = utc_datetime().timestamp() - max(0.0, float(older_than_seconds))
        with self.session_factory() as session:
            rows = session.scalars(
                select(JobRow)
                .where(JobRow.status == "pending_deletion")
                .order_by(JobRow.updated_at.asc())
                .limit(max(1, int(limit)))
            ).all()
            return [self._job_from_row(row) for row in rows if row.updated_at.timestamp() <= cutoff]

    def purge_job_row(self, job_id: str) -> bool:
        """Physically remove a job row after filesystem GC succeeded."""

        with self.session_factory.begin() as session:
            result = session.execute(delete(JobRow).where(JobRow.id == job_id))
            return bool(result.rowcount)

    def cancel_job(self, job_id: str) -> WebJob | None:
        """Cancel a queued/running job without deleting its history.

        Hard cancellation is immediate for queued jobs because the worker has not
        claimed them yet. For processing/running jobs this records a durable
        cancellation request by moving the row to ``cancelled``; the current
        local worker checks this state at safe boundaries and avoids overwriting
        the user's decision with a later completed/failed result.
        """

        with self.session_factory.begin() as session:
            row = session.get(JobRow, job_id)

            if row is None:
                return None

            if row.status in {"done", "completed", "failed", "cancelled"}:
                return self._job_from_row(row)

            row.status = "cancelled"
            row.progress_message = "Cancelled by user"
            row.error = None
            row.updated_at = utc_datetime()
            self._add_event_row(session, job_id, "cancelled", "Job cancelled by user")
            session.flush()
            return self._job_from_row(row)

    def retry_job(self, job_id: str, new_job_id: str) -> WebJob | None:
        """Create a fresh queued job from a failed/cancelled source job.

        The original row and its events remain immutable for auditing. The new
        row reuses the uploaded media path and saved worker settings, but starts
        with empty result/files/error state and a new primary key.
        """

        with self.session_factory.begin() as session:
            source = session.get(JobRow, job_id)

            if source is None or source.status not in {"failed", "cancelled"}:
                return None

            if session.get(JobRow, new_job_id) is not None:
                raise ValueError(f"Job already exists: {new_job_id}")

            now = utc_datetime()
            settings = dict(source.settings or {})
            retry_history = list(settings.get("retry_history") or [])
            retry_history.append({"source_job_id": source.id, "created_at": _format_datetime(now)})
            settings["retry_of"] = source.id
            settings["retry_history"] = retry_history

            row = JobRow(
                id=new_job_id,
                status="queued",
                created_at=now,
                updated_at=now,
                file_path=source.file_path,
                params=dict(source.params or {}),
                original_filename=source.original_filename,
                profile=source.profile,
                language=source.language,
                device=source.device,
                engine=source.engine,
                progress_message=f"Queued retry from job {source.id}",
                error=None,
                result=None,
                files={},
                settings=settings,
            )
            row.params = self._params_from_job(self._job_from_row(row))
            session.add(row)
            session.flush()
            self._add_event_row(session, new_job_id, "created", f"Retry queued from job {source.id}")
            self._add_event_row(session, source.id, "retry", f"Retry created as job {new_job_id}")
            session.flush()
            return self._job_from_row(row)

    def add_event(self, job_id: str, stage: str, message: str) -> JobEvent:
        with self.session_factory.begin() as session:
            row = self._add_event_row(session, job_id, stage, message)
            session.flush()
            return self._event_from_row(row)

    def add_metrics(
        self,
        job_id: str,
        *,
        execution_time: float | None = None,
        chunks_processed: int | None = None,
    ) -> JobMetrics:
        with self.session_factory.begin() as session:
            row = JobMetricRow(
                job_id=job_id,
                execution_time=execution_time,
                chunks_processed=chunks_processed,
                created_at=utc_datetime(),
            )
            session.add(row)
            session.flush()
            return self._metrics_from_row(row)

    def list_events(self, job_id: str, limit: int = 100) -> list[JobEvent]:
        with self.session_factory() as session:
            rows = session.scalars(
                select(JobEventRow)
                .where(JobEventRow.job_id == job_id)
                .order_by(JobEventRow.timestamp.desc())
                .limit(max(1, int(limit)))
            ).all()
            return [self._event_from_row(row) for row in rows]

    def get_next_queued(self) -> WebJob | None:
        """Return the oldest queued job.

        This is not used by Sprint 1/2 routes yet, but keeps the repository ready
        for Phase 3's local worker loop without changing the persistence API.
        """

        with self.session_factory() as session:
            row = session.scalars(
                select(JobRow).where(JobRow.status == "queued").order_by(JobRow.created_at.asc()).limit(1)
            ).first()
            return self._job_from_row(row) if row is not None else None

    def claim_next_queued(self, *, worker_id: str = "local") -> WebJob | None:
        """Atomically mark the oldest queued job as processing.

        SQLite does not provide the same row-locking semantics as PostgreSQL, but
        the transaction is sufficient for the single-process local worker planned
        in Phase 3. PostgreSQL can later implement SELECT ... FOR UPDATE SKIP LOCKED.
        """

        with self.session_factory.begin() as session:
            row = session.scalars(
                select(JobRow).where(JobRow.status == "queued").order_by(JobRow.created_at.asc()).limit(1)
            ).first()

            if row is None:
                return None

            row.status = "processing"
            row.progress_message = f"Claimed by {worker_id}"
            row.updated_at = utc_datetime()
            self._add_event_row(session, row.id, "processing", row.progress_message)
            session.flush()
            return self._job_from_row(row)

    def mark_stale_running_as_failed(self, *, older_than_seconds: int) -> int:
        """Fail running jobs that were abandoned by a crashed local process."""

        cutoff = utc_datetime().timestamp() - max(0, older_than_seconds)
        failed = 0

        with self.session_factory.begin() as session:
            rows = session.scalars(select(JobRow).where(JobRow.status.in_(["running", "processing"]))).all()

            for row in rows:
                if row.updated_at.timestamp() >= cutoff:
                    continue
                row.status = "failed"
                row.error = "Job was abandoned by a previous process."
                row.progress_message = "Failed: abandoned job"
                row.updated_at = utc_datetime()
                self._add_event_row(session, row.id, "failed", row.error)
                failed += 1

        return failed

    def _row_from_job(self, job: WebJob) -> JobRow:
        return JobRow(
            id=job.id,
            status=job.status,
            created_at=_parse_datetime(job.created_at),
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
            result=job.result,
            files=job.files or {},
            settings=job.settings or {},
        )

    def _apply_job_to_row(self, row: JobRow, job: WebJob) -> None:
        row.status = job.status
        row.created_at = _parse_datetime(job.created_at)
        row.updated_at = _parse_datetime(job.updated_at)
        row.file_path = job.uploaded_path
        row.params = self._params_from_job(job)
        row.original_filename = job.original_filename
        row.profile = job.profile
        row.language = job.language
        row.device = job.device
        row.engine = job.engine
        row.progress_message = job.progress_message
        row.error = job.error
        row.result = job.result
        row.files = job.files or {}
        row.settings = job.settings or {}

    def _job_from_row(self, row: JobRow) -> WebJob:
        return WebJob(
            id=row.id,
            status=row.status,
            original_filename=row.original_filename,
            uploaded_path=row.file_path,
            created_at=_format_datetime(row.created_at),
            updated_at=_format_datetime(row.updated_at),
            profile=row.profile,
            language=row.language,
            device=row.device,
            engine=row.engine,
            progress_message=row.progress_message,
            error=row.error,
            result=dict(row.result) if row.result else None,
            files=dict(row.files or {}),
            settings=dict(row.settings or {}),
        )

    def _params_from_job(self, job: WebJob) -> dict[str, Any]:
        return {
            "profile": job.profile,
            "language": job.language,
            "device": job.device,
            "engine": job.engine,
            "settings": job.settings or {},
            "original_filename": job.original_filename,
        }

    def _add_event_row(self, session: Session, job_id: str, stage: str, message: str) -> JobEventRow:
        row = JobEventRow(
            job_id=job_id,
            stage=str(stage)[:128] or "event",
            message=str(message),
            timestamp=utc_datetime(),
        )
        session.add(row)
        return row

    def _event_from_row(self, row: JobEventRow) -> JobEvent:
        return JobEvent(
            id=row.id,
            job_id=row.job_id,
            stage=row.stage,
            message=row.message,
            timestamp=_format_datetime(row.timestamp),
        )

    def _metrics_from_row(self, row: JobMetricRow) -> JobMetrics:
        return JobMetrics(
            id=row.id,
            job_id=row.job_id,
            execution_time=row.execution_time,
            chunks_processed=row.chunks_processed,
            created_at=_format_datetime(row.created_at),
        )


class InMemoryJobRepository(JobRepository):
    """Small test double for repository-level tests and fast local unit tests."""

    def __init__(self) -> None:
        self._jobs: dict[str, WebJob] = {}
        self._events: list[JobEvent] = []
        self._metrics: list[JobMetrics] = []

    def create(self, job: WebJob) -> WebJob:
        if job.id in self._jobs:
            raise ValueError(f"Job already exists: {job.id}")
        self._jobs[job.id] = job
        return job

    def upsert(self, job: WebJob) -> WebJob:
        job.updated_at = utc_now()
        self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> WebJob | None:
        return self._jobs.get(job_id)

    def update(self, job_id: str, **fields: Any) -> WebJob | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        for key, value in fields.items():
            if key == "uploaded_path":
                job.uploaded_path = str(value)
            elif hasattr(job, key):
                setattr(job, key, value)
        job.updated_at = utc_now()
        return job

    def list(self, limit: int = 100) -> list[WebJob]:
        return sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)[:limit]

    def delete(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        job.status = "pending_deletion"
        job.progress_message = "Pending deletion"
        job.updated_at = utc_now()
        return True

    def list_pending_deletion(self, *, older_than_seconds: float = 0.0, limit: int = 50) -> list[WebJob]:
        del older_than_seconds
        pending = [job for job in self._jobs.values() if job.status == "pending_deletion"]
        return sorted(pending, key=lambda item: item.updated_at)[: max(1, int(limit))]

    def purge_job_row(self, job_id: str) -> bool:
        removed = self._jobs.pop(job_id, None)
        if removed is None:
            return False
        self._events = [event for event in self._events if event.job_id != job_id]
        self._metrics = [metric for metric in self._metrics if metric.job_id != job_id]
        return True

    def cancel_job(self, job_id: str) -> WebJob | None:
        job = self._jobs.get(job_id)

        if job is None:
            return None

        if job.status not in {"done", "completed", "failed", "cancelled"}:
            job.status = "cancelled"
            job.progress_message = "Cancelled by user"
            job.error = None
            job.updated_at = utc_now()
            self.add_event(job_id, "cancelled", "Job cancelled by user")

        return job

    def retry_job(self, job_id: str, new_job_id: str) -> WebJob | None:
        source = self._jobs.get(job_id)

        if source is None or source.status not in {"failed", "cancelled"}:
            return None

        now = utc_now()
        settings = dict(source.settings or {})
        retry_history = list(settings.get("retry_history") or [])
        retry_history.append({"source_job_id": source.id, "created_at": now})
        settings["retry_of"] = source.id
        settings["retry_history"] = retry_history

        job = WebJob(
            id=new_job_id,
            status="queued",
            original_filename=source.original_filename,
            uploaded_path=source.uploaded_path,
            created_at=now,
            updated_at=now,
            profile=source.profile,
            language=source.language,
            device=source.device,
            engine=source.engine,
            progress_message=f"Queued retry from job {source.id}",
            settings=settings,
        )
        self._jobs[new_job_id] = job
        self.add_event(new_job_id, "created", f"Retry queued from job {source.id}")
        self.add_event(source.id, "retry", f"Retry created as job {new_job_id}")
        return job

    def add_event(self, job_id: str, stage: str, message: str) -> JobEvent:
        event = JobEvent(len(self._events) + 1, job_id, stage, message, utc_now())
        self._events.append(event)
        return event

    def add_metrics(
        self,
        job_id: str,
        *,
        execution_time: float | None = None,
        chunks_processed: int | None = None,
    ) -> JobMetrics:
        metrics = JobMetrics(len(self._metrics) + 1, job_id, execution_time, chunks_processed)
        self._metrics.append(metrics)
        return metrics

    def list_events(self, job_id: str, limit: int = 100) -> list[JobEvent]:
        return [event for event in self._events if event.job_id == job_id][-limit:]

    def claim_next_queued(self, *, worker_id: str = "local") -> WebJob | None:
        queued = sorted(
            (job for job in self._jobs.values() if job.status == "queued"),
            key=lambda item: item.created_at,
        )

        if not queued:
            return None

        job = queued[0]
        job.status = "processing"
        job.progress_message = f"Claimed by {worker_id}"
        job.updated_at = utc_now()
        self.add_event(job.id, "processing", job.progress_message)
        return job

    def mark_stale_running_as_failed(self, *, older_than_seconds: int) -> int:
        return 0
