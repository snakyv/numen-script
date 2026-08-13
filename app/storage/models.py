from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    """Declarative base for the durable local storage schema."""


class JobRow(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    original_filename: Mapped[str] = mapped_column(Text, nullable=False)
    profile: Mapped[str] = mapped_column(String(64), default="balanced", nullable=False)
    language: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    device: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    engine: Mapped[str] = mapped_column(String(32), default="profile", nullable=False)
    progress_message: Mapped[str] = mapped_column(Text, default="Queued", nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    settings: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Stage 1 compatibility mirrors. They contain only lightweight metadata after
    # migration; job_runs and artifacts are the authoritative Stage 2 records.
    legacy_result: Mapped[dict[str, Any] | None] = mapped_column("result", JSON, nullable=True)
    legacy_files: Mapped[dict[str, str]] = mapped_column("files", JSON, default=dict, nullable=False)

    active_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    final_result_artifact_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    segment_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
    )

    runs: Mapped[list[JobRunRow]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    artifacts: Mapped[list[ArtifactRow]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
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


class JobRunRow(Base):
    __tablename__ = "job_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed', "
            "'cancelling', 'cancelled', 'pending_deletion')",
            name="ck_job_runs_status",
        ),
        UniqueConstraint("job_id", "attempt_number", name="uq_job_runs_job_attempt"),
        Index("ix_job_runs_status_lease", "status", "lease_expires_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    worker_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=True,
    )
    progress_stage: Mapped[str] = mapped_column(String(128), default="queued", nullable=False)
    progress_percent: Mapped[int | None] = mapped_column(Integer, nullable=True)
    progress_message: Mapped[str] = mapped_column(Text, default="Queued", nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    plan_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    planner_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    plan_hash: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    input_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    execution_plan_artifact_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    resume_from_run_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    recovery_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reused_chunks: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    reused_audio_seconds: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        server_default="0",
        nullable=False,
    )
    resumed_from_chunk: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fresh_start_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)
    fallback_from_run_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    fallback_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)
    fallback_step: Mapped[int | None] = mapped_column(Integer, nullable=True)
    runtime_overrides: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        server_default="{}",
        nullable=False,
    )
    resource_evidence: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        server_default="{}",
        nullable=False,
    )

    job: Mapped[JobRow] = relationship(back_populates="runs")
    artifacts: Mapped[list[ArtifactRow]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ArtifactRow(Base):
    __tablename__ = "artifacts"
    __table_args__ = (
        UniqueConstraint("run_id", "kind", name="uq_artifacts_run_kind"),
        UniqueConstraint("relative_path", name="uq_artifacts_relative_path"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    run_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("job_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    kind: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)
    media_type: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    schema_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    job: Mapped[JobRow] = relationship(back_populates="artifacts")
    run: Mapped[JobRunRow] = relationship(back_populates="artifacts")


class JobEventRow(Base):
    __tablename__ = "job_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    run_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("job_runs.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    stage: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)

    job: Mapped[JobRow] = relationship(back_populates="events")


class JobMetricRow(Base):
    __tablename__ = "job_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    run_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("job_runs.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    execution_time: Mapped[float | None] = mapped_column(Float, nullable=True)
    chunks_processed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)

    job: Mapped[JobRow] = relationship(back_populates="metrics")


class TranscriptDocumentRow(Base):
    __tablename__ = "transcript_documents"
    __table_args__ = (
        CheckConstraint("revision >= 1", name="ck_transcript_documents_revision"),
        CheckConstraint("payload_size_bytes >= 0", name="ck_transcript_documents_payload_size"),
    )

    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        primary_key=True,
    )
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    payload_compressed: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    payload_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    source_result_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)


class TranscriptRevisionRow(Base):
    __tablename__ = "transcript_revisions"
    __table_args__ = (
        CheckConstraint("revision >= 1", name="ck_transcript_revisions_revision"),
        CheckConstraint("payload_size_bytes >= 0", name="ck_transcript_revisions_payload_size"),
        UniqueConstraint(
            "job_id",
            "mutation_id",
            name="uq_transcript_revisions_job_mutation",
        ),
        Index(
            "ix_transcript_revisions_job_created",
            "job_id",
            "created_at",
        ),
    )

    job_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("transcript_documents.job_id", ondelete="CASCADE"),
        primary_key=True,
    )
    revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    payload_compressed: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    payload_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    parent_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    parent_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    mutation_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reason: Mapped[str] = mapped_column(String(32), nullable=False)
    restored_from_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
