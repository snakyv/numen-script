from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.storage.job_lifecycle import JobStatus


class StrictResponseModel(BaseModel):
    """Base response model that rejects accidental contract expansion."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class JobRunResponse(StrictResponseModel):
    """One durable worker attempt belonging to a job."""

    id: str
    attempt_number: int = Field(ge=1)
    status: JobStatus
    worker_id: str | None = None
    created_at: str
    claimed_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    heartbeat_at: str | None = None
    lease_expires_at: str | None = None
    progress_stage: str
    progress_percent: int | None = Field(default=None, ge=0, le=100)
    progress_message: str
    error_code: str | None = None
    error_message: str | None = None
    plan_version: str | None = None
    planner_version: str | None = None
    plan_hash: str | None = None
    input_fingerprint: str | None = None
    execution_plan_artifact_id: str | None = None
    resume_from_run_id: str | None = None
    recovery_reason: str | None = None
    reused_chunks: int = Field(default=0, ge=0)
    reused_audio_seconds: float = Field(default=0.0, ge=0.0)
    resumed_from_chunk: int | None = Field(default=None, ge=1)
    fresh_start_reason: str | None = None
    fallback_from_run_id: str | None = None
    fallback_reason: str | None = None
    fallback_step: int | None = Field(default=None, ge=1)
    runtime_overrides: dict[str, object] = Field(default_factory=dict)
    resource_evidence: dict[str, object] = Field(default_factory=dict)


class ArtifactSummaryResponse(StrictResponseModel):
    """Frontend-safe artifact metadata without filesystem paths."""

    id: str
    kind: str
    media_type: str
    size_bytes: int | None = Field(default=None, ge=0)
    sha256: str | None = None
    schema_version: int = Field(ge=1)
    created_at: str
    download_url: str


class JobSummaryResponse(StrictResponseModel):
    """Lightweight job projection used by collection endpoints."""

    id: str
    status: JobStatus
    original_filename: str
    created_at: str
    updated_at: str
    profile: str
    language: str
    device: str
    engine: str
    progress_message: str
    error: str | None = None
    segment_count: int = Field(default=0, ge=0)
    active_run_id: str | None = None
    attempt_number: int = Field(default=1, ge=1)
    is_completed: bool
    is_active: bool
    media_url: str
    status_url: str
    result_url: str | None = None


class JobDetailResponse(JobSummaryResponse):
    """Single-job API projection with lifecycle and artifact metadata."""

    events_url: str
    runs_url: str
    files: dict[str, str] = Field(default_factory=dict)
    active_run: JobRunResponse | None = None
    artifacts: list[ArtifactSummaryResponse] = Field(default_factory=list)


class JobListResponse(StrictResponseModel):
    """Strict wrapper for job collection responses."""

    jobs: list[JobSummaryResponse]


class JobRunsResponse(StrictResponseModel):
    """Attempt history for a single job."""

    job_id: str
    active_run_id: str | None = None
    runs: list[JobRunResponse]


class JobEventResponse(StrictResponseModel):
    """One frontend-safe lifecycle event."""

    id: int | None = None
    job_id: str
    run_id: str | None = None
    stage: str
    stage_label: str
    state: str
    message: str
    timestamp: str
    timestamp_display: str
    is_traceback: bool


class JobEventsResponse(StrictResponseModel):
    """Ordered event timeline for a job."""

    job_id: str
    status: JobStatus
    count: int = Field(ge=0)
    events: list[JobEventResponse]


class JobActionResponse(StrictResponseModel):
    """Successful lifecycle action that returns the updated lightweight job."""

    job_id: str
    status: JobStatus
    job: JobSummaryResponse
    events_url: str


class JobRetryResponse(JobActionResponse):
    """Successful retry action with the newly queued run identity."""

    previous_run_id: str | None = None
    run_id: str
    attempt_number: int = Field(ge=2)
    job_url: str
    status_url: str
    runs_url: str


class JobDeletionResponse(StrictResponseModel):
    """Acknowledgement that a job entered background deletion."""

    job_id: str
    status: JobStatus
