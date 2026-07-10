from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class StrictResponseModel(BaseModel):
    """Base response model that rejects accidental contract expansion."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class JobSummaryResponse(StrictResponseModel):
    """Lightweight job projection used by collection endpoints."""

    id: str
    status: str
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
    is_completed: bool
    is_active: bool
    media_url: str
    status_url: str
    result_url: str | None = None


class JobDetailResponse(JobSummaryResponse):
    """Single-job API projection without raw ORM or filesystem paths."""

    events_url: str
    files: dict[str, str] = Field(default_factory=dict)


class JobListResponse(StrictResponseModel):
    """Strict wrapper for job collection responses."""

    jobs: list[JobSummaryResponse]
