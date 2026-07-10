from __future__ import annotations

from enum import StrEnum


class JobStatus(StrEnum):
    """Canonical lifecycle states shared by jobs and execution attempts."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    PENDING_DELETION = "pending_deletion"


ACTIVE_JOB_STATUSES = frozenset({JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.CANCELLING})
TERMINAL_JOB_STATUSES = frozenset({JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED})

_ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset(
        {
            JobStatus.RUNNING,
            JobStatus.CANCELLED,
            JobStatus.PENDING_DELETION,
        }
    ),
    JobStatus.RUNNING: frozenset(
        {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLING,
        }
    ),
    JobStatus.CANCELLING: frozenset(
        {
            JobStatus.CANCELLED,
            JobStatus.FAILED,
        }
    ),
    JobStatus.COMPLETED: frozenset({JobStatus.PENDING_DELETION}),
    JobStatus.FAILED: frozenset({JobStatus.QUEUED, JobStatus.PENDING_DELETION}),
    JobStatus.CANCELLED: frozenset({JobStatus.QUEUED, JobStatus.PENDING_DELETION}),
    JobStatus.PENDING_DELETION: frozenset(),
}

_LEGACY_STATUS_MAP: dict[str, JobStatus] = {
    "processing": JobStatus.RUNNING,
    "done": JobStatus.COMPLETED,
}


class InvalidJobTransitionError(ValueError):
    """Raised when code attempts an illegal lifecycle transition."""


def normalize_job_status(value: str | JobStatus) -> JobStatus:
    """Convert a persisted or legacy status into the canonical enum."""

    if isinstance(value, JobStatus):
        return value

    normalized = str(value).strip().lower()
    normalized_status = _LEGACY_STATUS_MAP.get(normalized, normalized)
    try:
        return JobStatus(normalized_status)
    except ValueError as exc:
        raise ValueError(f"Unknown job status: {value!r}") from exc


def can_transition(current: str | JobStatus, target: str | JobStatus) -> bool:
    """Return whether ``current`` may move to ``target``."""

    source = normalize_job_status(current)
    destination = normalize_job_status(target)
    return source == destination or destination in _ALLOWED_TRANSITIONS[source]


def require_transition(current: str | JobStatus, target: str | JobStatus) -> JobStatus:
    """Validate and return the canonical target status."""

    source = normalize_job_status(current)
    destination = normalize_job_status(target)
    if source != destination and destination not in _ALLOWED_TRANSITIONS[source]:
        raise InvalidJobTransitionError(f"Illegal job transition: {source.value} -> {destination.value}")
    return destination
