from __future__ import annotations

from app.storage.repository import JobRepository, SQLiteJobRepository, WebJob, utc_now

# Backward-compatible alias for older imports. The old implementation stored
# jobs in .temp/web_jobs/jobs.json; Sprint 1/2 uses SQLite instead.
LocalJobStore = SQLiteJobRepository

__all__ = ["JobRepository", "SQLiteJobRepository", "LocalJobStore", "WebJob", "utc_now"]
