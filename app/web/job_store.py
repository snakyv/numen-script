from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class WebJob:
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


class LocalJobStore:
    """
    Локальное файловое хранилище задач.

    Сейчас задачи сохраняются в .temp/web_jobs/jobs.json.
    В будущем этот класс можно заменить на PostgreSQL-репозиторий,
    не переписывая HTML-шаблоны и routes.py.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._jobs: dict[str, WebJob] = {}

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        if not self.db_path.exists():
            return

        try:
            payload = json.loads(self.db_path.read_text(encoding="utf-8"))
            for raw in payload.get("jobs", []):
                job = WebJob(**raw)
                self._jobs[job.id] = job
        except Exception:
            self._jobs = {}

    def _save(self) -> None:
        payload = {
            "jobs": [job.to_dict() for job in self._jobs.values()]
        }

        tmp_path = self.db_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self.db_path)

    def create(self, job: WebJob) -> WebJob:
        with self._lock:
            if job.id in self._jobs:
                raise ValueError(f"Job already exists: {job.id}")

            self._jobs[job.id] = job
            self._save()
            return job

    def upsert(self, job: WebJob) -> WebJob:
        with self._lock:
            job.updated_at = utc_now()
            self._jobs[job.id] = job
            self._save()
            return job

    def get(self, job_id: str) -> WebJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **fields: Any) -> WebJob | None:
        with self._lock:
            job = self._jobs.get(job_id)

            if job is None:
                return None

            for key, value in fields.items():
                if hasattr(job, key):
                    setattr(job, key, value)

            job.updated_at = utc_now()
            self._save()
            return job

    def list(self, limit: int = 100) -> list[WebJob]:
        with self._lock:
            jobs = sorted(
                self._jobs.values(),
                key=lambda item: item.created_at,
                reverse=True,
            )
            return jobs[:limit]

    def delete(self, job_id: str) -> bool:
        with self._lock:
            if job_id not in self._jobs:
                return False

            del self._jobs[job_id]
            self._save()
            return True