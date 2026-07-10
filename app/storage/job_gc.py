from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import AppConfig
from app.storage.artifact_store import ArtifactStore, ArtifactStoreError
from app.storage.repository import JobRepository, WebJob


@dataclass(slots=True)
class JobGCReport:
    job_id: str
    deleted_paths: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    purged_row: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "deleted_paths": list(self.deleted_paths),
            "errors": list(self.errors),
            "purged_row": self.purged_row,
        }


def _resolve_existing(path_value: str | Path | None) -> Path | None:
    if not path_value:
        return None
    try:
        path = Path(path_value).expanduser().resolve()
    except Exception:
        return None
    return path if path.exists() else None


def _safe_under(path: Path, roots: list[Path]) -> bool:
    try:
        resolved = path.resolve()
    except Exception:
        return False
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def _candidate_paths(job: WebJob, config: AppConfig) -> list[Path]:
    roots = [config.temp_dir, config.output_dir]
    candidates: list[Path] = []

    upload_file = _resolve_existing(job.uploaded_path)
    if upload_file is not None:
        # Uploaded web media is stored under .temp/web_uploads/<job_id>/<file>.
        # Delete the job directory rather than only the file when it is safely
        # inside TEMP_DIR, otherwise delete only the uploaded file.
        upload_parent = upload_file.parent
        candidates.append(upload_parent if _safe_under(upload_parent, roots) else upload_file)

    def add_artifact(value: Any) -> None:
        path = _resolve_existing(value)
        if path is None:
            return
        if _safe_under(path, [config.output_dir]) or _safe_under(path, [config.temp_dir]):
            candidates.append(path.parent if path.is_file() else path)

    for value in (job.files or {}).values():
        add_artifact(value)

    result = job.result or {}
    if isinstance(result, dict):
        for key in ("prepared_audio_path", "browser_media_path"):
            add_artifact(result.get(key))
        settings = result.get("settings") or {}
        if isinstance(settings, dict):
            add_artifact(settings.get("manifest_path"))
            audio_prep = settings.get("audio_preparation") or {}
            if isinstance(audio_prep, dict):
                add_artifact(audio_prep.get("prepared_audio_path"))
                add_artifact(audio_prep.get("browser_media_path"))

    settings = job.settings or {}
    if isinstance(settings, dict):
        add_artifact(settings.get("manifest_path"))

    # Deduplicate while keeping deeper paths from causing double-removal errors.
    unique: dict[str, Path] = {}
    for path in candidates:
        try:
            resolved = path.resolve()
        except Exception:
            continue
        if _safe_under(resolved, roots):
            unique[str(resolved)] = resolved

    # Remove children before parents; ignore missing paths during actual delete.
    return sorted(unique.values(), key=lambda p: len(p.parts), reverse=True)


def collect_pending_deletion_job(
    job: WebJob,
    repository: JobRepository,
    config: AppConfig,
    artifact_store: ArtifactStore | None = None,
) -> JobGCReport:
    report = JobGCReport(job_id=job.id)

    if artifact_store is not None:
        try:
            artifact_directory = artifact_store.job_directory(job.id, create=False)
            if artifact_store.delete_job(job.id):
                report.deleted_paths.append(str(artifact_directory))
        except ArtifactStoreError as exc:
            report.errors.append(f"artifact_store:{job.id}: {exc}")
    for path in _candidate_paths(job, config):
        try:
            if not path.exists():
                continue
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
            report.deleted_paths.append(str(path))
        except Exception as exc:
            report.errors.append(f"{path}: {exc}")

    if not report.errors:
        report.purged_row = repository.purge_job_row(job.id)
    return report


async def run_pending_deletion_gc_once(
    repository: JobRepository,
    config: AppConfig,
    logger: logging.Logger | None = None,
    artifact_store: ArtifactStore | None = None,
) -> list[JobGCReport]:
    logger = logger or logging.getLogger(__name__)
    jobs = repository.list_pending_deletion(
        older_than_seconds=float(config.job_gc_pending_min_age_seconds),
        limit=25,
    )
    reports: list[JobGCReport] = []
    for job in jobs:
        report = await asyncio.to_thread(
            collect_pending_deletion_job,
            job,
            repository,
            config,
            artifact_store,
        )
        reports.append(report)
        if report.errors:
            logger.warning("Job GC failed partially: %s", report.to_dict())
        else:
            logger.info("Job GC completed: %s", report.to_dict())
    return reports


async def pending_deletion_gc_loop(
    repository: JobRepository,
    config: AppConfig,
    logger: logging.Logger | None = None,
    artifact_store: ArtifactStore | None = None,
) -> None:
    logger = logger or logging.getLogger(__name__)
    while True:
        try:
            await run_pending_deletion_gc_once(repository, config, logger, artifact_store)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Pending-deletion GC iteration failed")
        await asyncio.sleep(max(1.0, float(config.job_gc_interval_seconds)))


async def cancel_task(task: asyncio.Task[Any] | None) -> None:
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
