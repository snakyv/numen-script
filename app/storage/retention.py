from __future__ import annotations

import shutil
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CleanupReport:
    """Result of a storage cleanup pass.

    The report is deliberately simple and serializable. It can be printed by the
    CLI today and later persisted into job_events or observability logs without
    changing the cleanup API.
    """

    scanned: int = 0
    deleted_files: int = 0
    deleted_dirs: int = 0
    deleted_bytes: int = 0
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def deleted_items(self) -> int:
        return self.deleted_files + self.deleted_dirs

    def merge(self, other: CleanupReport) -> CleanupReport:
        self.scanned += other.scanned
        self.deleted_files += other.deleted_files
        self.deleted_dirs += other.deleted_dirs
        self.deleted_bytes += other.deleted_bytes
        self.skipped.extend(other.skipped)
        self.errors.extend(other.errors)
        return self

    def to_dict(self) -> dict[str, object]:
        return {
            "scanned": self.scanned,
            "deleted_files": self.deleted_files,
            "deleted_dirs": self.deleted_dirs,
            "deleted_items": self.deleted_items,
            "deleted_bytes": self.deleted_bytes,
            "skipped": list(self.skipped),
            "errors": list(self.errors),
        }


def _now() -> float:
    return time.time()


def _is_old_enough(path: Path, cutoff_timestamp: float) -> bool:
    try:
        return path.stat().st_mtime < cutoff_timestamp
    except OSError:
        return False


def _path_size(path: Path) -> int:
    """Best-effort size calculation that never raises."""

    try:
        if path.is_file() or path.is_symlink():
            return path.stat().st_size
        if path.is_dir():
            total = 0
            for child in path.rglob("*"):
                try:
                    if child.is_file() or child.is_symlink():
                        total += child.stat().st_size
                except OSError:
                    continue
            return total
    except OSError:
        return 0
    return 0


def _safe_delete_file(path: Path, report: CleanupReport) -> None:
    size = _path_size(path)
    try:
        path.unlink()
    except FileNotFoundError:
        report.skipped.append(f"missing file: {path}")
    except PermissionError as exc:
        report.skipped.append(f"permission denied file: {path} ({exc})")
    except OSError as exc:
        # On Windows this commonly means that another process still has the file open.
        report.skipped.append(f"locked/in-use file: {path} ({exc})")
    else:
        report.deleted_files += 1
        report.deleted_bytes += size


def _safe_delete_dir(path: Path, report: CleanupReport) -> None:
    size = _path_size(path)
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        report.skipped.append(f"missing dir: {path}")
    except PermissionError as exc:
        report.skipped.append(f"permission denied dir: {path} ({exc})")
    except OSError as exc:
        # On Windows this commonly means that a child file is locked by FFmpeg/ASR/web serving.
        report.skipped.append(f"locked/in-use dir: {path} ({exc})")
    else:
        report.deleted_dirs += 1
        report.deleted_bytes += size


def _normalize_excluded_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    normalized: list[Path] = []
    for path in paths:
        try:
            normalized.append(path.resolve())
        except OSError:
            normalized.append(path.absolute())
    return tuple(normalized)


def _is_excluded(path: Path, excluded_paths: tuple[Path, ...]) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path.absolute()

    for excluded in excluded_paths:
        if resolved == excluded:
            return True
        try:
            resolved.relative_to(excluded)
            return True
        except ValueError:
            continue
    return False


def cleanup_directory_entries(
    root: Path | str,
    *,
    max_age_seconds: int,
    exclude: Iterable[Path] = (),
) -> CleanupReport:
    """Delete old direct children of ``root`` with conservative error handling.

    The function intentionally deletes only direct children of the root. This is
    safer for runtime directories because it avoids surprising recursive cleanup
    of unrelated nested paths. Directory children are removed recursively only
    after the directory itself is old enough.
    """

    report = CleanupReport()
    root_path = Path(root)

    if max_age_seconds < 0:
        raise ValueError("max_age_seconds must be >= 0")

    if not root_path.exists():
        report.skipped.append(f"missing root: {root_path}")
        return report

    if not root_path.is_dir():
        report.skipped.append(f"not a directory: {root_path}")
        return report

    cutoff = _now() - max_age_seconds
    excluded_paths = _normalize_excluded_paths(exclude)

    try:
        children = list(root_path.iterdir())
    except PermissionError as exc:
        report.errors.append(f"permission denied listing {root_path}: {exc}")
        return report
    except OSError as exc:
        report.errors.append(f"cannot list {root_path}: {exc}")
        return report

    for child in children:
        report.scanned += 1

        if _is_excluded(child, excluded_paths):
            report.skipped.append(f"excluded: {child}")
            continue

        if not _is_old_enough(child, cutoff):
            report.skipped.append(f"newer than cutoff: {child}")
            continue

        if child.is_dir() and not child.is_symlink():
            _safe_delete_dir(child, report)
        else:
            _safe_delete_file(child, report)

    return report


def cleanup_old_temp_files(
    max_age_hours: int = 48,
    *,
    temp_dir: Path | str = ".temp",
    job_db_path: Path | str | None = ".temp/web_jobs/jobs.sqlite3",
) -> CleanupReport:
    """Clean old temporary runtime data without deleting the active job DB.

    ``.temp`` contains uploads and transient media chunks, but it may also hold
    ``web_jobs/jobs.sqlite3``. The database path and its parent directory are
    excluded by default so the worker/web UI cannot lose state during cleanup.

    The function also cleans known nested temp collections such as
    ``.temp/web_uploads/<job_id>``. This avoids the common case where the
    container directory is new because a fresh upload arrived, while older job
    upload folders inside it should still be removed.
    """

    if max_age_hours < 0:
        raise ValueError("max_age_hours must be >= 0")

    root = Path(temp_dir)
    max_age_seconds = int(max_age_hours * 3600)

    exclusions: list[Path] = []
    if job_db_path is not None:
        db_path = Path(job_db_path)
        exclusions.append(db_path)
        exclusions.append(db_path.parent)

    report = cleanup_directory_entries(
        root,
        max_age_seconds=max_age_seconds,
        exclude=[*exclusions, root / "web_uploads"],
    )

    for nested in (root / "web_uploads", root / "chunks", root / "diarization"):
        nested_report = cleanup_directory_entries(
            nested,
            max_age_seconds=max_age_seconds,
            exclude=exclusions,
        )
        report.merge(nested_report)

    return report


def cleanup_old_outputs(
    max_age_days: int = 7,
    *,
    output_dir: Path | str = "output",
) -> CleanupReport:
    """Clean old exported transcription outputs.

    Output directories are removed only when the top-level job output directory
    itself is older than the cutoff. Files currently locked by the OS are skipped
    and reported instead of crashing the cleanup command.
    """

    if max_age_days < 0:
        raise ValueError("max_age_days must be >= 0")

    return cleanup_directory_entries(
        output_dir,
        max_age_seconds=int(max_age_days * 24 * 3600),
    )
