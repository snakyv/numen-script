"""Install a verified source bundle with backups and best-effort rollback."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.verify_source_bundle import MANIFEST_NAME, verify_bundle  # noqa: E402

_RESERVED = {".git", ".venv", "venv", "env", "output", "logs", ".temp"}


class InstallError(RuntimeError):
    pass


def _reject_destination_links(root: Path, relative: str) -> None:
    path = root
    parts = Path(relative).parts
    for index, component in enumerate(parts):
        path /= component
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise InstallError(f"Destination links are not permitted: {relative}")
        if index < len(parts) - 1 and path.exists() and not path.is_dir():
            raise InstallError(f"Destination parent is not a directory: {relative}")
    if path.exists() and not path.is_file():
        raise InstallError(f"Destination file conflicts with a directory: {relative}")


def _atomic_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".numen-install-", dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            with source.open("rb") as origin:
                shutil.copyfileobj(origin, destination)
            destination.flush()
            os.fsync(destination.fileno())
        shutil.copystat(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def install_bundle(project_root: Path, bundle_root: Path) -> dict:
    project = project_root.resolve(strict=True)
    bundle = bundle_root.resolve(strict=True)
    if project == bundle or project in bundle.parents or bundle in project.parents:
        raise InstallError("Extract the bundle outside the existing project first.")
    if not (project / "main.py").is_file() or not (project / "app").is_dir():
        raise InstallError("Project root must contain main.py and app/.")
    # Inspect only names before hashing. On case-insensitive filesystems,
    # main.py and MAIN.py can refer to one file with conflicting digests.
    # Validate the structure first; do not use unverified paths for file writes.
    manifest = json.loads((bundle / MANIFEST_NAME).read_text(encoding="utf-8"))
    entries = manifest.get("files") if isinstance(manifest, dict) else None
    if isinstance(entries, list):
        folded_names = {MANIFEST_NAME.casefold()}
        for entry in entries:
            name = entry.get("path") if isinstance(entry, dict) else None
            if isinstance(name, str):
                folded = name.casefold()
                if folded in folded_names:
                    raise InstallError(f"Case-insensitive destination collision: {name}")
                folded_names.add(folded)
    validation = verify_bundle(bundle)
    if not validation["valid"]:
        raise InstallError(f"Bundle integrity check failed: {validation['errors']}")
    paths = [entry["path"] for entry in manifest["files"]] + [MANIFEST_NAME]
    names = set()
    for relative in paths:
        first = relative.split("/", 1)[0].casefold()
        if first in _RESERVED or first == ".env" or (first.startswith(".env.") and first != ".env.example"):
            raise InstallError(f"Bundle attempts to overwrite private/runtime data: {relative}")
        name = relative.casefold()
        if name in names:
            raise InstallError(f"Case-insensitive destination collision: {relative}")
        names.add(name)
        _reject_destination_links(project, relative)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    backup = project.parent / f"numen-backup-{stamp}-{uuid.uuid4().hex[:8]}"
    backup.mkdir()
    existing = set()
    # No destination file is changed until every required backup succeeds.
    try:
        for relative in paths:
            target = project / relative
            if target.exists():
                saved = backup / relative
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, saved)
                existing.add(relative)
    except Exception as exc:
        raise InstallError(f"Backup failed: {type(exc).__name__}: {exc}; project files were not changed. Backup: {backup}") from exc
    applied = []
    try:
        for relative in paths:
            _reject_destination_links(project, relative)
            _atomic_copy(bundle / relative, project / relative)
            applied.append(relative)
        validation = verify_bundle(project)
        if not validation["valid"]:
            raise InstallError(f"Installed source verification failed: {validation['errors']}")
    except Exception as exc:
        rollback_errors = []
        for relative in reversed(applied):
            try:
                _reject_destination_links(project, relative)
                if relative in existing:
                    _atomic_copy(backup / relative, project / relative)
                else:
                    (project / relative).unlink(missing_ok=True)
            except Exception as restore_error:
                rollback_errors.append(f"{relative}: {restore_error}")
        message = f"Installation failed: {type(exc).__name__}: {exc}. Backup: {backup}. "
        message += f"Rollback incomplete: {rollback_errors}" if rollback_errors else "Original files restored."
        raise InstallError(message) from exc
    return {"valid": True, "installed_files": len(paths), "backup_directory": str(backup), "source_revision": manifest.get("source_revision")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--bundle-root", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = install_bundle(args.project_root, args.bundle_root)
    except (InstallError, OSError, ValueError) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
