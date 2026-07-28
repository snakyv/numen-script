from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.asr.model_source import is_immutable_model_revision
from app.evaluation.identity import directory_identity, semantic_identity, sha256_bytes, sha256_file
from app.storage.manifest import now_utc_iso

_TRACKED_PACKAGES = (
    "faster-whisper",
    "ctranslate2",
    "torch",
    "whisperx",
    "pyannote.audio",
    "pyannote.metrics",
    "meeteval",
    "numpy",
    "jiwer",
    "pydantic",
    "fastapi",
)
_SOURCE_SUFFIXES = frozenset({".py", ".toml", ".ini", ".json", ".md", ".txt", ".ps1", ".html", ".css", ".js"})
_SOURCE_DIRECTORIES = ("app", "migrations", "scripts", "tests")
_SOURCE_ROOT_FILES = (
    "main.py",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "alembic.ini",
)


def calculate_model_identity(
    packages: dict[str, str | None],
    *,
    model_identifier: str | None = None,
    model_revision: str | None,
    model_files_sha256: str | None,
) -> str:
    """Return the exact model identity linked into release evidence."""

    payload = {
        "model_revision": model_revision,
        "model_files_sha256": model_files_sha256,
        "faster_whisper": packages.get("faster-whisper"),
        "ctranslate2": packages.get("ctranslate2"),
        "torch": packages.get("torch"),
        "whisperx": packages.get("whisperx"),
        "pyannote_audio": packages.get("pyannote.audio"),
    }
    # Preserve verification compatibility for historical non-release evidence,
    # while every new release run requires and hashes the explicit identifier.
    if model_identifier:
        payload["model_identifier"] = model_identifier
    return semantic_identity(payload)


@dataclass(frozen=True, slots=True)
class EnvironmentSnapshot:
    captured_at_utc: str
    python_version: str
    platform: str
    machine: str
    processor: str
    git_commit: str | None
    git_dirty: bool | None
    packages: dict[str, str | None]
    cpu_count: int | None
    total_ram_bytes: int | None
    cuda_available: bool | None
    cuda_device_name: str | None
    environment_fingerprint: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source_identity: str | None = None
    source_kind: str = "unknown"
    source_clean: bool | None = None
    source_tree_sha256: str | None = None
    dependency_identity: str | None = None
    dependency_lock_sha256: str | None = None
    model_identity: str | None = None
    model_identifier: str | None = None
    model_revision: str | None = None
    model_files_sha256: str | None = None
    model_identity_complete: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _git_bytes(root: Path, *args: str) -> bytes | None:
    """Capture Git output without locale-dependent text decoding.

    Git diffs may contain arbitrary file bytes.  In particular, a UTF-8 diff
    cannot always be decoded with the Windows console code page.  Keeping the
    subprocess pipes binary also avoids the Windows ``subprocess`` reader
    thread failure that otherwise leaves ``stdout`` as ``None``.
    """

    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            capture_output=True,
            text=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    stdout = result.stdout
    if stdout is None:
        return b""
    if isinstance(stdout, bytes):
        return stdout
    return stdout.encode("utf-8", errors="backslashreplace")


def _git_ascii(root: Path, *args: str) -> str | None:
    output = _git_bytes(root, *args)
    if output is None:
        return None
    return output.decode("ascii", errors="replace").strip()


def _source_tree_identity(root: Path) -> str:
    records: list[dict[str, Any]] = []
    candidates: list[Path] = []
    for directory in _SOURCE_DIRECTORIES:
        source = root / directory
        if source.is_dir():
            candidates.extend(item for item in source.rglob("*") if item.is_file())
    candidates.extend(root / name for name in _SOURCE_ROOT_FILES if (root / name).is_file())
    policy_root = root / "benchmarks" / "policies"
    if policy_root.is_dir():
        candidates.extend(item for item in policy_root.rglob("*") if item.is_file())
    for path in sorted(set(candidates)):
        if "__pycache__" in path.parts or path.suffix.lower() not in _SOURCE_SUFFIXES:
            continue
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return semantic_identity(records)


def _dependency_lock(root: Path) -> tuple[str | None, dict[str, str]]:
    records: dict[str, str] = {}
    for name in ("requirements.txt", "requirements-dev.txt", "pyproject.toml"):
        path = root / name
        if path.is_file():
            records[name] = sha256_file(path)
    return (semantic_identity(records) if records else None), records


def capture_environment(
    project_root: Path | None = None,
    *,
    model_identifier: str | None = None,
) -> EnvironmentSnapshot:
    root = (project_root or Path.cwd()).resolve()
    packages: dict[str, str | None] = {}
    for package in _TRACKED_PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    resolved_packages = {
        str(distribution.metadata.get("Name") or "").lower(): distribution.version
        for distribution in importlib.metadata.distributions()
        if distribution.metadata.get("Name")
    }

    total_ram: int | None = None
    cuda_available: bool | None = None
    cuda_name: str | None = None
    try:
        import psutil  # type: ignore[import-untyped]

        total_ram = int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        import torch  # type: ignore[import-not-found]

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    commit = _git_ascii(root, "rev-parse", "HEAD")
    dirty_output = _git_bytes(root, "status", "--porcelain")
    dirty = None if dirty_output is None else bool(dirty_output.strip())
    tree_identity = _source_tree_identity(root)
    git_diff_sha256: str | None = None
    if commit and dirty is False:
        source_kind = "git_clean"
        source_clean: bool | None = True
        source_identity = semantic_identity(
            {"kind": source_kind, "git_commit": commit, "source_tree_sha256": tree_identity}
        )
    elif commit:
        source_kind = "git_dirty"
        source_clean = False
        diff = _git_bytes(root, "diff", "--binary", "HEAD")
        git_diff_sha256 = None if diff is None else sha256_bytes(diff)
        source_identity = semantic_identity(
            {
                "kind": source_kind,
                "git_commit": commit,
                "source_tree_sha256": tree_identity,
                "git_diff_sha256": git_diff_sha256,
            }
        )
    else:
        source_kind = "source_tree"
        source_clean = None
        source_identity = semantic_identity({"kind": source_kind, "source_tree_sha256": tree_identity})

    lock_identity, lock_records = _dependency_lock(root)
    dependency_identity = semantic_identity({"packages": resolved_packages, "lock_sha256": lock_identity})
    model_revision = os.environ.get("NUMEN_MODEL_REVISION") or os.environ.get("HF_MODEL_REVISION")
    model_path_value = os.environ.get("NUMEN_MODEL_PATH")
    model_path_candidate = None if not model_path_value else Path(model_path_value).expanduser()
    model_path_is_symlink = bool(model_path_candidate and model_path_candidate.is_symlink())
    model_path = None if model_path_candidate is None else model_path_candidate.resolve()
    effective_model_identifier = (
        "local-ctranslate2"
        if model_path is not None
        else ((model_identifier or "").strip() or None)
    )
    model_files_sha256: str | None = None
    if model_path is not None and model_path.is_dir() and not model_path_is_symlink:
        model_files_sha256 = directory_identity(model_path)
    model_identity = calculate_model_identity(
        packages,
        model_identifier=effective_model_identifier,
        model_revision=model_revision,
        model_files_sha256=model_files_sha256,
    )
    identity_payload = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "source_identity": source_identity,
        "dependency_identity": dependency_identity,
        "model_identity": model_identity,
    }
    fingerprint = semantic_identity(identity_payload)
    return EnvironmentSnapshot(
        captured_at_utc=now_utc_iso(),
        python_version=sys.version,
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        git_commit=commit,
        git_dirty=dirty,
        packages=packages,
        cpu_count=os.cpu_count(),
        total_ram_bytes=total_ram,
        cuda_available=cuda_available,
        cuda_device_name=cuda_name,
        environment_fingerprint=fingerprint,
        metadata={
            "dependency_files": lock_records,
            "git_diff_sha256": git_diff_sha256,
            "resolved_packages": dict(sorted(resolved_packages.items())),
        },
        source_identity=source_identity,
        source_kind=source_kind,
        source_clean=source_clean,
        source_tree_sha256=tree_identity,
        dependency_identity=dependency_identity,
        dependency_lock_sha256=lock_identity,
        model_identity=model_identity,
        model_identifier=effective_model_identifier,
        model_revision=model_revision,
        model_files_sha256=model_files_sha256,
        model_identity_complete=bool(effective_model_identifier)
        and is_immutable_model_revision(
            model_revision,
            local_model=model_path is not None,
        )
        and (model_path is None or model_files_sha256 is not None),
    )


__all__ = ["EnvironmentSnapshot", "calculate_model_identity", "capture_environment"]
