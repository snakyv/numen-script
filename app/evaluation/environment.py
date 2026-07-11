from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.storage.manifest import now_utc_iso

_TRACKED_PACKAGES = (
    "faster-whisper",
    "ctranslate2",
    "torch",
    "whisperx",
    "pyannote.audio",
    "numpy",
    "jiwer",
)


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _git_output(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def capture_environment(project_root: Path | None = None) -> EnvironmentSnapshot:
    root = (project_root or Path.cwd()).resolve()
    packages: dict[str, str | None] = {}
    for package in _TRACKED_PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None

    total_ram: int | None = None
    cuda_available: bool | None = None
    cuda_name: str | None = None
    try:
        import psutil  # type: ignore[import-untyped]

        total_ram = int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    commit = _git_output(root, "rev-parse", "HEAD")
    dirty_output = _git_output(root, "status", "--porcelain")
    dirty = None if dirty_output is None else bool(dirty_output)
    identity_payload = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_commit": commit,
        "git_dirty": dirty,
        "packages": packages,
    }
    import hashlib

    fingerprint = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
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
    )
