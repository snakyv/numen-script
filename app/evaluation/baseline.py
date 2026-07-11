from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from app.storage.manifest import now_utc_iso, read_json, write_json


def _directory_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative)
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def create_baseline(run_directory: Path | str, destination: Path | str) -> Path:
    source = Path(run_directory).expanduser().resolve()
    target = Path(destination).expanduser().resolve()
    run_path = source / "run.json"
    if not run_path.is_file():
        raise FileNotFoundError(f"Quality run does not contain run.json: {source}")
    run = read_json(run_path)
    aggregate = run.get("aggregate", {})
    if int(aggregate.get("failed_sample_count", 0) or 0) > 0:
        raise ValueError("Cannot create a baseline from a run with failed samples.")
    if int(aggregate.get("sample_count", 0) or 0) <= 0:
        raise ValueError("Cannot create a baseline from an empty quality run.")
    if target.exists():
        raise FileExistsError(f"Baseline destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    source_hash = _directory_hash(source)
    shutil.copytree(source, temporary)
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": now_utc_iso(),
        "source_run_id": run.get("run_id"),
        "corpus_identity": run.get("corpus_identity"),
        "environment_fingerprint": run.get("environment", {}).get("environment_fingerprint"),
        "immutable": True,
        "source_content_sha256": source_hash,
    }
    write_json(temporary / "baseline_metadata.json", metadata)
    temporary.replace(target)
    return target


def verify_baseline(directory: Path | str) -> bool:
    root = Path(directory).expanduser().resolve()
    metadata_path = root / "baseline_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Baseline metadata not found: {metadata_path}")
    metadata = read_json(metadata_path)
    expected = metadata.get("source_content_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Baseline source_content_sha256 is missing or invalid.")
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item != metadata_path):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative)
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest() == expected
