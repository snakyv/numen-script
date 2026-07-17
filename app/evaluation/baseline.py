from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from typing import Any

from app.evaluation.artifacts import verify_quality_run_integrity
from app.evaluation.qualification import metric_qualification_issues
from app.storage.manifest import now_utc_iso, read_json, write_json

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def directory_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _legacy_directory_hash(root: Path, *, exclude: Path | None = None) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item != exclude):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _validate_stage9_promotion(source: Path, run: dict[str, Any]) -> None:
    environment = run.get("environment", {})
    if not isinstance(environment, dict) or environment.get("source_clean") is not True:
        raise ValueError("Cannot promote a Stage 9 baseline from dirty or unverified source.")
    if environment.get("git_dirty") is not False:
        raise ValueError("Cannot promote a Stage 9 baseline when git_dirty is not explicitly false.")
    if not environment.get("model_identity_complete"):
        raise ValueError("Cannot promote a baseline without a pinned model revision identity.")
    qualification = run.get("qualification", {})
    if not isinstance(qualification, dict) or not qualification.get("release_eligible"):
        raise ValueError("Cannot promote a run that is not release-qualified.")
    if metric_qualification_issues(run.get("metric_availability", {})):
        raise ValueError("Cannot promote a run with unavailable required metrics.")
    for key in (
        "corpus_identity",
        "evaluation_policy_identity",
        "source_identity",
        "dependency_identity",
        "model_identity",
    ):
        value = run.get(key)
        if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
            raise ValueError(f"Cannot promote a baseline without a valid {key}.")
    valid, failures = verify_quality_run_integrity(source)
    if not valid:
        raise ValueError(f"Run artifact integrity verification failed: {list(failures)}")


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
    stage9 = int(run.get("schema_version", 1) or 1) >= 2
    if stage9:
        _validate_stage9_promotion(source, run)
    if target.exists():
        raise FileExistsError(f"Baseline destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    source_hash = directory_hash(source)
    shutil.copytree(source, temporary)
    metadata: dict[str, Any] = {
        "schema_version": 2,
        "created_at_utc": now_utc_iso(),
        "source_run_id": run.get("run_id"),
        "corpus_identity": run.get("corpus_identity"),
        "evaluation_policy_identity": run.get("evaluation_policy_identity"),
        "source_identity": run.get("source_identity"),
        "dependency_identity": run.get("dependency_identity"),
        "model_identity": run.get("model_identity"),
        "environment_fingerprint": run.get("environment", {}).get("environment_fingerprint"),
        "immutable": True,
        "release_qualified": stage9,
        "qualification_status": "qualified" if stage9 else "legacy_unqualified",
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
    if int(metadata.get("schema_version", 1) or 1) == 1:
        return _legacy_directory_hash(root, exclude=metadata_path) == expected
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item != metadata_path):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest() == expected


__all__ = ["create_baseline", "directory_hash", "verify_baseline"]
