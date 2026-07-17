from __future__ import annotations

import json
import os
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from app.evaluation.artifacts import verify_quality_run_integrity
from app.evaluation.identity import canonical_json_bytes, sha256_bytes, sha256_file
from app.storage.manifest import read_json


@dataclass(frozen=True, slots=True)
class EvidenceBundleResult:
    path: str
    sha256: str
    file_count: int
    release_eligible: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    return info


def build_evidence_bundle(
    run_directory: Path | str,
    destination: Path | str,
) -> EvidenceBundleResult:
    root = Path(run_directory).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    try:
        destination_path.relative_to(root)
    except ValueError:
        pass
    else:
        raise ValueError("Evidence ZIP destination must be outside the run directory.")
    run_path = root / "run.json"
    if not run_path.is_file():
        raise FileNotFoundError(f"Quality evidence run.json not found: {run_path}")
    valid, failures = verify_quality_run_integrity(root)
    if not valid:
        raise ValueError(f"Cannot package corrupt evidence artifacts: {list(failures)}")
    run = read_json(run_path)
    qualification = run.get("qualification", {})
    release_eligible = bool(isinstance(qualification, dict) and qualification.get("release_eligible"))
    closure = {
        "schema_version": 1,
        "created_at_utc": run.get("created_at_utc"),
        "run_id": run.get("run_id"),
        "corpus_identity": run.get("corpus_identity"),
        "evaluation_policy_identity": run.get("evaluation_policy_identity"),
        "source_identity": run.get("source_identity"),
        "release_eligible": release_eligible,
        "qualification_issues": (
            list(qualification.get("issues", [])) if isinstance(qualification, dict) else []
        ),
        "artifact_integrity_verified": True,
    }
    closure_bytes = canonical_json_bytes(closure)
    files: list[tuple[str, bytes]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.is_symlink():
            raise ValueError(f"Evidence bundle refuses symlink: {path}")
        files.append((path.relative_to(root).as_posix(), path.read_bytes()))
    reserved = {"closure_verdict.json", "evidence_manifest.json"}
    conflicts = sorted(name for name, _ in files if name in reserved)
    if conflicts:
        raise ValueError(f"Run directory contains reserved evidence paths: {conflicts}")
    files.append(("closure_verdict.json", closure_bytes))
    records = [{"path": name, "size_bytes": len(data), "sha256": sha256_bytes(data)} for name, data in files]
    evidence_manifest = {
        "schema_version": 1,
        "run_id": run.get("run_id"),
        "files": records,
    }
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_suffix(destination_path.suffix + ".tmp")
    try:
        with temporary.open("wb") as raw:
            with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, data in files:
                    archive.writestr(_zip_info(name), data)
                archive.writestr(
                    _zip_info("evidence_manifest.json"),
                    canonical_json_bytes(evidence_manifest),
                )
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temporary, destination_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    digest = sha256_file(destination_path)
    sidecar = destination_path.with_suffix(destination_path.suffix + ".sha256")
    sidecar_temporary = sidecar.with_suffix(sidecar.suffix + ".tmp")
    try:
        with sidecar_temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(f"{digest}  {destination_path.name}\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(sidecar_temporary, sidecar)
    except Exception:
        sidecar_temporary.unlink(missing_ok=True)
        raise
    return EvidenceBundleResult(
        path=str(destination_path),
        sha256=digest,
        file_count=len(records),
        release_eligible=release_eligible,
    )


def verify_evidence_bundle(path: Path | str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    failures: list[str] = []
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            failures.append("ZIP contains duplicate paths.")
        for name in names:
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts:
                failures.append(f"Unsafe ZIP path: {name}")
        if "evidence_manifest.json" not in names:
            failures.append("evidence_manifest.json is missing.")
            manifest: dict[str, Any] = {}
        else:
            manifest = json.loads(archive.read("evidence_manifest.json"))
        for record in manifest.get("files", []):
            name = str(record.get("path", ""))
            if name not in names:
                failures.append(f"Missing bundled file: {name}")
                continue
            data = archive.read(name)
            if len(data) != int(record.get("size_bytes", -1)):
                failures.append(f"Size mismatch: {name}")
            if sha256_bytes(data) != record.get("sha256"):
                failures.append(f"SHA-256 mismatch: {name}")
        expected_names = {str(item.get("path")) for item in manifest.get("files", [])}
        unexpected = sorted(set(names) - expected_names - {"evidence_manifest.json"})
        if unexpected:
            failures.append(f"Unmanifested files: {unexpected}")
    return {
        "valid": not failures,
        "sha256": sha256_file(source),
        "failures": failures,
        "file_count": len(manifest.get("files", [])),
    }


__all__ = ["EvidenceBundleResult", "build_evidence_bundle", "verify_evidence_bundle"]
