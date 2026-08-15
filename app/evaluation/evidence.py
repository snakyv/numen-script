from __future__ import annotations

import json
import os
import stat
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from app.evaluation.artifacts import verify_quality_run_integrity
from app.evaluation.identity import canonical_json_bytes, semantic_identity, sha256_bytes, sha256_file
from app.evaluation.release_decision import validate_release_decision
from app.storage.manifest import read_json

_MEDIA_SUFFIXES = frozenset(
    {
        ".aac",
        ".avi",
        ".flac",
        ".m4a",
        ".mkv",
        ".mov",
        ".mp3",
        ".mp4",
        ".ogg",
        ".opus",
        ".wav",
        ".webm",
    }
)
_MAX_FILE_BYTES = 512 * 1024 * 1024
_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class EvidenceBundleResult:
    path: str
    sha256: str
    file_count: int
    release_eligible: bool
    privacy_mode: str = "redacted"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    return info


def _redacted_sample(sample: dict[str, Any], *, salt: str) -> dict[str, Any]:
    sample_id = str(sample.get("sample_id", ""))
    sample_key = sha256_bytes(f"{salt}:{sample_id}".encode())[:24]
    allowed = {
        "status",
        "split",
        "language",
        "difficulty",
        "tags",
        "duration_seconds",
        "expected_speakers",
        "contains_music",
        "contains_code_switching",
        "profile",
        "model_size",
        "device",
        "compute_type",
        "segmentation_owner",
        "repair_used",
        "metrics",
        "runtime",
        "reference_sha256",
        "plan_hash",
        "reused",
        "strata",
    }
    return {"sample_key": sample_key, **{key: sample.get(key) for key in sorted(allowed)}}


def _redacted_qualification(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    issues = payload.get("issues", [])
    safe = {key: value for key, value in payload.items() if key not in {"issues", "validation"}}
    safe["issue_count"] = len(issues) if isinstance(issues, list | tuple) else None
    safe["issue_identity"] = semantic_identity(issues)
    return safe


def _redacted_environment(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    allowed = {
        "captured_at_utc",
        "python_version",
        "platform",
        "machine",
        "processor",
        "git_commit",
        "git_dirty",
        "packages",
        "cpu_count",
        "total_ram_bytes",
        "cuda_available",
        "cuda_device_name",
        "environment_fingerprint",
        "source_identity",
        "source_kind",
        "source_clean",
        "source_tree_sha256",
        "dependency_identity",
        "dependency_lock_sha256",
        "model_identity",
        "model_identifier",
        "model_revision",
        "model_files_sha256",
        "model_identity_complete",
    }
    return {key: payload.get(key) for key in sorted(allowed)}


def _redacted_run(run: dict[str, Any]) -> dict[str, Any]:
    payload = {
        key: value
        for key, value in run.items()
        if key
        not in {
            "samples",
            "configuration",
            "metadata",
        }
    }
    configuration = run.get("configuration", {})
    payload["configuration"] = {
        "configuration_identity": (
            configuration.get("configuration_identity") if isinstance(configuration, dict) else None
        ),
        "profile": configuration.get("profile") if isinstance(configuration, dict) else None,
        "ablation": configuration.get("ablation") if isinstance(configuration, dict) else None,
        "evaluation_run": (
            configuration.get("evaluation_run", {}) if isinstance(configuration, dict) else {}
        ),
    }
    payload["environment"] = _redacted_environment(run.get("environment"))
    payload["qualification"] = _redacted_qualification(run.get("qualification"))
    payload["metadata_identity"] = semantic_identity(run.get("metadata", {}))
    salt = str(run.get("corpus_identity", ""))
    payload["samples"] = [
        _redacted_sample(dict(item), salt=salt) for item in run.get("samples", []) if isinstance(item, dict)
    ]
    payload["privacy"] = {
        "mode": "redacted",
        "sample_ids": "salted_sha256_prefix",
        "hypothesis_text": "removed",
        "artifact_paths": "removed_from_public_projection",
    }
    return payload


def _redacted_artifact_ledger(root: Path) -> dict[str, Any]:
    manifest = read_json(root / "artifact_manifest.json")
    records: list[dict[str, Any]] = []
    for raw in manifest.get("artifacts", []):
        if not isinstance(raw, dict):
            continue
        path = str(raw.get("path", ""))
        records.append(
            {
                "path_token": sha256_bytes(path.encode("utf-8")),
                "size_bytes": int(raw.get("size_bytes", -1)),
                "sha256": str(raw.get("sha256", "")),
                "kind": str(raw.get("kind", "evaluation")),
            }
        )
    return {
        "schema_version": 1,
        "source_artifact_manifest_sha256": sha256_file(root / "artifact_manifest.json"),
        "artifacts": sorted(records, key=lambda item: item["path_token"]),
    }


def _redacted_files(root: Path, run: dict[str, Any]) -> list[tuple[str, bytes]]:
    payloads: dict[str, dict[str, Any]] = {
        "release_summary.json": _redacted_run(run),
        "source_artifact_ledger.json": _redacted_artifact_ledger(root),
    }
    for name in ("aggregate.json", "buckets.json", "corpus_revision.json", "evaluation_policy.json"):
        path = root / name
        if path.is_file():
            payloads[name] = read_json(path)
    qualification_path = root / "qualification.json"
    if qualification_path.is_file():
        payloads["qualification.json"] = _redacted_qualification(read_json(qualification_path))
    corpus_qualification_path = root / "corpus_qualification.json"
    if corpus_qualification_path.is_file():
        payloads["corpus_qualification.json"] = _redacted_qualification(
            read_json(corpus_qualification_path)
        )
    environment_path = root / "environment.json"
    if environment_path.is_file():
        payloads["environment.json"] = _redacted_environment(read_json(environment_path))
    return [(name, canonical_json_bytes(payload)) for name, payload in sorted(payloads.items())]


def _full_files(root: Path) -> list[tuple[str, bytes]]:
    files: list[tuple[str, bytes]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.is_symlink():
            raise ValueError(f"Evidence bundle refuses symlink: {path}")
        if path.suffix.lower() in _MEDIA_SUFFIXES:
            raise ValueError(f"Evidence bundle refuses raw media: {path}")
        files.append((path.relative_to(root).as_posix(), path.read_bytes()))
    return files


def build_evidence_bundle(
    run_directory: Path | str,
    destination: Path | str,
    *,
    privacy_mode: Literal["redacted", "full"] = "redacted",
    release_decision: Path | str | Mapping[str, Any] | None = None,
    release_inputs: Mapping[str, Path | str] | None = None,
) -> EvidenceBundleResult:
    root = Path(run_directory).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    try:
        destination_path.relative_to(root)
    except ValueError:
        pass
    else:
        raise ValueError("Evidence ZIP destination must be outside the run directory.")
    if privacy_mode not in {"redacted", "full"}:
        raise ValueError("privacy_mode must be redacted or full.")
    run_path = root / "run.json"
    if not run_path.is_file():
        raise FileNotFoundError(f"Quality evidence run.json not found: {run_path}")
    valid, failures = verify_quality_run_integrity(root)
    if not valid:
        raise ValueError(f"Cannot package corrupt evidence artifacts: {list(failures)}")
    run = read_json(run_path)
    qualification = run.get("qualification", {})
    decision_payload: dict[str, Any] | None = None
    input_bytes: dict[str, bytes] = {}
    if release_decision is not None:
        decision_payload = (
            read_json(Path(release_decision).expanduser().resolve())
            if isinstance(release_decision, Path | str)
            else dict(release_decision)
        )
        if not isinstance(release_inputs, Mapping):
            raise ValueError("Release Decision v2 bundling requires all release_inputs.")
        for raw_name, raw_path in release_inputs.items():
            name = str(raw_name)
            if not name or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_" for character in name):
                raise ValueError(f"Unsafe release evidence key: {name!r}.")
            path = Path(raw_path).expanduser().resolve()
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Release evidence input is missing or unsafe: {name!r}.")
            input_bytes[name] = path.read_bytes()
        decision_failures = validate_release_decision(decision_payload, evidence_bytes=input_bytes)
        if decision_failures:
            raise ValueError(f"Release decision validation failed: {list(decision_failures)}")

    release_eligible = bool(
        decision_payload.get("release_eligible")
        if decision_payload is not None
        else isinstance(qualification, dict) and qualification.get("release_eligible")
    )
    closure = {
        "schema_version": 2,
        "created_at_utc": run.get("created_at_utc"),
        "run_id": run.get("run_id"),
        "corpus_identity": run.get("corpus_identity"),
        "corpus_revision": run.get("corpus_revision"),
        "evaluation_policy_identity": run.get("evaluation_policy_identity"),
        "source_identity": run.get("source_identity"),
        "dependency_identity": run.get("dependency_identity"),
        "model_identity": run.get("model_identity"),
        "normalization_policy_digest": run.get("normalization_policy_digest"),
        "annotation_guide_digest": run.get("annotation_guide_digest"),
        "data_governance_digest": run.get("data_governance_digest"),
        "hardware_label": run.get("hardware_label"),
        "release_eligible": release_eligible,
        "qualification_issues": (
            list(qualification.get("issues", [])) if isinstance(qualification, dict) else []
        ),
        "artifact_integrity_verified": True,
        "source_artifact_manifest_sha256": run.get("artifact_manifest_sha256"),
        "privacy_mode": privacy_mode,
    }
    if decision_payload is not None:
        closure = {
            **decision_payload,
            "privacy_mode": privacy_mode,
            "source_artifact_manifest_sha256": run.get("artifact_manifest_sha256"),
        }
    files = _redacted_files(root, run) if privacy_mode == "redacted" else _full_files(root)
    reserved = {"closure_verdict.json", "evidence_manifest.json"}
    conflicts = sorted(name for name, _ in files if name in reserved)
    if conflicts:
        raise ValueError(f"Run directory contains reserved evidence paths: {conflicts}")
    files.extend(
        (f"release_inputs/{name}.json", data) for name, data in sorted(input_bytes.items())
    )
    files.append(("closure_verdict.json", canonical_json_bytes(closure)))
    records = [{"path": name, "size_bytes": len(data), "sha256": sha256_bytes(data)} for name, data in files]
    evidence_manifest = {
        "schema_version": 3 if decision_payload is not None else 2,
        "run_id": run.get("run_id"),
        "privacy_mode": privacy_mode,
        "source_artifact_manifest_sha256": run.get("artifact_manifest_sha256"),
        "release_decision_id": (
            None if decision_payload is None else decision_payload.get("decision_id")
        ),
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
        privacy_mode=privacy_mode,
    )


def verify_evidence_bundle(path: Path | str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    failures: list[str] = []
    manifest: dict[str, Any] = {}
    names: list[str] = []
    with zipfile.ZipFile(source) as archive:
        infos = archive.infolist()
        names = [item.filename for item in infos]
        if len(names) != len(set(names)):
            failures.append("ZIP contains duplicate paths.")
        total_size = 0
        for info in infos:
            name = info.filename
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts or "\\" in name:
                failures.append(f"Unsafe ZIP path: {name}")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                failures.append(f"ZIP contains a symlink: {name}")
            if info.file_size > _MAX_FILE_BYTES:
                failures.append(f"ZIP member is too large: {name}")
            total_size += info.file_size
            if info.compress_size > 0 and info.file_size / info.compress_size > 1_000:
                failures.append(f"Suspicious compression ratio: {name}")
        if total_size > _MAX_TOTAL_BYTES:
            failures.append("ZIP uncompressed size exceeds the evidence limit.")
        if "evidence_manifest.json" not in names:
            failures.append("evidence_manifest.json is missing.")
        else:
            try:
                manifest = json.loads(archive.read("evidence_manifest.json"))
            except Exception as exc:
                failures.append(f"evidence_manifest.json is invalid: {type(exc).__name__}: {exc}")
        manifest_schema = int(manifest.get("schema_version", 0) or 0)
        if manifest_schema not in {2, 3}:
            failures.append("Unsupported evidence manifest schema.")
        records = manifest.get("files", [])
        if not isinstance(records, list):
            failures.append("Evidence manifest files must be an array.")
            records = []
        record_names: list[str] = []
        for record in records:
            if not isinstance(record, dict):
                failures.append("Evidence manifest contains a non-object file record.")
                continue
            name = str(record.get("path", ""))
            record_names.append(name)
            if name not in names:
                failures.append(f"Missing bundled file: {name}")
                continue
            data = archive.read(name)
            if len(data) != int(record.get("size_bytes", -1)):
                failures.append(f"Size mismatch: {name}")
            if sha256_bytes(data) != record.get("sha256"):
                failures.append(f"SHA-256 mismatch: {name}")
        if len(record_names) != len(set(record_names)):
            failures.append("Evidence manifest contains duplicate file paths.")
        expected_names = set(record_names)
        unexpected = sorted(set(names) - expected_names - {"evidence_manifest.json"})
        if unexpected:
            failures.append(f"Unmanifested files: {unexpected}")
        if "closure_verdict.json" not in expected_names:
            failures.append("closure_verdict.json is missing from the evidence ledger.")
        else:
            try:
                closure = json.loads(archive.read("closure_verdict.json"))
            except Exception as exc:
                failures.append(f"closure_verdict.json is invalid: {type(exc).__name__}: {exc}")
            else:
                if closure.get("run_id") != manifest.get("run_id"):
                    failures.append("Closure and evidence manifest run_id values differ.")
                if closure.get("privacy_mode") != manifest.get("privacy_mode"):
                    failures.append("Closure and evidence manifest privacy modes differ.")
                if closure.get("source_artifact_manifest_sha256") != manifest.get(
                    "source_artifact_manifest_sha256"
                ):
                    failures.append("Closure source artifact identity does not match manifest.")
                if manifest_schema == 3:
                    release_inputs: dict[str, bytes] = {}
                    raw_evidence = closure.get("evidence", {})
                    if isinstance(raw_evidence, Mapping):
                        for name in raw_evidence:
                            member = f"release_inputs/{name}.json"
                            if member in names:
                                release_inputs[str(name)] = archive.read(member)
                    failures.extend(
                        validate_release_decision(closure, evidence_bytes=release_inputs)
                    )
                    if closure.get("decision_id") != manifest.get("release_decision_id"):
                        failures.append("Closure release decision identity does not match manifest.")
    return {
        "valid": not failures,
        "sha256": sha256_file(source),
        "failures": failures,
        "file_count": len(manifest.get("files", [])) if isinstance(manifest, dict) else 0,
        "privacy_mode": manifest.get("privacy_mode") if isinstance(manifest, dict) else None,
    }


__all__ = ["EvidenceBundleResult", "build_evidence_bundle", "verify_evidence_bundle"]
