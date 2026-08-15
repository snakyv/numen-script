from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_MAX_FILE_BYTES = 512 * 1024 * 1024
_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_relative_path(value: Any) -> str:
    raw = str(value).replace("\\", "/")
    if not raw or raw.startswith("/") or _WINDOWS_DRIVE_RE.match(raw):
        raise ValueError(f"Path must be relative: {value!r}.")
    path = PurePosixPath(raw)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe path component: {value!r}.")
    return path.as_posix()


def _safe_local_path(root: Path, value: Any) -> Path:
    relative = normalize_relative_path(value)
    candidate = root
    for component in PurePosixPath(relative).parts:
        candidate /= component
        if candidate.is_symlink():
            raise ValueError(
                f"Symbolic links are not allowed in frozen corpus content: {relative!r}."
            )
    if candidate.is_symlink():
        raise ValueError(f"Symbolic links are not allowed in frozen corpus content: {relative!r}.")
    path = candidate.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes corpus root: {relative!r}.") from exc
    return path


def _annotation_semantics(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    return {
        "state": str(raw.get("state", "draft")),
        "annotator_id": raw.get("annotator_id"),
        "reviewer_id": raw.get("reviewer_id"),
        "adjudicator_id": raw.get("adjudicator_id"),
        "secondary_annotator_id": raw.get("secondary_annotator_id"),
        "tool_name": raw.get("tool_name"),
        "tool_version": raw.get("tool_version"),
        "policy_version": str(raw.get("policy_version", "")),
        "agreement_score": raw.get("agreement_score"),
        "adjudication_required": bool(raw.get("adjudication_required", False)),
        "adjudication_complete": bool(raw.get("adjudication_complete", False)),
        "notes": str(raw.get("notes", "")),
    }


def _content_root(payload: dict[str, Any], records: list[dict[str, Any]]) -> str:
    unique: dict[str, dict[str, Any]] = {}
    for raw in records:
        record = {
            "path": normalize_relative_path(raw["path"]),
            "size_bytes": raw.get("size_bytes"),
            "sha256": str(raw["sha256"]).lower(),
            "kind": str(raw.get("kind", "artifact")),
        }
        previous = unique.get(record["path"])
        if previous is not None and previous != record:
            raise ValueError(f"Conflicting content path: {record['path']!r}.")
        unique[record["path"]] = record
    ordered = sorted(unique.values(), key=lambda item: (item["path"], item["kind"]))
    return sha256_bytes(
        canonical_json_bytes(
            {
                "schema_version": 1,
                "canonical_manifest_sha256": sha256_bytes(canonical_json_bytes(payload)),
                "files": ordered,
            }
        )
    )


def verify_corpus(path: Path) -> dict[str, Any]:
    failures: list[str] = []
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {"valid": False, "kind": "corpus", "failures": [f"Invalid JSON: {exc}"]}
    if not isinstance(raw, dict) or int(raw.get("schema_version", 0) or 0) != 2:
        return {
            "valid": False,
            "kind": "corpus",
            "failures": ["Release corpus must use schema v2."],
        }
    root = path.resolve().parent
    semantic_samples: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for sample in sorted(raw.get("samples", []), key=lambda item: str(item.get("sample_id", ""))):
        if not isinstance(sample, dict):
            failures.append("Corpus contains a non-object sample.")
            continue
        try:
            audio_path = _safe_local_path(root, sample.get("audio_path"))
            reference_path = _safe_local_path(root, sample.get("reference_path"))
        except ValueError as exc:
            failures.append(str(exc))
            continue
        actual: dict[str, tuple[str, int]] = {}
        for kind, local_path, digest_key, size_key in (
            ("audio", audio_path, "audio_sha256", "audio_size_bytes"),
            ("reference", reference_path, "reference_sha256", "reference_size_bytes"),
        ):
            if not local_path.is_file() or local_path.is_symlink():
                failures.append(f"Missing {kind}: {local_path}")
                continue
            digest = sha256_file(local_path)
            size = local_path.stat().st_size
            actual[kind] = (digest, size)
            if digest != sample.get(digest_key):
                failures.append(f"{kind} SHA-256 mismatch for {sample.get('sample_id')!r}.")
            if size != sample.get(size_key):
                failures.append(f"{kind} byte-size mismatch for {sample.get('sample_id')!r}.")
        audio_digest, observed_audio_size = actual.get(
            "audio",
            (str(sample.get("audio_sha256", "")), sample.get("audio_size_bytes")),
        )
        reference_digest, observed_reference_size = actual.get(
            "reference",
            (str(sample.get("reference_sha256", "")), sample.get("reference_size_bytes")),
        )
        # Schema v2 makes sample sizes optional for authoring but release policy
        # requires them. Keep an omitted size as ``null`` in the identity payload;
        # otherwise merely opening a draft on disk would alter its declared root.
        audio_size = (
            observed_audio_size if sample.get("audio_size_bytes") is not None else None
        )
        reference_size = (
            observed_reference_size if sample.get("reference_size_bytes") is not None else None
        )
        semantic_samples.append(
            {
                "sample_id": str(sample.get("sample_id", "")),
                "audio_path": normalize_relative_path(sample.get("audio_path")),
                "reference_path": normalize_relative_path(sample.get("reference_path")),
                "audio_sha256": audio_digest,
                "reference_sha256": reference_digest,
                "reference_schema_version": sample.get("reference_schema_version"),
                "language": str(sample.get("language", "auto")),
                "duration_seconds": float(sample.get("duration_seconds", 0.0)),
                "split": str(sample.get("split", "")),
                "source_group_id": sample.get("source_group_id"),
                "speaker_group_ids": sorted({str(item) for item in sample.get("speaker_group_ids", [])}),
                "tags": sorted({str(item) for item in sample.get("tags", [])}),
                "expected_speakers": sample.get("expected_speakers"),
                "contains_music": bool(sample.get("contains_music", False)),
                "contains_code_switching": bool(sample.get("contains_code_switching", False)),
                "difficulty": str(sample.get("difficulty", "medium")),
                "annotation": _annotation_semantics(sample.get("annotation")),
                "audio_size_bytes": audio_size,
                "reference_size_bytes": reference_size,
                "license_record_id": sample.get("license_record_id"),
                "consent_record_id": sample.get("consent_record_id"),
                "metadata": dict(sample.get("metadata", {})),
            }
        )
        records.extend(
            (
                {
                    "path": sample.get("audio_path"),
                    "size_bytes": audio_size,
                    "sha256": audio_digest,
                    "kind": "audio",
                },
                {
                    "path": sample.get("reference_path"),
                    "size_bytes": reference_size,
                    "sha256": reference_digest,
                    "kind": "reference",
                },
            )
        )
    governance_payload: dict[str, Any] | None = None
    for kind, path_key, digest_key in (
        ("annotation_guide", "annotation_guide_path", "annotation_guide_digest"),
        ("normalization_policy", "normalization_policy_path", "normalization_policy_digest"),
        ("data_governance", "data_governance_path", "data_governance_digest"),
    ):
        value = raw.get(path_key)
        digest = raw.get(digest_key)
        if not value or not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            failures.append(f"Missing or invalid {kind} path/digest.")
            continue
        try:
            local_path = _safe_local_path(root, value)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        if not local_path.is_file() or local_path.is_symlink():
            failures.append(f"Missing {kind}: {local_path}")
            continue
        actual_digest = sha256_file(local_path)
        if actual_digest != digest:
            failures.append(f"{kind} SHA-256 mismatch.")
        if kind == "data_governance":
            try:
                loaded_governance = json.loads(local_path.read_text(encoding="utf-8-sig"))
                if isinstance(loaded_governance, dict):
                    governance_payload = loaded_governance
                else:
                    failures.append("Data-governance ledger root is not an object.")
            except Exception as exc:
                failures.append(f"Invalid data-governance JSON: {exc}")
        records.append(
            {
                "path": value,
                "size_bytes": None,
                "sha256": actual_digest,
                "kind": kind,
            }
        )
    if governance_payload is not None:
        if governance_payload.get("schema_version") != 1:
            failures.append("Data-governance ledger does not use schema_version=1.")
        if governance_payload.get("contains_personal_data") is not False:
            failures.append("Data-governance ledger is not sanitized.")
        if raw.get("state") == "frozen":
            if governance_payload.get("state") not in {"approved", "frozen"}:
                failures.append("Frozen corpus data-governance ledger is not approved/frozen.")
            if governance_payload.get("corpus_revision") != raw.get("corpus_revision"):
                failures.append("Data-governance corpus revision mismatch.")
        governance_records: dict[str, str] = {}
        seen_governance_records: set[str] = set()
        allowed_record_fields = {"record_id", "record_type", "status"}
        raw_governance_records = governance_payload.get("records")
        if not isinstance(raw_governance_records, list):
            failures.append("Data-governance records are not an array.")
            raw_governance_records = []
        for record in raw_governance_records:
            if not isinstance(record, dict):
                failures.append("Data-governance record is not an object.")
                continue
            unknown_fields = sorted(set(record) - allowed_record_fields)
            if unknown_fields:
                failures.append(
                    f"Data-governance record contains non-sanitized fields: {unknown_fields}."
                )
            record_id = record.get("record_id")
            record_type = record.get("record_type")
            status = record.get("status")
            if not isinstance(record_id, str) or not _IDENTIFIER_RE.fullmatch(record_id):
                failures.append("Data-governance record has an invalid record_id.")
                continue
            if record_id in seen_governance_records:
                failures.append(f"Duplicate data-governance record: {record_id!r}.")
                continue
            seen_governance_records.add(record_id)
            if record_type not in {"license", "consent"}:
                failures.append(f"Invalid data-governance record type: {record_id!r}.")
                continue
            if status not in {"active", "approved", "valid"}:
                failures.append(f"Inactive data-governance record: {record_id!r}.")
                continue
            governance_records[record_id] = str(record_type)
        for sample in raw.get("samples", []):
            if not isinstance(sample, dict):
                continue
            for record_type, field_name in (
                ("license", "license_record_id"),
                ("consent", "consent_record_id"),
            ):
                record_id = sample.get(field_name)
                if not isinstance(record_id, str) or governance_records.get(record_id) != record_type:
                    failures.append(
                        f"Sample {sample.get('sample_id')!r} has no valid {record_type} ledger link."
                    )
    semantic_payload = {
        "schema_version": 2,
        "corpus_id": str(raw.get("corpus_id", "")),
        "corpus_version": str(raw.get("corpus_version", "")),
        "description": str(raw.get("description", "")),
        "annotation_policy_version": str(raw.get("annotation_policy_version", "")),
        "normalization_policy_version": str(raw.get("normalization_policy_version", "")),
        "state": str(raw.get("state", "draft")),
        "tier1_languages": sorted({str(item) for item in raw.get("tier1_languages", [])}),
        "corpus_revision": str(raw.get("corpus_revision", "")),
        "frozen_at_utc": raw.get("frozen_at_utc"),
        "annotation_guide_path": raw.get("annotation_guide_path"),
        "normalization_policy_path": raw.get("normalization_policy_path"),
        "data_governance_path": raw.get("data_governance_path"),
        "metadata": dict(raw.get("metadata", {})),
        "samples": semantic_samples,
    }
    try:
        root_sha256 = _content_root(semantic_payload, records)
    except Exception as exc:
        failures.append(f"Could not calculate corpus root: {exc}")
        root_sha256 = None
    if raw.get("state") != "frozen":
        failures.append("Corpus is not frozen.")
    if not raw.get("corpus_revision") or not raw.get("frozen_at_utc"):
        failures.append("Corpus revision/freeze provenance is incomplete.")
    return {
        "valid": not failures,
        "kind": "corpus",
        "root_sha256": root_sha256,
        "manifest_sha256": sha256_bytes(canonical_json_bytes(semantic_payload)),
        "sample_count": len(semantic_samples),
        "failures": failures,
    }


def _baseline_content_hash(root: Path, metadata_path: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item != metadata_path):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def verify_baseline(root: Path) -> dict[str, Any]:
    failures: list[str] = []
    metadata_path = root / "baseline_metadata.json"
    run_path = root / "run.json"
    if not metadata_path.is_file() or not run_path.is_file():
        return {
            "valid": False,
            "kind": "baseline",
            "failures": ["baseline_metadata.json or run.json is missing."],
        }
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))
    actual = _baseline_content_hash(root, metadata_path)
    if actual != metadata.get("source_content_sha256"):
        failures.append("Baseline directory hash mismatch.")
    for metadata_key, run_key in (
        ("corpus_root_sha256", "corpus_identity"),
        ("corpus_revision", "corpus_revision"),
        ("normalization_policy_digest", "normalization_policy_digest"),
        ("annotation_guide_digest", "annotation_guide_digest"),
        ("data_governance_digest", "data_governance_digest"),
    ):
        if metadata.get(metadata_key) != run.get(run_key):
            failures.append(f"Baseline identity link mismatch: {metadata_key}.")
    return {"valid": not failures, "kind": "baseline", "failures": failures}


def _verify_release_decision_v2(
    archive: zipfile.ZipFile,
    names: set[str],
    closure: dict[str, Any],
) -> list[str]:
    failures: list[str] = []
    if closure.get("schema_version") != 3 or closure.get("protocol") != "product_challenge_v2":
        return ["Closure v3 has an unsupported schema or protocol."]
    body = {
        key: value
        for key, value in closure.items()
        if key not in {"decision_id", "privacy_mode", "source_artifact_manifest_sha256"}
    }
    if closure.get("decision_id") != sha256_bytes(canonical_json_bytes(body)):
        failures.append("Release decision identity mismatch.")
    required_gates = {
        "corpus",
        "environment",
        "execution",
        "metric_measurement",
        "absolute_quality",
        "stability",
        "regression",
        "artifact_integrity",
        "baseline",
    }
    gates = closure.get("gates", {})
    if not isinstance(gates, dict):
        failures.append("Release decision gates must be an object.")
        gates = {}
    computed = all(
        isinstance(gates.get(name), dict) and gates[name].get("status") == "passed"
        for name in required_gates
    )
    if closure.get("release_eligible") is not computed:
        failures.append("Release decision verdict does not match its mandatory gates.")
    identities = closure.get("identities", {})
    for name in (
        "corpus_identity",
        "evaluation_policy_identity",
        "source_identity",
        "dependency_identity",
        "model_identity",
        "hardware_identity",
        "candidate_run_sha256",
        "baseline_run_sha256",
        "artifact_manifest_sha256",
        "policy_sha256",
        "regression_rules_sha256",
        "regression_result_sha256",
        "candidate_stability_sha256",
        "baseline_stability_sha256",
        "absolute_quality_sha256",
    ):
        value = identities.get(name) if isinstance(identities, dict) else None
        if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
            failures.append(f"Release decision identity is invalid: {name}.")
    if isinstance(identities, dict) and closure.get("source_artifact_manifest_sha256") != identities.get(
        "artifact_manifest_sha256"
    ):
        failures.append("Closure source artifact manifest does not match its decision identity.")
    required_evidence = {
        "absolute_quality_result",
        "artifact_manifest",
        "baseline_run",
        "baseline_stability",
        "candidate_run",
        "candidate_stability",
        "policy",
        "regression_result",
        "regression_rules",
    }
    evidence = closure.get("evidence", {})
    if not isinstance(evidence, dict):
        failures.append("Release decision evidence must be an object.")
        evidence = {}
    for name in required_evidence:
        link = evidence.get(name)
        member = f"release_inputs/{name}.json"
        if not isinstance(link, dict) or member not in names:
            failures.append(f"Required linked release evidence is missing: {name}.")
            continue
        data = archive.read(member)
        if sha256_bytes(data) != link.get("sha256"):
            failures.append(f"Linked release evidence SHA-256 mismatch: {name}.")
        if len(data) != link.get("size_bytes"):
            failures.append(f"Linked release evidence size mismatch: {name}.")
    return failures


def verify_bundle(path: Path) -> dict[str, Any]:
    failures: list[str] = []
    manifest: dict[str, Any] = {}
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = [item.filename for item in infos]
        if len(names) != len(set(names)):
            failures.append("ZIP contains duplicate paths.")
        total = 0
        for info in infos:
            pure = PurePosixPath(info.filename)
            if pure.is_absolute() or ".." in pure.parts or "\\" in info.filename:
                failures.append(f"Unsafe ZIP path: {info.filename}")
            if stat.S_ISLNK(info.external_attr >> 16):
                failures.append(f"ZIP symlink: {info.filename}")
            if info.file_size > _MAX_FILE_BYTES:
                failures.append(f"Oversized ZIP member: {info.filename}")
            total += info.file_size
            if info.compress_size and info.file_size / info.compress_size > 1_000:
                failures.append(f"Suspicious compression ratio: {info.filename}")
        if total > _MAX_TOTAL_BYTES:
            failures.append("ZIP exceeds the uncompressed evidence limit.")
        if "evidence_manifest.json" not in names:
            failures.append("evidence_manifest.json is missing.")
        else:
            try:
                manifest = json.loads(archive.read("evidence_manifest.json"))
            except Exception as exc:
                failures.append(f"Invalid evidence manifest: {exc}")
        records = manifest.get("files", []) if isinstance(manifest, dict) else []
        record_names: list[str] = []
        for record in records if isinstance(records, list) else []:
            name = str(record.get("path", ""))
            record_names.append(name)
            if name not in names:
                failures.append(f"Missing evidence member: {name}")
                continue
            data = archive.read(name)
            if len(data) != int(record.get("size_bytes", -1)):
                failures.append(f"Evidence size mismatch: {name}")
            if sha256_bytes(data) != record.get("sha256"):
                failures.append(f"Evidence SHA-256 mismatch: {name}")
        if len(record_names) != len(set(record_names)):
            failures.append("Duplicate evidence ledger paths.")
        unexpected = sorted(set(names) - set(record_names) - {"evidence_manifest.json"})
        if unexpected:
            failures.append(f"Unmanifested evidence members: {unexpected}")
        if "closure_verdict.json" not in record_names:
            failures.append("closure_verdict.json is missing.")
        else:
            try:
                closure = json.loads(archive.read("closure_verdict.json"))
            except Exception as exc:
                failures.append(f"Invalid closure verdict: {exc}")
            else:
                if int(manifest.get("schema_version", 0) or 0) == 3:
                    failures.extend(_verify_release_decision_v2(archive, set(names), closure))
                    if closure.get("decision_id") != manifest.get("release_decision_id"):
                        failures.append("Closure decision identity does not match evidence manifest.")
    return {
        "valid": not failures,
        "kind": "evidence_bundle",
        "sha256": sha256_file(path),
        "privacy_mode": manifest.get("privacy_mode") if isinstance(manifest, dict) else None,
        "failures": failures,
    }


def verify(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if resolved.is_file() and resolved.suffix.lower() == ".zip":
        return verify_bundle(resolved)
    if resolved.is_dir() and (resolved / "baseline_metadata.json").is_file():
        return verify_baseline(resolved)
    if resolved.is_file() and resolved.suffix.lower() == ".json":
        return verify_corpus(resolved)
    return {"valid": False, "kind": "unknown", "failures": ["Unsupported evidence path."]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dependency-light verifier for Numen release corpus, baseline, or evidence ZIP."
    )
    parser.add_argument("path")
    args = parser.parse_args(argv)
    result = verify(Path(args.path))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result.get("valid") else 5


if __name__ == "__main__":
    sys.exit(main())
