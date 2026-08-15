from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.asr.model_source import is_immutable_model_revision, is_model_content_digest
from app.evaluation.identity import semantic_identity, sha256_file
from app.storage.manifest import now_utc_iso, read_json, write_json


@dataclass(frozen=True, slots=True)
class ArtifactIntegrityRecord:
    path: str
    size_bytes: int
    sha256: str
    kind: str = "evaluation"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArtifactIntegrityRecord:
        return cls(
            path=str(payload["path"]),
            size_bytes=int(payload["size_bytes"]),
            sha256=str(payload["sha256"]),
            kind=str(payload.get("kind", "evaluation")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvaluationArtifactStore:
    """Atomic, run-scoped storage with independently verifiable content hashes."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, relative_path: str | Path) -> Path:
        destination = (self.root / relative_path).resolve()
        try:
            destination.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("Artifact path escapes evaluation root.") from exc
        return destination

    def sample_dir(self, sample_id: str) -> Path:
        if not sample_id or any(part in {"", ".", ".."} for part in Path(sample_id).parts):
            raise ValueError("Unsafe sample_id.")
        path = self._path(Path("samples") / sample_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_json(self, relative_path: str | Path, payload: dict[str, Any]) -> Path:
        destination = self._path(relative_path)
        write_json(destination, payload)
        return destination

    def read_json(self, relative_path: str | Path) -> dict[str, Any]:
        return read_json(self._path(relative_path))

    def copy_file(self, source: Path, relative_path: str | Path) -> Path:
        destination = self._path(relative_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            with source.open("rb") as input_stream, temporary.open("wb") as output_stream:
                shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
                output_stream.flush()
                os.fsync(output_stream.fileno())
            shutil.copystat(source, temporary)
            os.replace(temporary, destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return destination

    def record(self, relative_path: str | Path, *, kind: str = "evaluation") -> ArtifactIntegrityRecord:
        path = self._path(relative_path)
        stat = path.stat()
        return ArtifactIntegrityRecord(
            path=path.relative_to(self.root).as_posix(),
            size_bytes=int(stat.st_size),
            sha256=sha256_file(path),
            kind=kind,
        )

    def verify(self, record: ArtifactIntegrityRecord | dict[str, Any]) -> bool:
        item = (
            record
            if isinstance(record, ArtifactIntegrityRecord)
            else ArtifactIntegrityRecord.from_dict(record)
        )
        path = self._path(item.path)
        if not path.is_file() or path.is_symlink():
            return False
        stat = path.stat()
        return int(stat.st_size) == item.size_bytes and sha256_file(path) == item.sha256

    def write_integrity_manifest(
        self,
        records: list[ArtifactIntegrityRecord] | tuple[ArtifactIntegrityRecord, ...],
        *,
        relative_path: str | Path = "artifact_manifest.json",
    ) -> Path:
        unique = {item.path: item for item in records}
        payload = {
            "schema_version": 1,
            "created_at_utc": now_utc_iso(),
            "artifacts": [unique[key].to_dict() for key in sorted(unique)],
        }
        return self.write_json(relative_path, payload)

    def verify_integrity_manifest(
        self,
        relative_path: str | Path = "artifact_manifest.json",
    ) -> tuple[bool, tuple[str, ...]]:
        payload = self.read_json(relative_path)
        failures: list[str] = []
        for raw in payload.get("artifacts", []):
            record = ArtifactIntegrityRecord.from_dict(dict(raw))
            if not self.verify(record):
                failures.append(record.path)
        return not failures, tuple(failures)


def verify_quality_run_integrity(directory: Path | str) -> tuple[bool, tuple[str, ...]]:
    """Verify hashed artifacts and the authoritative projections copied into run.json."""

    root = Path(directory).expanduser().resolve()
    failures: list[str] = []
    run_path = root / "run.json"
    manifest_path = root / "artifact_manifest.json"
    if not run_path.is_file() or run_path.is_symlink():
        failures.append("run.json is missing or is not a regular file.")
    if not manifest_path.is_file() or manifest_path.is_symlink():
        failures.append("artifact_manifest.json is missing or is not a regular file.")
    if failures:
        return False, tuple(failures)

    try:
        run = read_json(run_path)
    except Exception as exc:
        return False, (f"run.json is invalid: {type(exc).__name__}: {exc}",)
    try:
        artifact_manifest = read_json(manifest_path)
    except Exception as exc:
        return False, (f"artifact_manifest.json is invalid: {type(exc).__name__}: {exc}",)

    expected_manifest_sha = run.get("artifact_manifest_sha256")
    actual_manifest_sha = sha256_file(manifest_path)
    if expected_manifest_sha != actual_manifest_sha:
        failures.append("artifact_manifest.json SHA-256 does not match run.json.")

    raw_records = artifact_manifest.get("artifacts", [])
    if not isinstance(raw_records, list):
        failures.append("artifact_manifest.json artifacts must be an array.")
        raw_records = []
    record_paths = [str(item.get("path", "")) for item in raw_records if isinstance(item, dict)]
    if len(record_paths) != len(set(record_paths)):
        failures.append("artifact_manifest.json contains duplicate artifact paths.")

    authoritative_files = {
        "aggregate.json": "aggregate",
        "buckets.json": "buckets",
        "environment.json": "environment",
        "qualification.json": "qualification",
    }
    required_paths = {*authoritative_files, "per_sample.json", "run_state.json"}
    if int(run.get("schema_version", 1) or 1) >= 3:
        required_paths.update(
            {
                "corpus_manifest.json",
                "corpus_qualification.json",
                "corpus_revision.json",
                "evaluation_policy.json",
            }
        )
    missing_records = sorted(required_paths - set(record_paths))
    if missing_records:
        failures.append(f"Integrity manifest omits required run artifacts: {missing_records}")

    try:
        valid, artifact_failures = EvaluationArtifactStore(root).verify_integrity_manifest()
    except Exception as exc:
        failures.append(f"Artifact verification failed: {type(exc).__name__}: {exc}")
    else:
        failures.extend(f"Artifact hash mismatch: {path}" for path in artifact_failures)
        if not valid and not artifact_failures:
            failures.append("Artifact integrity verification failed.")

    for relative_path, run_key in authoritative_files.items():
        path = root / relative_path
        try:
            payload = read_json(path)
        except Exception as exc:
            failures.append(f"{relative_path} is invalid: {type(exc).__name__}: {exc}")
            continue
        if payload != run.get(run_key):
            failures.append(f"run.json field {run_key!r} does not match {relative_path}.")

    per_sample_path = root / "per_sample.json"
    try:
        per_sample = read_json(per_sample_path)
    except Exception as exc:
        failures.append(f"per_sample.json is invalid: {type(exc).__name__}: {exc}")
    else:
        if per_sample.get("samples") != run.get("samples"):
            failures.append("run.json field 'samples' does not match per_sample.json.")

    aggregate = run.get("aggregate")
    if isinstance(aggregate, dict) and run.get("metric_availability") != aggregate.get("metric_availability"):
        failures.append("run.json metric_availability does not match aggregate.json.")

    environment = run.get("environment")
    if isinstance(environment, dict):
        identity_links = {
            "source_identity": "source_identity",
            "dependency_identity": "dependency_identity",
            "model_identity": "model_identity",
        }
        for run_key, environment_key in identity_links.items():
            environment_value = environment.get(environment_key)
            if environment_value and run.get(run_key) != environment_value:
                failures.append(f"run.json field {run_key!r} does not match environment.json.")
        qualification = run.get("qualification", {})
        release_eligible = bool(
            isinstance(qualification, dict) and qualification.get("release_eligible")
        )
        if release_eligible:
            if environment.get("model_identity_complete") is not True:
                failures.append("Release-eligible run has an incomplete model identity.")
            revision = environment.get("model_revision")
            model_identifier = environment.get("model_identifier")
            model_files_sha256 = environment.get("model_files_sha256")
            local_model = is_model_content_digest(
                model_files_sha256 if isinstance(model_files_sha256, str) else None
            )
            if not isinstance(model_identifier, str) or not model_identifier.strip():
                failures.append("Release-eligible run has no explicit model identifier.")
            if model_files_sha256 is not None and not local_model:
                failures.append("Release-eligible run has an invalid local-model SHA-256.")
            if not isinstance(revision, str) or not revision.strip():
                failures.append("Release-eligible run has no explicit model revision.")
            elif not is_immutable_model_revision(
                revision,
                local_model=local_model,
            ):
                failures.append("Release-eligible run has no immutable model revision.")
        packages = environment.get("packages")
        if isinstance(packages, dict) and environment.get("model_identity"):
            from app.evaluation.environment import calculate_model_identity

            expected_model_identity = calculate_model_identity(
                packages,
                model_identifier=(
                    str(environment["model_identifier"])
                    if environment.get("model_identifier") is not None
                    else None
                ),
                model_revision=(
                    str(environment["model_revision"])
                    if environment.get("model_revision") is not None
                    else None
                ),
                model_files_sha256=(
                    str(environment["model_files_sha256"])
                    if environment.get("model_files_sha256") is not None
                    else None
                ),
            )
            if expected_model_identity != environment.get("model_identity"):
                failures.append("environment.json model identity does not match its revision/files.")

    if int(run.get("schema_version", 1) or 1) >= 3:
        try:
            revision = read_json(root / "corpus_revision.json")
        except Exception as exc:
            failures.append(f"corpus_revision.json is invalid: {type(exc).__name__}: {exc}")
        else:
            revision_links = {
                "root_sha256": "corpus_identity",
                "revision": "corpus_revision",
                "normalization_digest": "normalization_policy_digest",
                "annotation_guide_digest": "annotation_guide_digest",
                "data_governance_digest": "data_governance_digest",
            }
            for revision_key, run_key in revision_links.items():
                if revision.get(revision_key) != run.get(run_key):
                    failures.append(f"run.json field {run_key!r} does not match corpus_revision.json.")
        try:
            policy = read_json(root / "evaluation_policy.json")
        except Exception as exc:
            failures.append(f"evaluation_policy.json is invalid: {type(exc).__name__}: {exc}")
        else:
            if semantic_identity(policy) != run.get("evaluation_policy_identity"):
                failures.append("run.json evaluation policy identity does not match policy bytes.")
            if int(policy.get("schema_version", 1) or 1) >= 2:
                qualification = run.get("qualification", {})
                if not isinstance(qualification, dict):
                    failures.append("Schema v2 run has no structured qualification result.")
                else:
                    if qualification.get("release_eligible") is not False:
                        failures.append(
                            "Schema v2 run cannot issue final release_eligible without a closure decision."
                        )
                    if not isinstance(qualification.get("absolute_quality_eligible"), bool):
                        failures.append("Schema v2 run has no absolute quality verdict.")
                    if not isinstance(qualification.get("absolute_quality_gates_passed"), bool):
                        failures.append("Schema v2 run has no absolute metric gate verdict.")

    try:
        state = read_json(root / "run_state.json")
    except Exception as exc:
        failures.append(f"run_state.json is invalid: {type(exc).__name__}: {exc}")
    else:
        for key in ("run_id", "corpus_identity", "evaluation_policy_identity", "source_identity"):
            if state.get(key) != run.get(key):
                failures.append(f"run.json field {key!r} does not match run_state.json.")
        configuration = run.get("configuration")
        if isinstance(configuration, dict) and state.get("configuration_identity") != configuration.get(
            "configuration_identity"
        ):
            failures.append("run.json configuration identity does not match run_state.json.")

    return not failures, tuple(failures)


__all__ = [
    "ArtifactIntegrityRecord",
    "EvaluationArtifactStore",
    "verify_quality_run_integrity",
]
