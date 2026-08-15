from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from typing import Any

from app.asr.model_source import is_immutable_model_revision, is_model_content_digest
from app.evaluation.artifacts import verify_quality_run_integrity
from app.evaluation.identity import sha256_file
from app.evaluation.manifest import CORPUS_SCHEMA_VERSION, CorpusManifest, CorpusState
from app.evaluation.qualification import (
    QualificationPolicy,
    load_qualification_policy,
    metric_acceptance_issues,
    metric_qualification_issues,
)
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


def _policy_at_least_full_release(policy: QualificationPolicy) -> None:
    full = load_qualification_policy("full_release")
    if not policy.release:
        raise ValueError("Cannot promote with a non-release evaluation policy.")
    for name, required in full.required_metrics.items():
        candidate = policy.required_metrics.get(name)
        if candidate is None or not candidate.required:
            raise ValueError(f"Release policy weakens required metric {name!r}.")
        if (
            candidate.minimum_denominator < required.minimum_denominator
            or candidate.minimum_sample_count < required.minimum_sample_count
            or candidate.minimum_coverage_seconds < required.minimum_coverage_seconds
        ):
            raise ValueError(f"Release policy weakens coverage for metric {name!r}.")
    for name, required in full.corpus_requirements.items():
        candidate = policy.corpus_requirements.get(name)
        if isinstance(required, bool):
            if required and candidate is not True:
                raise ValueError(f"Release policy weakens corpus requirement {name!r}.")
        elif isinstance(required, int | float):
            if not isinstance(candidate, int | float) or float(candidate) < float(required):
                raise ValueError(f"Release policy weakens corpus requirement {name!r}.")
        elif isinstance(required, list) and not set(required).issubset(set(candidate or [])):
            raise ValueError(f"Release policy weakens corpus requirement {name!r}.")


def _validate_stage9_promotion(
    source: Path,
    run: dict[str, Any],
    *,
    release_decision_path: Path | None = None,
) -> dict[str, Any] | None:
    environment = run.get("environment", {})
    if not isinstance(environment, dict) or environment.get("source_clean") is not True:
        raise ValueError("Cannot promote a Stage 9 baseline from dirty or unverified source.")
    if environment.get("git_dirty") is not False:
        raise ValueError("Cannot promote a Stage 9 baseline when git_dirty is not explicitly false.")
    if not environment.get("model_identity_complete"):
        raise ValueError("Cannot promote a baseline without a pinned model revision identity.")
    if not isinstance(environment.get("model_identifier"), str) or not str(
        environment.get("model_identifier")
    ).strip():
        raise ValueError("Cannot promote a baseline without an explicit model identifier.")
    model_files_sha256 = environment.get("model_files_sha256")
    local_model = is_model_content_digest(
        model_files_sha256 if isinstance(model_files_sha256, str) else None
    )
    if model_files_sha256 is not None and not local_model:
        raise ValueError("Cannot promote a baseline with an invalid local-model SHA-256.")
    if not isinstance(environment.get("model_revision"), str) or not str(
        environment.get("model_revision")
    ).strip():
        raise ValueError("Cannot promote a baseline without an explicit model revision.")
    if not is_immutable_model_revision(
        str(environment["model_revision"]),
        local_model=local_model,
    ):
        raise ValueError("Cannot promote a baseline without an immutable model revision.")
    qualification = run.get("qualification", {})
    if not isinstance(qualification, dict):
        raise ValueError("Cannot promote a run without qualification evidence.")
    decision: dict[str, Any] | None = None
    if not qualification.get("release_eligible"):
        if not qualification.get("absolute_quality_eligible"):
            raise ValueError("Cannot promote a run that failed absolute quality qualification.")
        if release_decision_path is None:
            raise ValueError("A schema v2 run requires --release-decision for baseline promotion.")
        from app.evaluation.release_decision import validate_release_decision

        decision = read_json(release_decision_path)
        failures = validate_release_decision(decision)
        if failures or decision.get("release_eligible") is not True:
            raise ValueError(f"Release decision is not eligible or valid: {list(failures)}")
        if decision.get("run_id") != run.get("run_id"):
            raise ValueError("Release decision belongs to another candidate run.")
        identities = decision.get("identities", {})
        if identities.get("candidate_run_sha256") != sha256_file(source / "run.json"):
            raise ValueError("Release decision candidate run digest does not match run.json.")
    if int(run.get("schema_version", 1) or 1) < 3:
        raise ValueError("Release baseline promotion requires quality-run schema v3.")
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
    corpus_path = source / "corpus_manifest.json"
    policy_path = source / "evaluation_policy.json"
    revision_path = source / "corpus_revision.json"
    for path in (corpus_path, policy_path, revision_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Release promotion requires {path.name} as a regular artifact.")
    corpus = CorpusManifest.from_dict(read_json(corpus_path))
    if corpus.schema_version != CORPUS_SCHEMA_VERSION or corpus.state is not CorpusState.FROZEN:
        raise ValueError("Release promotion requires a frozen corpus schema v2 manifest.")
    if not corpus.samples:
        raise ValueError("Release promotion refuses an empty corpus manifest.")
    if not corpus.corpus_revision or not corpus.frozen_at_utc:
        raise ValueError("Release promotion requires corpus_revision and frozen_at_utc.")
    if not all(
        (
            corpus.annotation_guide_path,
            corpus.annotation_guide_digest,
            corpus.normalization_policy_path,
            corpus.normalization_policy_digest,
            corpus.data_governance_path,
            corpus.data_governance_digest,
        )
    ):
        raise ValueError("Release promotion requires all content-addressed corpus support files.")
    if any(
        sample.audio_size_bytes is None
        or sample.reference_size_bytes is None
        or not sample.license_record_id
        or not sample.consent_record_id
        for sample in corpus.samples
    ):
        raise ValueError("Release corpus samples require byte sizes and license/consent record IDs.")
    corpus_samples = {sample.sample_id: sample for sample in corpus.samples}
    run_samples = run.get("samples", [])
    if not isinstance(run_samples, list) or not all(isinstance(item, dict) for item in run_samples):
        raise ValueError("Release promotion requires structured per-sample results.")
    indexed_run_samples = {str(item.get("sample_id", "")): item for item in run_samples}
    if len(indexed_run_samples) != len(run_samples) or set(indexed_run_samples) != set(corpus_samples):
        raise ValueError("Release run sample IDs must exactly match the frozen corpus.")
    for sample_id, item in indexed_run_samples.items():
        corpus_sample = corpus_samples[sample_id]
        if item.get("status") != "completed":
            raise ValueError(f"Release sample {sample_id!r} did not complete.")
        if item.get("reference_sha256") != corpus_sample.reference_sha256:
            raise ValueError(f"Release sample {sample_id!r} uses another reference revision.")
        if item.get("source_group_id") != corpus_sample.source_group_id:
            raise ValueError(f"Release sample {sample_id!r} uses another source group.")
        if not item.get("plan_hash"):
            raise ValueError(f"Release sample {sample_id!r} has no execution plan hash.")
    revision = read_json(revision_path)
    if revision.get("root_sha256") != run.get("corpus_identity"):
        raise ValueError("Corpus revision root does not match run corpus_identity.")
    if revision.get("revision") != run.get("corpus_revision"):
        raise ValueError("Corpus revision identifier does not match run.json.")
    revision_links = {
        "normalization_policy_digest": "normalization_digest",
        "annotation_guide_digest": "annotation_guide_digest",
        "data_governance_digest": "data_governance_digest",
    }
    for key, revision_key in revision_links.items():
        expected = revision.get(revision_key)
        if expected != run.get(key):
            raise ValueError(f"Corpus revision {key} does not match run.json.")
    policy = QualificationPolicy.from_dict(read_json(policy_path))
    _policy_at_least_full_release(policy)
    availability = run.get("metric_availability", {})
    if not isinstance(availability, dict):
        raise ValueError("Cannot promote a run without metric availability envelopes.")
    missing_required = sorted(
        name
        for name, requirement in policy.required_metrics.items()
        if requirement.required and name not in availability
    )
    if missing_required:
        raise ValueError(
            "Cannot promote a run with missing required metric envelopes: " f"{missing_required}."
        )
    if metric_qualification_issues(availability):
        raise ValueError("Cannot promote a run with unavailable required metrics.")
    if policy.schema_version >= 2 and metric_acceptance_issues(availability):
        raise ValueError("Cannot promote a run with failed absolute metric gates.")
    if policy.identity != run.get("evaluation_policy_identity"):
        raise ValueError("Evaluation policy bytes do not match run policy identity.")
    valid, failures = verify_quality_run_integrity(source)
    if not valid:
        raise ValueError(f"Run artifact integrity verification failed: {list(failures)}")
    return decision


def create_baseline(
    run_directory: Path | str,
    destination: Path | str,
    *,
    release_decision_path: Path | str | None = None,
) -> Path:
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
    resolved_decision_path = (
        None if release_decision_path is None else Path(release_decision_path).expanduser().resolve()
    )
    decision = (
        _validate_stage9_promotion(
            source,
            run,
            release_decision_path=resolved_decision_path,
        )
        if stage9
        else None
    )
    if target.exists():
        raise FileExistsError(f"Baseline destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(source, temporary)
    if decision is not None:
        write_json(temporary / "release_decision.json", decision)
    metadata: dict[str, Any] = {
        "schema_version": 3 if decision is not None else 2,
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
        "source_content_sha256": directory_hash(temporary),
        "corpus_revision": run.get("corpus_revision"),
        "corpus_root_sha256": run.get("corpus_identity"),
        "normalization_policy_digest": run.get("normalization_policy_digest"),
        "annotation_guide_digest": run.get("annotation_guide_digest"),
        "data_governance_digest": run.get("data_governance_digest"),
        "evaluation_policy_id": read_json(source / "evaluation_policy.json").get("policy_id")
        if stage9
        else None,
        "release_decision_id": None if decision is None else decision.get("decision_id"),
        "release_decision_sha256": (
            None if decision is None else sha256_file(temporary / "release_decision.json")
        ),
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
    if digest.hexdigest() != expected:
        return False
    run_path = root / "run.json"
    if not run_path.is_file():
        return False
    run = read_json(run_path)
    links = {
        "corpus_root_sha256": "corpus_identity",
        "corpus_revision": "corpus_revision",
        "normalization_policy_digest": "normalization_policy_digest",
        "annotation_guide_digest": "annotation_guide_digest",
        "data_governance_digest": "data_governance_digest",
    }
    if not all(metadata.get(metadata_key) == run.get(run_key) for metadata_key, run_key in links.items()):
        return False
    if int(metadata.get("schema_version", 1) or 1) >= 3:
        decision_path = root / "release_decision.json"
        if not decision_path.is_file() or decision_path.is_symlink():
            return False
        from app.evaluation.release_decision import validate_release_decision

        decision = read_json(decision_path)
        if validate_release_decision(decision) or decision.get("release_eligible") is not True:
            return False
        if decision.get("decision_id") != metadata.get("release_decision_id"):
            return False
        if sha256_file(decision_path) != metadata.get("release_decision_sha256"):
            return False
        if decision.get("run_id") != run.get("run_id"):
            return False
        identities = decision.get("identities", {})
        if not isinstance(identities, dict) or identities.get(
            "candidate_run_sha256"
        ) != sha256_file(run_path):
            return False
    return True


__all__ = ["create_baseline", "directory_hash", "verify_baseline"]
