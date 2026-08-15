from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.evaluation.artifacts import verify_quality_run_integrity
from app.evaluation.identity import semantic_identity, sha256_bytes, sha256_file
from app.storage.manifest import now_utc_iso, read_json, write_json

RELEASE_DECISION_SCHEMA_VERSION = 3
RELEASE_DECISION_PROTOCOL = "product_challenge_v2"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_GATES = (
    "corpus",
    "environment",
    "execution",
    "metric_measurement",
    "absolute_quality",
    "stability",
    "regression",
    "artifact_integrity",
    "baseline",
)
_REQUIRED_EVIDENCE = (
    "absolute_quality_result",
    "artifact_manifest",
    "baseline_run",
    "baseline_stability",
    "candidate_run",
    "candidate_stability",
    "policy",
    "regression_result",
    "regression_rules",
)
_IDENTITY_FIELDS = (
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
)


class ReleaseGateStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_EVALUATED = "not_evaluated"


@dataclass(frozen=True, slots=True)
class ReleaseGate:
    status: ReleaseGateStatus
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"status": self.status.value, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class EvidenceLink:
    sha256: str
    size_bytes: int

    @classmethod
    def from_path(cls, path: Path | str) -> EvidenceLink:
        source = Path(path).expanduser().resolve()
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Release evidence must be a regular file: {source.name!r}.")
        return cls(sha256=sha256_file(source), size_bytes=source.stat().st_size)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _gate(condition: bool, passed: str, failed: str) -> ReleaseGate:
    return ReleaseGate(
        status=ReleaseGateStatus.PASSED if condition else ReleaseGateStatus.FAILED,
        reason=passed if condition else failed,
    )


def _run_json(path: Path | str) -> Path:
    resolved = Path(path).expanduser().resolve()
    return resolved / "run.json" if resolved.is_dir() else resolved


def _stability_matches(run: Mapping[str, Any], stability: Mapping[str, Any]) -> bool:
    identity_keys = (
        "corpus_identity",
        "evaluation_policy_identity",
        "source_identity",
        "dependency_identity",
        "model_identity",
    )
    if any(stability.get(key) != run.get(key) for key in identity_keys):
        return False
    run_ids = stability.get("run_ids", [])
    return isinstance(run_ids, list) and run.get("run_id") in run_ids


def _baseline_integrity(path: Path) -> bool:
    root = path if path.is_dir() else path.parent
    if (root / "baseline_metadata.json").is_file():
        from app.evaluation.baseline import verify_baseline

        try:
            return verify_baseline(root)
        except (OSError, ValueError):
            return False
    valid, _ = verify_quality_run_integrity(root)
    return valid


def create_release_decision(
    *,
    candidate_run_path: Path | str,
    baseline_run_path: Path | str,
    candidate_stability_path: Path | str,
    baseline_stability_path: Path | str,
    regression_rules_path: Path | str,
    regression_result_path: Path | str,
    absolute_quality_result_path: Path | str,
    evidence_overrides: Mapping[str, Path | str] | None = None,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    candidate_path = _run_json(candidate_run_path)
    baseline_path = _run_json(baseline_run_path)
    candidate_root = candidate_path.parent
    policy_path = candidate_root / "evaluation_policy.json"
    artifact_manifest_path = candidate_root / "artifact_manifest.json"
    source_paths = {
        "absolute_quality_result": Path(absolute_quality_result_path).expanduser().resolve(),
        "artifact_manifest": artifact_manifest_path,
        "baseline_run": baseline_path,
        "baseline_stability": Path(baseline_stability_path).expanduser().resolve(),
        "candidate_run": candidate_path,
        "candidate_stability": Path(candidate_stability_path).expanduser().resolve(),
        "policy": policy_path,
        "regression_result": Path(regression_result_path).expanduser().resolve(),
        "regression_rules": Path(regression_rules_path).expanduser().resolve(),
    }
    evidence_paths = dict(source_paths)
    projection_links = {
        "candidate_run": (candidate_path, "source_run_sha256"),
        "baseline_run": (baseline_path, "source_run_sha256"),
        "artifact_manifest": (artifact_manifest_path, "source_artifact_manifest_sha256"),
        "regression_result": (
            Path(regression_result_path).expanduser().resolve(),
            "source_regression_result_sha256",
        ),
        "absolute_quality_result": (
            Path(absolute_quality_result_path).expanduser().resolve(),
            "source_absolute_quality_sha256",
        ),
    }
    if evidence_overrides is not None:
        unknown = sorted(set(evidence_overrides) - set(evidence_paths))
        if unknown:
            raise ValueError(f"Unknown release evidence override keys: {unknown}")
        unsafe = sorted(set(evidence_overrides) - set(projection_links))
        if unsafe:
            raise ValueError(
                "Only privacy projections with explicit source bindings may override release "
                f"evidence: {unsafe}"
            )
        evidence_paths.update(
            {name: Path(path).expanduser().resolve() for name, path in evidence_overrides.items()}
        )
        for name, (source, digest_field) in projection_links.items():
            if name not in evidence_overrides:
                continue
            projection = read_json(evidence_paths[name])
            if projection.get(digest_field) != sha256_file(source):
                raise ValueError(f"Release evidence projection {name!r} does not bind its source bytes.")
    evidence = {
        name: EvidenceLink.from_path(path).to_dict() for name, path in evidence_paths.items()
    }

    candidate = read_json(candidate_path)
    baseline = read_json(baseline_path)
    policy = read_json(policy_path)
    candidate_stability = read_json(source_paths["candidate_stability"])
    baseline_stability = read_json(source_paths["baseline_stability"])
    regression = read_json(source_paths["regression_result"])
    regression_rules = read_json(source_paths["regression_rules"])
    absolute_quality = read_json(source_paths["absolute_quality_result"])
    qualification = candidate.get("qualification", {})
    environment = candidate.get("environment", {})
    aggregate = candidate.get("aggregate", {})

    candidate_integrity, candidate_failures = verify_quality_run_integrity(candidate_root)
    baseline_integrity = _baseline_integrity(Path(baseline_run_path).expanduser().resolve())
    try:
        from app.evaluation.pcq_contract import load_pcq_lock

        trusted_lock = load_pcq_lock(version="v2")
        trusted_policy_identity = trusted_lock["qualification_policy"]["semantic_identity"]
        trusted_rules_sha256 = trusted_lock["regression_rules"]["sha256"]
    except (KeyError, OSError, TypeError, ValueError):
        trusted_policy_identity = None
        trusted_rules_sha256 = None
    policy_v2 = (
        int(policy.get("schema_version", 0) or 0) == 2
        and policy.get("profile") == RELEASE_DECISION_PROTOCOL
        and policy.get("release") is True
        and isinstance(policy.get("metadata"), Mapping)
        and policy["metadata"].get("threshold_status") == "approved"
        and isinstance(policy["metadata"].get("threshold_approval_sha256"), str)
        and _SHA256_RE.fullmatch(str(policy["metadata"]["threshold_approval_sha256"])) is not None
        and semantic_identity(policy) == trusted_policy_identity
        and candidate.get("evaluation_policy_identity") == trusted_policy_identity
    )
    regression_rules_v2 = (
        regression_rules.get("schema_version") == 2
        and regression_rules.get("rules_id") == "numen-product-challenge-regression-v2"
        and isinstance(regression_rules.get("metadata"), Mapping)
        and regression_rules["metadata"].get("threshold_status") == "approved"
        and isinstance(regression_rules["metadata"].get("threshold_approval_sha256"), str)
        and _SHA256_RE.fullmatch(
            str(regression_rules["metadata"]["threshold_approval_sha256"])
        )
        is not None
        and sha256_file(Path(regression_rules_path).expanduser().resolve()) == trusted_rules_sha256
    )
    regression_comparison = regression.get("comparison", {})
    regression_identities = (
        regression_comparison.get("identities", {})
        if isinstance(regression_comparison, Mapping)
        else {}
    )
    regression_binding_ok = bool(
        regression.get("schema_version") == 2
        and regression.get("regression_rules_sha256")
        == sha256_file(source_paths["regression_rules"])
        and isinstance(regression_comparison, Mapping)
        and regression_comparison.get("schema_version") == 3
        and regression_comparison.get("baseline_run_id") == baseline.get("run_id")
        and regression_comparison.get("candidate_run_id") == candidate.get("run_id")
        and regression_comparison.get("corpus_identity") == candidate.get("corpus_identity")
        and isinstance(regression_identities, Mapping)
        and regression_identities.get("evaluation_policy_identity")
        == candidate.get("evaluation_policy_identity")
        and regression_identities.get("baseline_source_identity") == baseline.get("source_identity")
        and regression_identities.get("candidate_source_identity") == candidate.get("source_identity")
        and regression_identities.get("dependency_identity") == candidate.get("dependency_identity")
        and regression_identities.get("model_identity") == candidate.get("model_identity")
        and regression_identities.get("hardware_label") == candidate.get("hardware_label")
    )
    qualification_matches = absolute_quality == qualification
    candidate_stability_ok = (
        _stability_matches(candidate, candidate_stability)
        and candidate_stability.get("complete") is True
        and candidate_stability.get("performance_claim_eligible") is True
    )
    baseline_stability_ok = (
        _stability_matches(baseline, baseline_stability)
        and baseline_stability.get("complete") is True
        and baseline_stability.get("performance_claim_eligible") is True
    )
    gates = {
        "corpus": _gate(
            bool(isinstance(qualification, Mapping) and qualification.get("corpus_qualified")),
            "Frozen corpus qualification passed.",
            "Frozen corpus qualification did not pass.",
        ),
        "environment": _gate(
            bool(
                isinstance(environment, Mapping)
                and environment.get("source_clean") is True
                and environment.get("git_dirty") is False
                and environment.get("model_identity_complete") is True
            ),
            "Source and model identities are release-qualified.",
            "Source cleanliness or pinned model identity is incomplete.",
        ),
        "execution": _gate(
            bool(
                isinstance(qualification, Mapping)
                and qualification.get("runtime_prerequisites_satisfied") is True
                and int(aggregate.get("failed_sample_count", 0) or 0) == 0
            ),
            "All samples and required execution stages completed.",
            "A sample or required execution stage failed.",
        ),
        "metric_measurement": _gate(
            bool(isinstance(qualification, Mapping) and qualification.get("required_metrics_measured")),
            "Every required metric has sufficient measured coverage.",
            "At least one required metric lacks sufficient measured coverage.",
        ),
        "absolute_quality": _gate(
            bool(
                policy_v2
                and qualification_matches
                and isinstance(qualification, Mapping)
                and qualification.get("absolute_quality_eligible") is True
                and qualification.get("absolute_quality_gates_passed") is True
            ),
            "Every required absolute quality bound passed.",
            "The approved schema v2 threshold contract or an absolute quality gate did not pass.",
        ),
        "stability": _gate(
            candidate_stability_ok and baseline_stability_ok,
            "Candidate and baseline stability evidence are complete.",
            "Candidate or baseline stability evidence is missing, incompatible, or incomplete.",
        ),
        "regression": _gate(
            regression_rules_v2
            and regression_binding_ok
            and regression.get("passed") is True
            and regression.get("violations") == [],
            "Regression and non-inferiority gates passed.",
            "Approved regression rules are missing, evidence is unbound, or a gate failed.",
        ),
        "artifact_integrity": _gate(
            candidate_integrity,
            "Candidate artifact manifest and projections are intact.",
            f"Candidate artifact integrity failed ({len(candidate_failures)} failure(s)).",
        ),
        "baseline": _gate(
            baseline_integrity,
            "Baseline integrity is verified.",
            "Baseline integrity could not be verified.",
        ),
    }
    release_eligible = all(item.status is ReleaseGateStatus.PASSED for item in gates.values())
    issues = [item.reason for item in gates.values() if item.status is not ReleaseGateStatus.PASSED]
    hardware_label = candidate.get("hardware_label")
    body: dict[str, Any] = {
        "schema_version": RELEASE_DECISION_SCHEMA_VERSION,
        "protocol": RELEASE_DECISION_PROTOCOL,
        "generated_at_utc": now_utc_iso(),
        "run_id": candidate.get("run_id"),
        "release_eligible": release_eligible,
        "gates": {name: gate.to_dict() for name, gate in sorted(gates.items())},
        "issues": issues,
        "identities": {
            "corpus_identity": candidate.get("corpus_identity"),
            "evaluation_policy_identity": candidate.get("evaluation_policy_identity"),
            "source_identity": candidate.get("source_identity"),
            "dependency_identity": candidate.get("dependency_identity"),
            "model_identity": candidate.get("model_identity"),
            "hardware_identity": semantic_identity({"hardware_label": hardware_label}),
            "candidate_run_sha256": sha256_file(candidate_path),
            "baseline_run_sha256": sha256_file(baseline_path),
            "artifact_manifest_sha256": sha256_file(artifact_manifest_path),
            "policy_sha256": sha256_file(policy_path),
            "regression_rules_sha256": sha256_file(
                Path(regression_rules_path).expanduser().resolve()
            ),
            "regression_result_sha256": sha256_file(
                Path(regression_result_path).expanduser().resolve()
            ),
            "candidate_stability_sha256": sha256_file(
                Path(candidate_stability_path).expanduser().resolve()
            ),
            "baseline_stability_sha256": sha256_file(
                Path(baseline_stability_path).expanduser().resolve()
            ),
            "absolute_quality_sha256": sha256_file(
                Path(absolute_quality_result_path).expanduser().resolve()
            ),
        },
        "baseline_run_id": baseline.get("run_id"),
        "evidence": evidence,
    }
    decision = {**body, "decision_id": semantic_identity(body)}
    failures = validate_release_decision(decision)
    if failures:
        raise ValueError(f"Constructed release decision is invalid: {list(failures)}")
    if output_path is not None:
        write_json(Path(output_path).expanduser().resolve(), decision)
    return decision


def validate_release_decision(
    payload: Mapping[str, Any],
    *,
    evidence_bytes: Mapping[str, bytes] | None = None,
) -> tuple[str, ...]:
    failures: list[str] = []
    allowed_fields = {
        "schema_version",
        "protocol",
        "generated_at_utc",
        "run_id",
        "release_eligible",
        "gates",
        "issues",
        "identities",
        "baseline_run_id",
        "evidence",
        "decision_id",
        "privacy_mode",
        "source_artifact_manifest_sha256",
    }
    unknown_fields = sorted(set(payload) - allowed_fields)
    if unknown_fields:
        failures.append(f"Unknown release decision fields: {unknown_fields}")
    if int(payload.get("schema_version", 0) or 0) != RELEASE_DECISION_SCHEMA_VERSION:
        failures.append("Unsupported release decision schema.")
    if payload.get("protocol") != RELEASE_DECISION_PROTOCOL:
        failures.append("Release decision protocol is not product_challenge_v2.")
    body = {
        key: value
        for key, value in payload.items()
        if key not in {"decision_id", "privacy_mode", "source_artifact_manifest_sha256"}
    }
    if payload.get("decision_id") != semantic_identity(body):
        failures.append("Release decision identity does not match its canonical contents.")

    gates = payload.get("gates", {})
    if not isinstance(gates, Mapping):
        failures.append("Release decision gates must be an object.")
        gates = {}
    unknown_gates = sorted(set(gates) - set(_REQUIRED_GATES))
    if unknown_gates:
        failures.append(f"Unknown release decision gates: {unknown_gates}")
    for name in _REQUIRED_GATES:
        gate = gates.get(name)
        if not isinstance(gate, Mapping) or gate.get("status") not in {
            item.value for item in ReleaseGateStatus
        }:
            failures.append(f"Required release gate {name!r} is missing or invalid.")
    computed_release = bool(gates) and all(
        isinstance(gates.get(name), Mapping)
        and gates[name].get("status") == ReleaseGateStatus.PASSED.value
        for name in _REQUIRED_GATES
    )
    if payload.get("release_eligible") is not computed_release:
        failures.append("release_eligible does not match the required gate conjunction.")

    identities = payload.get("identities", {})
    if not isinstance(identities, Mapping):
        failures.append("Release decision identities must be an object.")
        identities = {}
    for name in _IDENTITY_FIELDS:
        if not isinstance(identities.get(name), str) or not _SHA256_RE.fullmatch(str(identities[name])):
            failures.append(f"Release decision has no valid {name}.")
    if payload.get("source_artifact_manifest_sha256") is not None and payload.get(
        "source_artifact_manifest_sha256"
    ) != identities.get("artifact_manifest_sha256"):
        failures.append("Closure source artifact manifest does not match the release decision.")

    evidence = payload.get("evidence", {})
    if not isinstance(evidence, Mapping):
        failures.append("Release decision evidence must be an object.")
        evidence = {}
    unknown_evidence = sorted(set(evidence) - set(_REQUIRED_EVIDENCE))
    if unknown_evidence:
        failures.append(f"Unknown release decision evidence: {unknown_evidence}")
    for name in _REQUIRED_EVIDENCE:
        link = evidence.get(name)
        if not isinstance(link, Mapping):
            failures.append(f"Required release evidence {name!r} is missing.")
            continue
        digest = link.get("sha256")
        size = link.get("size_bytes")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            failures.append(f"Release evidence {name!r} has an invalid SHA-256.")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            failures.append(f"Release evidence {name!r} has an invalid size.")
        if evidence_bytes is not None:
            data = evidence_bytes.get(name)
            if data is None:
                failures.append(f"Bundled release evidence {name!r} is missing.")
            else:
                if sha256_bytes(data) != digest:
                    failures.append(f"Bundled release evidence {name!r} SHA-256 mismatch.")
                if len(data) != size:
                    failures.append(f"Bundled release evidence {name!r} size mismatch.")
    return tuple(failures)


__all__ = [
    "EvidenceLink",
    "RELEASE_DECISION_PROTOCOL",
    "RELEASE_DECISION_SCHEMA_VERSION",
    "ReleaseGate",
    "ReleaseGateStatus",
    "create_release_decision",
    "validate_release_decision",
]
