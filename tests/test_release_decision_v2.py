from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app.evaluation.artifacts import EvaluationArtifactStore
from app.evaluation.baseline import create_baseline, verify_baseline
from app.evaluation.evidence import build_evidence_bundle, verify_evidence_bundle
from app.evaluation.identity import canonical_json_bytes, semantic_identity, sha256_bytes, sha256_file
from app.evaluation.qualification import (
    MetricAcceptanceStatus,
    QualificationPolicy,
    QualificationPolicyError,
    _envelope,
    execution_qualification_issues,
    load_qualification_policy,
    metric_acceptance_issues,
)
from app.evaluation.release_decision import create_release_decision, validate_release_decision
from app.storage.manifest import read_json, write_json
from scripts.verify_release_evidence import verify_bundle
from tests.pcq_fixtures import measured_envelope, write_qualified_run


def _policy_payload(*, metric: str = "wer", bound: dict[str, float] | None = None) -> dict[str, object]:
    requirement: dict[str, object] = {
        "required": True,
        "minimum_denominator": 100,
        "minimum_sample_count": 10,
        "minimum_coverage_seconds": 60,
    }
    requirement.update({"maximum_value": 0.20} if bound is None else bound)
    return {
        "schema_version": 2,
        "policy_id": "test-release-v2",
        "policy_version": "2.0.0",
        "profile": "test-release-v2",
        "release": True,
        "normalization_policy_version": "numen-text-v1",
        "required_metrics": {metric: requirement},
        "corpus_requirements": {},
    }


@pytest.mark.parametrize(("metric", "value"), (("wer", 0.99), ("der", 1.0)))
def test_measured_bad_metric_fails_absolute_gate(metric: str, value: float) -> None:
    policy = QualificationPolicy.from_dict(_policy_payload(metric=metric))

    envelope = _envelope(
        name=metric,
        value=value,
        numerator=value * 100,
        denominator=100,
        sample_count=10,
        coverage_seconds=60,
        policy=policy,
        annotation_backed=True,
    )

    assert envelope.status.value == "measured"
    assert envelope.acceptance_status is MetricAcceptanceStatus.FAILED
    assert metric_acceptance_issues({metric: envelope})


def test_measured_recall_below_minimum_fails_absolute_gate() -> None:
    policy = QualificationPolicy.from_dict(
        _policy_payload(metric="short_utterance_recall", bound={"minimum_value": 0.90})
    )

    envelope = _envelope(
        name="short_utterance_recall",
        value=0.05,
        numerator=5,
        denominator=100,
        sample_count=10,
        coverage_seconds=60,
        policy=policy,
        annotation_backed=True,
    )

    assert envelope.status.value == "measured"
    assert envelope.acceptance_status is MetricAcceptanceStatus.FAILED


def test_schema_v2_release_policy_requires_value_bound() -> None:
    payload = _policy_payload()
    requirement = payload["required_metrics"]["wer"]  # type: ignore[index]
    requirement.pop("maximum_value")  # type: ignore[union-attr]

    with pytest.raises(QualificationPolicyError, match="must declare"):
        QualificationPolicy.from_dict(payload)


def test_schema_v2_informational_metric_may_omit_bound() -> None:
    payload = _policy_payload()
    payload["required_metrics"]["cer"] = {"required": False}  # type: ignore[index]

    policy = QualificationPolicy.from_dict(payload)

    assert policy.required_metrics["cer"].minimum_value is None
    assert policy.required_metrics["cer"].maximum_value is None


@pytest.mark.parametrize(
    "mutation",
    (
        {"maximum_value": float("nan")},
        {"minimum_value": float("inf")},
        {"minimum_value": -0.01},
        {"minimum_value": 0.5, "maximum_value": 0.2},
    ),
)
def test_schema_v2_rejects_non_finite_or_contradictory_bounds(
    mutation: dict[str, float],
) -> None:
    with pytest.raises(QualificationPolicyError):
        QualificationPolicy.from_dict(_policy_payload(bound=mutation))


def test_schema_v1_policy_remains_readable_without_v2_authority() -> None:
    payload = _policy_payload()
    payload["schema_version"] = 1
    payload["required_metrics"]["wer"].pop("maximum_value")  # type: ignore[index,union-attr]

    policy = QualificationPolicy.from_dict(payload)
    envelope = _envelope(
        name="wer",
        value=0.01,
        numerator=1,
        denominator=100,
        sample_count=10,
        coverage_seconds=60,
        policy=policy,
        annotation_backed=True,
    )

    assert envelope.status.value == "measured"
    assert envelope.acceptance_status is MetricAcceptanceStatus.NOT_EVALUATED


def test_failed_alignment_or_diarization_evidence_blocks_release_runtime() -> None:
    policy = load_qualification_policy("product_challenge_v2")
    issues = execution_qualification_issues(
        [
            {
                "sample_id": "multi-speaker",
                "status": "completed",
                "expected_speakers": 2,
                "metrics": {
                    "diarization": {
                        "reference_speaker_count": 2,
                        "hypothesis_speaker_count": 0,
                        "scorer": "pyannote.metrics",
                        "scorer_status": "failed",
                    },
                    "meeting": {
                        "reference_speakers": 2,
                        "hypothesis_speakers": 0,
                        "scorer": "MeetEval",
                        "status": "failed",
                    },
                    "alignment": {"reference_words": 10, "matched_words": 0},
                },
            }
        ],
        policy,
        configuration={
            "transcriber": {
                "diarize": True,
                "align_words": True,
                "hf_token_configured": True,
            }
        },
    )

    assert any("no speaker hypotheses" in issue for issue in issues)
    assert any("pyannote.metrics" in issue for issue in issues)
    assert any("MeetEval" in issue for issue in issues)
    assert any("no aligned hypothesis words" in issue for issue in issues)


def test_unbound_policy_or_stability_evidence_override_is_rejected(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.json"
    write_json(dummy, {})

    with pytest.raises(ValueError, match="explicit source bindings"):
        create_release_decision(
            candidate_run_path=tmp_path / "candidate",
            baseline_run_path=tmp_path / "baseline",
            candidate_stability_path=dummy,
            baseline_stability_path=dummy,
            regression_rules_path=dummy,
            regression_result_path=dummy,
            absolute_quality_result_path=dummy,
            evidence_overrides={"policy": dummy},
        )


def _release_decision(inputs: dict[str, bytes]) -> dict[str, object]:
    gates = {
        name: {"status": "passed", "reason": "verified"}
        for name in (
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
    }
    body: dict[str, object] = {
        "schema_version": 3,
        "protocol": "product_challenge_v2",
        "generated_at_utc": "2026-08-15T00:00:00+00:00",
        "run_id": "candidate",
        "release_eligible": True,
        "gates": gates,
        "issues": [],
        "identities": {
            "corpus_identity": "a" * 64,
            "evaluation_policy_identity": "b" * 64,
            "source_identity": "c" * 64,
            "dependency_identity": "d" * 64,
            "model_identity": "e" * 64,
            "hardware_identity": "f" * 64,
            "candidate_run_sha256": "1" * 64,
            "baseline_run_sha256": "2" * 64,
            "artifact_manifest_sha256": "3" * 64,
            "policy_sha256": "4" * 64,
            "regression_rules_sha256": "5" * 64,
            "regression_result_sha256": "6" * 64,
            "candidate_stability_sha256": "7" * 64,
            "baseline_stability_sha256": "8" * 64,
            "absolute_quality_sha256": "9" * 64,
        },
        "baseline_run_id": "baseline",
        "evidence": {
            name: {"sha256": sha256_bytes(data), "size_bytes": len(data)}
            for name, data in sorted(inputs.items())
        },
    }
    return {**body, "decision_id": semantic_identity(body)}


def _write_v3_bundle(path: Path, decision: dict[str, object], inputs: dict[str, bytes]) -> None:
    artifact_sha = decision["identities"]["artifact_manifest_sha256"]  # type: ignore[index]
    closure = {
        **decision,
        "privacy_mode": "redacted",
        "source_artifact_manifest_sha256": artifact_sha,
    }
    files = {
        **{f"release_inputs/{name}.json": data for name, data in inputs.items()},
        "closure_verdict.json": canonical_json_bytes(closure),
    }
    manifest = {
        "schema_version": 3,
        "run_id": "candidate",
        "privacy_mode": "redacted",
        "source_artifact_manifest_sha256": artifact_sha,
        "release_decision_id": decision["decision_id"],
        "files": [
            {"path": name, "size_bytes": len(data), "sha256": sha256_bytes(data)}
            for name, data in sorted(files.items())
        ],
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("evidence_manifest.json", canonical_json_bytes(manifest))


def test_corrupted_regression_result_blocks_both_verifiers(tmp_path: Path) -> None:
    names = (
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
    inputs = {name: canonical_json_bytes({"name": name}) for name in names}
    decision = _release_decision(inputs)
    valid_bundle = tmp_path / "valid.zip"
    _write_v3_bundle(valid_bundle, decision, inputs)

    assert not validate_release_decision(decision, evidence_bytes=inputs)
    assert verify_evidence_bundle(valid_bundle)["valid"]
    assert verify_bundle(valid_bundle)["valid"]

    inputs["regression_result"] = canonical_json_bytes({"passed": False})
    tampered_bundle = tmp_path / "tampered.zip"
    _write_v3_bundle(tampered_bundle, decision, inputs)

    assert not verify_evidence_bundle(tampered_bundle)["valid"]
    assert not verify_bundle(tampered_bundle)["valid"]


def test_release_verdict_is_exact_conjunction_of_mandatory_gates() -> None:
    names = (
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
    inputs = {name: b"{}" for name in names}
    decision = _release_decision(inputs)
    decision["gates"]["stability"] = {"status": "failed", "reason": "missing"}  # type: ignore[index]
    body = {key: value for key, value in decision.items() if key != "decision_id"}
    decision["decision_id"] = semantic_identity(body)

    failures = validate_release_decision(decision)

    assert any("release_eligible" in item for item in failures)


def _upgrade_candidate_fixture_to_v2(root: Path) -> dict[str, object]:
    policy_payload = load_qualification_policy("product_challenge_v2").to_dict()
    policy_payload["metadata"] = {
        **policy_payload["metadata"],
        "threshold_status": "approved",
        "threshold_approval_sha256": "a" * 64,
    }
    policy = QualificationPolicy.from_dict(policy_payload)
    availability: dict[str, dict[str, object]] = {}
    aggregate = read_json(root / "aggregate.json")
    for name, requirement in policy.required_metrics.items():
        value = 1.0 if requirement.minimum_value is not None else 0.0
        envelope = measured_envelope(value)
        envelope.update(
            {
                "acceptance_status": "passed",
                "acceptance_reason": None,
                "minimum_value": requirement.minimum_value,
                "maximum_value": requirement.maximum_value,
            }
        )
        availability[name] = envelope
        aggregate[name] = value
    aggregate["metric_availability"] = availability
    qualification: dict[str, object] = {
        "qualified": True,
        "corpus_qualified": True,
        "absolute_quality_eligible": True,
        "absolute_quality_gates_passed": True,
        "absolute_quality_issues": [],
        "required_metrics_measured": True,
        "runtime_prerequisites_satisfied": True,
        "release_decision_required": True,
        "release_decision_status": "pending",
        "release_eligible": False,
        "issues": [],
    }
    state = read_json(root / "run_state.json")
    state["evaluation_policy_identity"] = policy.identity
    for name, payload in (
        ("aggregate.json", aggregate),
        ("evaluation_policy.json", policy.to_dict()),
        ("qualification.json", qualification),
        ("run_state.json", state),
    ):
        write_json(root / name, payload)
    manifest = read_json(root / "artifact_manifest.json")
    store = EvaluationArtifactStore(root)
    records = [
        store.record(str(record["path"]), kind=str(record.get("kind", "run")))
        for record in manifest["artifacts"]
    ]
    store.write_integrity_manifest(records)
    run = read_json(root / "run.json")
    run.update(
        {
            "evaluation_policy_identity": policy.identity,
            "aggregate": aggregate,
            "metric_availability": availability,
            "qualification": qualification,
            "artifact_manifest_sha256": sha256_file(root / "artifact_manifest.json"),
            "hardware_label": "fixture-hardware",
        }
    )
    write_json(root / "run.json", run)
    return run


def _stability_for(run: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": 3,
        "corpus_identity": run["corpus_identity"],
        "evaluation_policy_identity": run["evaluation_policy_identity"],
        "source_identity": run["source_identity"],
        "dependency_identity": run["dependency_identity"],
        "model_identity": run["model_identity"],
        "run_ids": [run["run_id"]],
        "complete": True,
        "performance_claim_eligible": True,
    }


def test_complete_v2_decision_and_bundle_are_independently_verifiable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate_root = tmp_path / "candidate"
    baseline_root = tmp_path / "baseline"
    write_qualified_run(candidate_root)
    write_qualified_run(baseline_root)
    candidate = _upgrade_candidate_fixture_to_v2(candidate_root)
    baseline = _upgrade_candidate_fixture_to_v2(baseline_root)
    candidate_stability = tmp_path / "candidate-stability.json"
    baseline_stability = tmp_path / "baseline-stability.json"
    source_rules = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "product_challenge_regression_v2.json"
    )
    rules_payload = read_json(source_rules)
    rules_payload["metadata"] = {
        **rules_payload["metadata"],
        "threshold_status": "approved",
        "threshold_approval_sha256": "b" * 64,
    }
    rules = tmp_path / "approved-regression-rules.json"
    write_json(rules, rules_payload)
    monkeypatch.setattr(
        "app.evaluation.pcq_contract.load_pcq_lock",
        lambda *, version: {
            "qualification_policy": {
                "semantic_identity": candidate["evaluation_policy_identity"]
            },
            "regression_rules": {"sha256": sha256_file(rules)},
        },
    )
    regression = tmp_path / "regression.json"
    absolute = tmp_path / "absolute.json"
    write_json(candidate_stability, _stability_for(candidate))
    write_json(baseline_stability, _stability_for(baseline))
    write_json(
        regression,
        {
            "schema_version": 2,
            "regression_rules_sha256": sha256_file(rules),
            "passed": True,
            "violations": [],
            "comparison": {
                "schema_version": 3,
                "baseline_run_id": baseline["run_id"],
                "candidate_run_id": candidate["run_id"],
                "corpus_identity": candidate["corpus_identity"],
                "identities": {
                    "evaluation_policy_identity": candidate["evaluation_policy_identity"],
                    "baseline_source_identity": baseline["source_identity"],
                    "candidate_source_identity": candidate["source_identity"],
                    "dependency_identity": candidate["dependency_identity"],
                    "model_identity": candidate["model_identity"],
                    "hardware_label": candidate["hardware_label"],
                },
            },
        },
    )
    write_json(absolute, dict(candidate["qualification"]))
    candidate_projection = tmp_path / "candidate-identity.json"
    baseline_projection = tmp_path / "baseline-identity.json"
    artifact_projection = tmp_path / "artifact-integrity.json"
    regression_projection = tmp_path / "regression-projection.json"
    absolute_projection = tmp_path / "absolute-projection.json"
    write_json(
        candidate_projection,
        {"source_run_sha256": sha256_file(candidate_root / "run.json")},
    )
    write_json(
        baseline_projection,
        {"source_run_sha256": sha256_file(baseline_root / "run.json")},
    )
    write_json(
        artifact_projection,
        {
            "source_artifact_manifest_sha256": sha256_file(
                candidate_root / "artifact_manifest.json"
            )
        },
    )
    write_json(
        regression_projection,
        {"source_regression_result_sha256": sha256_file(regression), "passed": True},
    )
    write_json(
        absolute_projection,
        {"source_absolute_quality_sha256": sha256_file(absolute), "passed": True},
    )
    decision_path = tmp_path / "decision.json"

    decision = create_release_decision(
        candidate_run_path=candidate_root,
        baseline_run_path=baseline_root,
        candidate_stability_path=candidate_stability,
        baseline_stability_path=baseline_stability,
        regression_rules_path=rules,
        regression_result_path=regression,
        absolute_quality_result_path=absolute,
        evidence_overrides={
            "artifact_manifest": artifact_projection,
            "absolute_quality_result": absolute_projection,
            "baseline_run": baseline_projection,
            "candidate_run": candidate_projection,
            "regression_result": regression_projection,
        },
        output_path=decision_path,
    )
    inputs = {
        "absolute_quality_result": absolute_projection,
        "artifact_manifest": artifact_projection,
        "baseline_run": baseline_projection,
        "baseline_stability": baseline_stability,
        "candidate_run": candidate_projection,
        "candidate_stability": candidate_stability,
        "policy": candidate_root / "evaluation_policy.json",
        "regression_result": regression_projection,
        "regression_rules": rules,
    }
    bundle = build_evidence_bundle(
        candidate_root,
        tmp_path / "release-v2.zip",
        release_decision=decision,
        release_inputs=inputs,
    )
    promoted = create_baseline(
        candidate_root,
        tmp_path / "promoted-baseline",
        release_decision_path=decision_path,
    )

    assert decision["release_eligible"] is True
    assert verify_evidence_bundle(bundle.path)["valid"]
    assert verify_bundle(Path(bundle.path))["valid"]
    assert verify_baseline(promoted)
    with zipfile.ZipFile(bundle.path) as archive:
        bundled = b"\n".join(archive.read(name) for name in archive.namelist())
    assert b"sample-1" not in bundled
    assert b"HF_TOKEN" not in bundled
