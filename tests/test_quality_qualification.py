from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluation.artifacts import EvaluationArtifactStore, verify_quality_run_integrity
from app.evaluation.baseline import create_baseline, verify_baseline
from app.evaluation.evidence import build_evidence_bundle, verify_evidence_bundle
from app.evaluation.identity import sha256_file
from app.evaluation.qualification import (
    MetricAvailabilityStatus,
    MetricRequirement,
    QualificationPolicy,
    build_metric_availability,
)
from app.evaluation.regression import RegressionRules, evaluate_regression_gate
from app.evaluation.results import SampleEvaluationResult
from app.evaluation.silence_metrics import calculate_silence_metrics
from app.storage.manifest import read_json, write_json


def _sample() -> SampleEvaluationResult:
    return SampleEvaluationResult(
        sample_id="sample-1",
        status="completed",
        split="validation",
        language="en",
        difficulty="medium",
        tags=(),
        duration_seconds=1.0,
        expected_speakers=1,
        contains_music=False,
        contains_code_switching=False,
        profile="balanced",
        model_size="medium",
        device="cpu",
        compute_type="int8",
        segmentation_owner="external_vad",
        repair_used=False,
        metrics={
            "text": {
                "wer": 0.0,
                "cer": 0.0,
                "reference_word_count": 2,
                "reference_char_count": 10,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
            },
            "boundary": {"short_utterance_count": 0, "short_utterance_recalled": 0},
            "silence": {"silence_duration_seconds": 0.0, "hallucinated_words": 0},
            "alignment": {"reference_words": 0, "matched_words": 0},
            "diarization": {"reference_speech_seconds": 0.0},
            "repair": {"reference_attribution": {"evaluated_repairs": 0}},
        },
        runtime={"processing_seconds": 0.2},
        artifacts={},
    )


def test_zero_silence_denominator_is_unavailable_not_zero() -> None:
    metrics = calculate_silence_metrics([], [])
    policy = QualificationPolicy(
        policy_id="test",
        policy_version="1",
        profile="silence_safety",
        release=True,
        required_metrics={"hallucinated_words_per_silence_minute": MetricRequirement(required=True)},
        corpus_requirements={},
    )

    availability = build_metric_availability([_sample()], policy)

    assert metrics.hallucinated_words_per_silence_minute is None
    envelope = availability["hallucinated_words_per_silence_minute"]
    assert envelope.value is None
    assert envelope.status is MetricAvailabilityStatus.MISSING_ANNOTATION


def _legacy_run(run_id: str, *, include_safety: bool) -> dict[str, object]:
    aggregate: dict[str, object] = {
        "sample_count": 1,
        "failed_sample_count": 0,
        "wer": 0.1,
        "cer": 0.05,
        "rtf": 0.5,
    }
    if include_safety:
        aggregate.update(
            {
                "short_utterance_recall": 1.0,
                "harmful_repair_rate": 0.0,
                "hallucinated_words_per_silence_minute": 0.0,
            }
        )
    return {
        "schema_version": 1,
        "run_id": run_id,
        "corpus_identity": "c" * 64,
        "aggregate": aggregate,
        "buckets": {},
        "samples": [
            {
                "sample_id": "sample-1",
                "status": "completed",
                "metrics": {
                    "text": {"wer": 0.1, "cer": 0.05},
                    "boundary": {},
                    "silence": {},
                    "repair": {},
                },
                "runtime": {"rtf": 0.5},
            }
        ],
    }


def test_regression_gate_fails_closed_on_missing_safety_metric(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    write_json(baseline, _legacy_run("baseline", include_safety=False))
    write_json(candidate, _legacy_run("candidate", include_safety=False))
    rules = RegressionRules(
        max_wer_delta=0.0,
        max_cer_delta=0.0,
        max_rtf_ratio=1.1,
        max_harmful_repair_rate_delta=0.0,
        max_hallucinated_words_per_silence_minute_delta=0.0,
        min_short_utterance_recall_delta=0.0,
        required_metrics=("hallucinated_words_per_silence_minute",),
    )

    result = evaluate_regression_gate(baseline, candidate, rules)

    assert not result.passed
    assert any("unavailable" in item or "missing" in item for item in result.violations)


def test_stage9_baseline_rejects_dirty_source_before_copy(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    write_json(
        run / "run.json",
        {
            "schema_version": 2,
            "run_id": "dirty",
            "aggregate": {"sample_count": 1, "failed_sample_count": 0},
            "environment": {"source_clean": False, "git_dirty": True},
            "qualification": {"release_eligible": True},
        },
    )

    with pytest.raises(ValueError, match="dirty or unverified"):
        create_baseline(run, tmp_path / "baseline")


def _qualified_run(root: Path) -> None:
    store = EvaluationArtifactStore(root)
    measured = {
        "status": "measured",
        "value": 0.0,
        "numerator": 0,
        "denominator": 1,
        "sample_count": 1,
        "coverage_seconds": 1.0,
        "reason": None,
        "policy_decision": "required",
    }
    environment = {
        "source_clean": True,
        "git_dirty": False,
        "model_identity_complete": True,
        "source_identity": "b" * 64,
        "dependency_identity": "d" * 64,
        "model_identity": "e" * 64,
    }
    aggregate = {
        "sample_count": 1,
        "failed_sample_count": 0,
        "metric_availability": {"wer": measured},
    }
    qualification = {"release_eligible": True, "issues": []}
    configuration = {"configuration_identity": "f" * 64}
    store.write_json("payload.json", {"ok": True})
    store.write_json("environment.json", environment)
    store.write_json("aggregate.json", aggregate)
    store.write_json("buckets.json", {})
    store.write_json("qualification.json", qualification)
    store.write_json("per_sample.json", {"samples": []})
    store.write_json(
        "run_state.json",
        {
            "run_id": "qualified",
            "corpus_identity": "c" * 64,
            "evaluation_policy_identity": "a" * 64,
            "source_identity": "b" * 64,
            "configuration_identity": "f" * 64,
        },
    )
    store.write_integrity_manifest(
        [
            store.record(path, kind="run")
            for path in (
                "payload.json",
                "environment.json",
                "aggregate.json",
                "buckets.json",
                "qualification.json",
                "per_sample.json",
                "run_state.json",
            )
        ]
    )
    write_json(
        root / "run.json",
        {
            "schema_version": 2,
            "run_id": "qualified",
            "created_at_utc": "2026-07-17T00:00:00+00:00",
            "corpus_identity": "c" * 64,
            "evaluation_policy_identity": "a" * 64,
            "source_identity": "b" * 64,
            "dependency_identity": "d" * 64,
            "model_identity": "e" * 64,
            "artifact_manifest_sha256": sha256_file(root / "artifact_manifest.json"),
            "aggregate": aggregate,
            "environment": environment,
            "configuration": configuration,
            "qualification": qualification,
            "metric_availability": {"wer": measured},
            "buckets": {},
            "samples": [],
        },
    )


def test_qualified_baseline_and_evidence_bundle_are_verifiable(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _qualified_run(run)

    baseline = create_baseline(run, tmp_path / "baseline")
    first = build_evidence_bundle(run, tmp_path / "first.zip")
    second = build_evidence_bundle(run, tmp_path / "second.zip")

    assert verify_baseline(baseline)
    assert first.sha256 == second.sha256
    assert verify_evidence_bundle(first.path)["valid"]


def test_run_integrity_rejects_run_json_projection_tampering(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _qualified_run(run)
    run_path = run / "run.json"
    payload = read_json(run_path)
    payload["qualification"]["tampered"] = True
    write_json(run_path, payload)

    valid, failures = verify_quality_run_integrity(run)

    assert not valid
    assert any("qualification.json" in item for item in failures)
    with pytest.raises(ValueError, match="integrity verification failed"):
        create_baseline(run, tmp_path / "baseline")
