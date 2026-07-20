from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluation.comparison import compare_runs
from app.evaluation.regression import RegressionRules, evaluate_regression_gate
from app.evaluation.stability import analyze_run_stability
from app.evaluation.statistics import PairedObservation, PairedVerdict, paired_block_bootstrap
from app.storage.manifest import write_json


def test_paired_block_bootstrap_is_deterministic_and_detects_known_regression() -> None:
    observations = [
        PairedObservation(
            sample_id=f"sample-{index}",
            baseline=0.1 + index / 1000,
            candidate=0.2 + index / 1000,
            block_id=f"recording-{index // 2}",
        )
        for index in range(20)
    ]

    first = paired_block_bootstrap(observations, metric="wer", resamples=2_000, seed=20260720)
    second = paired_block_bootstrap(observations, metric="wer", resamples=2_000, seed=20260720)

    assert first.to_dict() == second.to_dict()
    assert first.delta == pytest.approx(0.1)
    assert first.ci_low == pytest.approx(0.1)
    assert first.ci_high == pytest.approx(0.1)
    assert first.verdict is PairedVerdict.REGRESSED


def _run(run_id: str, samples: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "corpus_identity": "c" * 64,
        "aggregate": {
            "sample_count": len(samples),
            "failed_sample_count": sum(item.get("status") != "completed" for item in samples),
            "wer": 0.1,
            "cer": 0.05,
            "rtf": 0.5,
        },
        "buckets": {},
        "samples": samples,
    }


def _sample(sample_id: str, *, status: str = "completed") -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "status": status,
        "metrics": {"text": {"wer": 0.1, "cer": 0.05}},
        "runtime": {"rtf": 0.5},
    }


@pytest.mark.parametrize("failure_mode", ("missing", "failed"))
def test_comparison_and_gate_fail_closed_on_incomplete_pairs(
    tmp_path: Path,
    failure_mode: str,
) -> None:
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_samples = [_sample("sample-1"), _sample("sample-2")]
    candidate_samples = [_sample("sample-1")]
    if failure_mode == "failed":
        candidate_samples.append(_sample("sample-2", status="failed"))
    write_json(baseline_path, _run("baseline", baseline_samples))
    write_json(candidate_path, _run("candidate", candidate_samples))

    comparison = compare_runs(baseline_path, candidate_path)
    rules = RegressionRules(
        max_wer_delta=0.0,
        max_cer_delta=0.0,
        max_rtf_ratio=1.1,
        max_harmful_repair_rate_delta=0.0,
        max_hallucinated_words_per_silence_minute_delta=0.0,
        min_short_utterance_recall_delta=0.0,
        require_reference_metrics=False,
        check_quality=False,
        check_performance=False,
    )
    gate = evaluate_regression_gate(baseline_path, candidate_path, rules)

    assert not comparison["pairing"]["complete"]
    assert comparison["pairing"]["issues"]
    assert not gate.passed
    assert any("Pairing failure" in item for item in gate.violations)


def test_stability_uses_stable_configuration_identity_across_repeat_metadata(
    tmp_path: Path,
) -> None:
    paths: list[Path] = []
    for index, mode in enumerate(("warm", "warm", "warm", "cold"), start=1):
        path = tmp_path / f"run-{index}.json"
        write_json(
            path,
            {
                "schema_version": 3,
                "run_id": f"run-{index}",
                "corpus_identity": "c" * 64,
                "evaluation_policy_identity": "p" * 64,
                "source_identity": "s" * 64,
                "dependency_identity": "d" * 64,
                "model_identity": "m" * 64,
                "hardware_label": "win-cpu-reference",
                "performance_mode": mode,
                "configuration": {
                    "configuration_identity": "f" * 64,
                    "evaluation_run": {"repeat_index": index, "performance_mode": mode},
                },
                "aggregate": {
                    "wer": 0.1,
                    "cer": 0.05,
                    "rtf": 0.5,
                    "short_utterance_recall": 1.0,
                    "harmful_repair_rate": 0.0,
                    "hallucinated_words_per_silence_minute": 0.0,
                },
            },
        )
        paths.append(path)

    report = analyze_run_stability(paths, expected_run_count=4)

    assert report["partitions"]["warm"]["run_count"] == 3
    assert report["partitions"]["cold"]["run_count"] == 1
    assert report["hardware_label"] == "win-cpu-reference"
