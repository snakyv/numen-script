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
                "random_seed": 20_260_720,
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


def test_performance_gate_uses_repeat_medians_and_requires_baseline_evidence(
    tmp_path: Path,
) -> None:
    def stage9_run(run_id: str, *, source: str, rtf: float) -> dict[str, object]:
        return {
            "schema_version": 3,
            "run_id": run_id,
            "corpus_identity": "c" * 64,
            "evaluation_policy_identity": "p" * 64,
            "source_identity": source,
            "dependency_identity": "d" * 64,
            "model_identity": "m" * 64,
            "hardware_label": "same-hardware",
            "random_seed": 20_260_720,
            "configuration": {"configuration_identity": "f" * 64},
            "aggregate": {
                "sample_count": 1,
                "failed_sample_count": 0,
                "wer": 0.1,
                "cer": 0.05,
                "rtf": rtf,
                "processing_seconds_p95": 1.0,
            },
            "buckets": {},
            "samples": [_sample("sample-1")],
        }

    def evidence(run_id: str, *, rtf_median: float, wall_p95: float) -> dict[str, object]:
        return {
            "complete": True,
            "run_ids": [run_id, f"{run_id}-warm-2", f"{run_id}-warm-3", f"{run_id}-cold"],
            "corpus_identity": "c" * 64,
            "evaluation_policy_identity": "p" * 64,
            "dependency_identity": "d" * 64,
            "model_identity": "m" * 64,
            "configuration_identity": "f" * 64,
            "hardware_label": "same-hardware",
            "random_seed": 20_260_720,
            "observed_warm_runs": 3,
            "observed_cold_runs": 1,
            "partitions": {
                "warm": {
                    "run_count": 3,
                    "metrics": {
                        "rtf": {"median": rtf_median},
                        "processing_seconds_p95": {"median": wall_p95},
                    },
                },
                "cold": {"run_count": 1, "metrics": {}},
            },
        }

    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    # The selected candidate looks fast in isolation. Repeat evidence proves it
    # is slower, so a one-run speed claim must not pass.
    write_json(baseline_path, stage9_run("baseline", source="s" * 64, rtf=0.5))
    write_json(candidate_path, stage9_run("candidate", source="t" * 64, rtf=0.1))
    rules = RegressionRules(
        max_wer_delta=0.0,
        max_cer_delta=0.0,
        max_rtf_ratio=1.1,
        max_p95_wall_ratio=1.15,
        max_harmful_repair_rate_delta=0.0,
        max_hallucinated_words_per_silence_minute_delta=0.0,
        min_short_utterance_recall_delta=0.0,
        require_reference_metrics=False,
        allow_source_change=True,
        required_repeat_count=3,
        require_cold_run=True,
        require_baseline_repeat_evidence=True,
        check_quality=False,
        check_performance=True,
    )
    baseline_evidence = evidence("baseline", rtf_median=0.5, wall_p95=1.0)
    candidate_evidence = evidence("candidate", rtf_median=0.9, wall_p95=1.3)

    result = evaluate_regression_gate(
        baseline_path,
        candidate_path,
        rules,
        baseline_repeat_evidence=baseline_evidence,
        candidate_repeat_evidence=candidate_evidence,
    )

    assert not result.passed
    assert any("Warm median RTF ratio" in item for item in result.violations)
    assert any("sample-P95 wall-time ratio" in item for item in result.violations)
    assert result.comparison["performance_evidence"]["method"] == "warm-repeat-median"
    assert result.comparison["performance_evidence"]["rtf_ratio"] == pytest.approx(1.8)
    assert result.comparison["performance_evidence"]["claim_eligible"] is False

    missing_baseline = evaluate_regression_gate(
        baseline_path,
        candidate_path,
        rules,
        candidate_repeat_evidence=candidate_evidence,
    )
    assert any("Baseline repeat/stability evidence is missing" in item for item in missing_baseline.violations)

    mismatched_seed = dict(candidate_evidence)
    mismatched_seed["random_seed"] = 99
    seed_result = evaluate_regression_gate(
        baseline_path,
        candidate_path,
        rules,
        baseline_repeat_evidence=baseline_evidence,
        candidate_repeat_evidence=mismatched_seed,
    )
    assert not seed_result.passed
    assert any("differs in random_seed" in item for item in seed_result.violations)
