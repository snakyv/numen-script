from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.evaluation.comparison import compare_runs
from app.evaluation.identity import sha256_file
from app.storage.manifest import write_json


@dataclass(frozen=True, slots=True)
class RegressionRules:
    max_wer_delta: float
    max_cer_delta: float
    max_rtf_ratio: float
    max_harmful_repair_rate_delta: float
    max_hallucinated_words_per_silence_minute_delta: float
    min_short_utterance_recall_delta: float
    max_p95_wall_ratio: float | None = None
    max_failed_samples: int = 0
    require_reference_metrics: bool = True
    critical_buckets: tuple[str, ...] = ()
    max_critical_bucket_wer_delta: float = 0.0
    max_critical_bucket_cer_delta: float = 0.0
    required_metrics: tuple[str, ...] = ()
    require_qualified_runs: bool = False
    fail_closed: bool = True
    allow_source_change: bool = False
    require_complete_pairing: bool = True
    bootstrap_resamples: int = 0
    bootstrap_seed: int = 20_260_720
    bootstrap_block_size: int = 1
    confidence_level: float = 0.95
    require_confidence_bounds: bool = False
    noninferiority_margins: dict[str, float] = field(default_factory=dict)
    confidence_metrics: tuple[str, ...] = ()
    max_metric_deltas: dict[str, float] = field(default_factory=dict)
    min_metric_deltas: dict[str, float] = field(default_factory=dict)
    required_repeat_count: int = 1
    require_cold_run: bool = False
    require_baseline_repeat_evidence: bool = False
    check_quality: bool = True
    check_performance: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RegressionRules:
        return cls(
            max_wer_delta=float(payload["max_wer_delta"]),
            max_cer_delta=float(payload["max_cer_delta"]),
            max_rtf_ratio=float(payload["max_rtf_ratio"]),
            max_p95_wall_ratio=(
                None if payload.get("max_p95_wall_ratio") is None else float(payload["max_p95_wall_ratio"])
            ),
            max_harmful_repair_rate_delta=float(payload["max_harmful_repair_rate_delta"]),
            max_hallucinated_words_per_silence_minute_delta=float(
                payload["max_hallucinated_words_per_silence_minute_delta"]
            ),
            min_short_utterance_recall_delta=float(payload["min_short_utterance_recall_delta"]),
            max_failed_samples=int(payload.get("max_failed_samples", 0)),
            require_reference_metrics=bool(payload.get("require_reference_metrics", True)),
            critical_buckets=tuple(str(item) for item in payload.get("critical_buckets", [])),
            max_critical_bucket_wer_delta=float(payload.get("max_critical_bucket_wer_delta", 0.0)),
            max_critical_bucket_cer_delta=float(payload.get("max_critical_bucket_cer_delta", 0.0)),
            required_metrics=tuple(str(item) for item in payload.get("required_metrics", [])),
            require_qualified_runs=bool(payload.get("require_qualified_runs", False)),
            fail_closed=bool(payload.get("fail_closed", True)),
            allow_source_change=bool(payload.get("allow_source_change", False)),
            require_complete_pairing=bool(payload.get("require_complete_pairing", True)),
            bootstrap_resamples=int(payload.get("bootstrap_resamples", 0)),
            bootstrap_seed=int(payload.get("bootstrap_seed", 20_260_720)),
            bootstrap_block_size=int(payload.get("bootstrap_block_size", 1)),
            confidence_level=float(payload.get("confidence_level", 0.95)),
            require_confidence_bounds=bool(payload.get("require_confidence_bounds", False)),
            noninferiority_margins={
                str(key): float(value)
                for key, value in dict(payload.get("noninferiority_margins", {})).items()
            },
            confidence_metrics=tuple(str(item) for item in payload.get("confidence_metrics", [])),
            max_metric_deltas={
                str(key): float(value) for key, value in dict(payload.get("max_metric_deltas", {})).items()
            },
            min_metric_deltas={
                str(key): float(value) for key, value in dict(payload.get("min_metric_deltas", {})).items()
            },
            required_repeat_count=int(payload.get("required_repeat_count", 1)),
            require_cold_run=bool(payload.get("require_cold_run", False)),
            require_baseline_repeat_evidence=bool(
                payload.get("require_baseline_repeat_evidence", False)
            ),
            check_quality=bool(payload.get("check_quality", True)),
            check_performance=bool(payload.get("check_performance", True)),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["critical_buckets"] = list(self.critical_buckets)
        payload["required_metrics"] = list(self.required_metrics)
        payload["confidence_metrics"] = list(self.confidence_metrics)
        return payload


@dataclass(frozen=True, slots=True)
class RegressionGateResult:
    passed: bool
    violations: tuple[str, ...]
    comparison: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "passed": self.passed,
            "violations": list(self.violations),
            "comparison": self.comparison,
        }


def load_regression_rules(path: Path | str) -> RegressionRules:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Regression rules root must be a JSON object.")
    return RegressionRules.from_dict(payload)


def evaluate_regression_gate(
    baseline_path: Path | str,
    candidate_path: Path | str,
    rules: RegressionRules,
    *,
    repeat_evidence: dict[str, Any] | None = None,
    baseline_repeat_evidence: dict[str, Any] | None = None,
    candidate_repeat_evidence: dict[str, Any] | None = None,
) -> RegressionGateResult:
    from app.storage.manifest import read_json

    comparison = compare_runs(
        baseline_path,
        candidate_path,
        allow_source_change=rules.allow_source_change,
        bootstrap_resamples=rules.bootstrap_resamples,
        bootstrap_seed=rules.bootstrap_seed,
        bootstrap_block_size=rules.bootstrap_block_size,
        confidence_level=rules.confidence_level,
        noninferiority_margins=rules.noninferiority_margins,
        critical_buckets=rules.critical_buckets,
    )
    baseline = read_json(Path(baseline_path))
    candidate = read_json(Path(candidate_path))
    if candidate_repeat_evidence is None:
        candidate_repeat_evidence = repeat_evidence
    if candidate_repeat_evidence is None:
        embedded = candidate.get("metadata", {}).get("repeat_evidence", {})
        candidate_repeat_evidence = embedded if isinstance(embedded, dict) and embedded else None
    if baseline_repeat_evidence is None:
        embedded = baseline.get("metadata", {}).get("repeat_evidence", {})
        baseline_repeat_evidence = embedded if isinstance(embedded, dict) and embedded else None
    deltas = comparison["aggregate_deltas"]
    violations: list[str] = []

    pairing = comparison.get("pairing", {})
    if rules.require_complete_pairing and not pairing.get("complete"):
        pairing_issues = pairing.get("issues", [])
        if pairing_issues:
            violations.extend(f"Pairing failure: {item}" for item in pairing_issues)
        else:
            violations.append("Paired comparison is incomplete.")

    if rules.require_qualified_runs:
        for label, run in (("Baseline", baseline), ("Candidate", candidate)):
            qualification = run.get("qualification", {})
            qualified = bool(
                isinstance(qualification, dict)
                and (
                    qualification.get("absolute_quality_eligible")
                    if "absolute_quality_eligible" in qualification
                    else qualification.get("release_eligible")
                )
            )
            if not qualified:
                violations.append(f"{label} run did not pass absolute run qualification.")

    for metric in rules.required_metrics:
        for label, run in (("Baseline", baseline), ("Candidate", candidate)):
            envelope = run.get("metric_availability", {}).get(metric, {})
            if isinstance(envelope, dict) and envelope.get("status") == "measured":
                continue
            if int(run.get("schema_version", 1) or 1) < 2:
                value = run.get("aggregate", {}).get(metric)
                if isinstance(value, int | float):
                    continue
            status = envelope.get("status", "missing") if isinstance(envelope, dict) else "missing"
            violations.append(f"{label} required metric {metric!r} is {status}.")

    if rules.check_quality and rules.require_reference_metrics:
        if deltas.get("wer") is None:
            violations.append("WER comparison is unavailable.")
        if deltas.get("cer") is None:
            violations.append("CER comparison is unavailable.")

    checks = (
        ("WER", deltas.get("wer"), rules.max_wer_delta, "max"),
        ("CER", deltas.get("cer"), rules.max_cer_delta, "max"),
        (
            "harmful repair rate",
            deltas.get("harmful_repair_rate"),
            rules.max_harmful_repair_rate_delta,
            "max",
        ),
        (
            "hallucinated words per silence minute",
            deltas.get("hallucinated_words_per_silence_minute"),
            rules.max_hallucinated_words_per_silence_minute_delta,
            "max",
        ),
        (
            "short utterance recall",
            deltas.get("short_utterance_recall"),
            rules.min_short_utterance_recall_delta,
            "min",
        ),
    )
    for name, value, limit, mode in checks if rules.check_quality else ():
        if value is None:
            if rules.fail_closed:
                violations.append(f"{name} comparison is unavailable.")
            continue
        if mode == "max" and float(value) > limit:
            violations.append(f"{name} delta {float(value):.6f} exceeds {limit:.6f}.")
        if mode == "min" and float(value) < limit:
            violations.append(f"{name} delta {float(value):.6f} is below {limit:.6f}.")

    for metric, limit in sorted(rules.max_metric_deltas.items()):
        value = deltas.get(metric)
        if value is None:
            if rules.fail_closed:
                violations.append(f"{metric} comparison is unavailable.")
        elif float(value) > float(limit):
            violations.append(f"{metric} delta {float(value):.6f} exceeds {float(limit):.6f}.")
    for metric, limit in sorted(rules.min_metric_deltas.items()):
        value = deltas.get(metric)
        if value is None:
            if rules.fail_closed:
                violations.append(f"{metric} comparison is unavailable.")
        elif float(value) < float(limit):
            violations.append(f"{metric} delta {float(value):.6f} is below {float(limit):.6f}.")

    repeated_performance = bool(
        rules.check_performance
        and rules.require_baseline_repeat_evidence
        and isinstance(baseline_repeat_evidence, dict)
        and isinstance(candidate_repeat_evidence, dict)
    )
    if rules.check_performance and repeated_performance:
        baseline_warm = baseline_repeat_evidence.get("partitions", {}).get("warm", {})
        candidate_warm = candidate_repeat_evidence.get("partitions", {}).get("warm", {})

        def warm_stat(partition: Any, metric: str, statistic: str = "median") -> float | None:
            if not isinstance(partition, dict):
                return None
            metrics = partition.get("metrics", {})
            summary = metrics.get(metric, {}) if isinstance(metrics, dict) else {}
            value = summary.get(statistic) if isinstance(summary, dict) else None
            return float(value) if isinstance(value, int | float) else None

        baseline_rtf = warm_stat(baseline_warm, "rtf")
        candidate_rtf = warm_stat(candidate_warm, "rtf")
        baseline_wall_p95 = warm_stat(baseline_warm, "processing_seconds_p95")
        candidate_wall_p95 = warm_stat(candidate_warm, "processing_seconds_p95")
        performance_evidence = {
            "method": "warm-repeat-median",
            "baseline_warm_runs": baseline_warm.get("run_count", 0),
            "candidate_warm_runs": candidate_warm.get("run_count", 0),
            "baseline_rtf_median": baseline_rtf,
            "candidate_rtf_median": candidate_rtf,
            "baseline_processing_seconds_p95_median": baseline_wall_p95,
            "candidate_processing_seconds_p95_median": candidate_wall_p95,
            "claim_eligible": False,
        }
        comparison["performance_evidence"] = performance_evidence
        if baseline_rtf is not None and baseline_rtf > 0.0 and candidate_rtf is not None:
            ratio = candidate_rtf / baseline_rtf
            performance_evidence["rtf_ratio"] = ratio
            if ratio > rules.max_rtf_ratio:
                violations.append(f"Warm median RTF ratio {ratio:.4f} exceeds {rules.max_rtf_ratio:.4f}.")
        elif rules.fail_closed:
            violations.append("Warm median RTF comparison is unavailable.")
        if rules.max_p95_wall_ratio is not None:
            if (
                baseline_wall_p95 is not None
                and baseline_wall_p95 > 0.0
                and candidate_wall_p95 is not None
            ):
                p95_ratio = candidate_wall_p95 / baseline_wall_p95
                performance_evidence["processing_seconds_p95_ratio"] = p95_ratio
                if p95_ratio > rules.max_p95_wall_ratio:
                    violations.append(
                        f"Warm median sample-P95 wall-time ratio {p95_ratio:.4f} exceeds "
                        f"{rules.max_p95_wall_ratio:.4f}."
                    )
            elif rules.fail_closed:
                violations.append("Warm sample-P95 wall-time comparison is unavailable.")
    elif rules.check_performance and not rules.require_baseline_repeat_evidence:
        baseline_rtf = baseline.get("aggregate", {}).get("rtf")
        candidate_rtf = candidate.get("aggregate", {}).get("rtf")
        if (
            isinstance(baseline_rtf, int | float)
            and baseline_rtf > 0
            and isinstance(candidate_rtf, int | float)
        ):
            ratio = float(candidate_rtf) / float(baseline_rtf)
            if ratio > rules.max_rtf_ratio:
                violations.append(f"RTF ratio {ratio:.4f} exceeds {rules.max_rtf_ratio:.4f}.")
        elif rules.fail_closed:
            violations.append("RTF comparison is unavailable.")
        if rules.max_p95_wall_ratio is not None:
            baseline_p95 = baseline.get("aggregate", {}).get("processing_seconds_p95")
            candidate_p95 = candidate.get("aggregate", {}).get("processing_seconds_p95")
            if (
                isinstance(baseline_p95, int | float)
                and baseline_p95 > 0
                and isinstance(candidate_p95, int | float)
            ):
                p95_ratio = float(candidate_p95) / float(baseline_p95)
                if p95_ratio > rules.max_p95_wall_ratio:
                    violations.append(
                        f"P95 wall-time ratio {p95_ratio:.4f} exceeds " f"{rules.max_p95_wall_ratio:.4f}."
                    )
            elif rules.fail_closed:
                violations.append("P95 wall-time comparison is unavailable.")

    failed = int(candidate.get("aggregate", {}).get("failed_sample_count", 0) or 0)
    if failed > rules.max_failed_samples:
        violations.append(f"Candidate has {failed} failed samples; limit is {rules.max_failed_samples}.")

    for bucket_path in rules.critical_buckets:
        parts = bucket_path.split("/", 1)
        if len(parts) != 2:
            violations.append(f"Invalid critical bucket path: {bucket_path!r}.")
            continue
        group, name = parts
        baseline_bucket = baseline.get("buckets", {}).get(group, {}).get(name, {})
        candidate_bucket = candidate.get("buckets", {}).get(group, {}).get(name, {})
        baseline_wer = baseline_bucket.get("wer")
        candidate_wer = candidate_bucket.get("wer")
        if isinstance(baseline_wer, int | float) and isinstance(candidate_wer, int | float):
            delta = float(candidate_wer) - float(baseline_wer)
            if delta > rules.max_critical_bucket_wer_delta:
                violations.append(
                    f"Critical bucket {bucket_path} WER delta {delta:.6f} exceeds "
                    f"{rules.max_critical_bucket_wer_delta:.6f}."
                )
        elif rules.fail_closed:
            violations.append(f"Critical bucket {bucket_path} WER comparison is unavailable.")
        baseline_cer = baseline_bucket.get("cer")
        candidate_cer = candidate_bucket.get("cer")
        if isinstance(baseline_cer, int | float) and isinstance(candidate_cer, int | float):
            delta = float(candidate_cer) - float(baseline_cer)
            if delta > rules.max_critical_bucket_cer_delta:
                violations.append(
                    f"Critical bucket {bucket_path} CER delta {delta:.6f} exceeds "
                    f"{rules.max_critical_bucket_cer_delta:.6f}."
                )
        elif rules.fail_closed:
            violations.append(f"Critical bucket {bucket_path} CER comparison is unavailable.")

    if rules.require_confidence_bounds:
        statistics = comparison.get("paired_statistics", {})
        confidence_orientations = {
            "wer": (False, rules.noninferiority_margins.get("wer", rules.max_wer_delta)),
            "cer": (False, rules.noninferiority_margins.get("cer", rules.max_cer_delta)),
            "harmful_repair_rate": (
                False,
                rules.noninferiority_margins.get(
                    "harmful_repair_rate",
                    rules.max_harmful_repair_rate_delta,
                ),
            ),
            "hallucinated_words_per_silence_minute": (
                False,
                rules.noninferiority_margins.get(
                    "hallucinated_words_per_silence_minute",
                    rules.max_hallucinated_words_per_silence_minute_delta,
                ),
            ),
            "short_utterance_recall": (
                True,
                rules.noninferiority_margins.get(
                    "short_utterance_recall",
                    max(0.0, -rules.min_short_utterance_recall_delta),
                ),
            ),
            "boundary_wer": (False, rules.noninferiority_margins.get("boundary_wer", 0.0)),
            "alignment_word_timestamp_mae_seconds": (
                False,
                rules.noninferiority_margins.get("alignment_word_timestamp_mae_seconds", 0.0),
            ),
            "alignment_word_coverage": (
                True,
                rules.noninferiority_margins.get("alignment_word_coverage", 0.0),
            ),
            "der": (False, rules.noninferiority_margins.get("der", 0.0)),
            "jer": (False, rules.noninferiority_margins.get("jer", 0.0)),
            "repair_acceptance_precision": (
                True,
                rules.noninferiority_margins.get("repair_acceptance_precision", 0.0),
            ),
            "vad_precision": (True, rules.noninferiority_margins.get("vad_precision", 0.0)),
            "vad_recall": (True, rules.noninferiority_margins.get("vad_recall", 0.0)),
            "speech_deletion_rate": (
                False,
                rules.noninferiority_margins.get("speech_deletion_rate", 0.0),
            ),
            "cpwer": (False, rules.noninferiority_margins.get("cpwer", 0.0)),
            "tcpwer": (False, rules.noninferiority_margins.get("tcpwer", 0.0)),
            "timing_invariant_violation_rate": (
                False,
                rules.noninferiority_margins.get("timing_invariant_violation_rate", 0.0),
            ),
            "subtitle_timing_violation_rate": (
                False,
                rules.noninferiority_margins.get("subtitle_timing_violation_rate", 0.0),
            ),
        }
        requested_confidence_metrics = rules.confidence_metrics or (
            "wer",
            "cer",
            "harmful_repair_rate",
            "hallucinated_words_per_silence_minute",
            "short_utterance_recall",
        )
        for metric in requested_confidence_metrics:
            if metric not in confidence_orientations:
                violations.append(f"Unsupported confidence-bound metric {metric!r}.")
                continue
            higher_is_better, margin = confidence_orientations[metric]
            report = statistics.get(metric, {})
            low = report.get("ci_low") if isinstance(report, dict) else None
            high = report.get("ci_high") if isinstance(report, dict) else None
            if not isinstance(low, int | float) or not isinstance(high, int | float):
                violations.append(f"{metric} paired confidence interval is unavailable.")
                continue
            if higher_is_better and float(low) < -float(margin):
                violations.append(
                    f"{metric} CI lower bound {float(low):.6f} is below "
                    f"non-inferiority bound {-float(margin):.6f}."
                )
            if not higher_is_better and float(high) > float(margin):
                violations.append(
                    f"{metric} CI upper bound {float(high):.6f} exceeds "
                    f"non-inferiority margin {float(margin):.6f}."
                )
        critical_statistics = comparison.get("critical_bucket_statistics", {})
        critical_cer_statistics = comparison.get("critical_bucket_cer_statistics", {})
        for bucket_path in rules.critical_buckets:
            report = critical_statistics.get(bucket_path, {})
            high = report.get("ci_high") if isinstance(report, dict) else None
            margin = rules.noninferiority_margins.get(
                f"bucket:{bucket_path}:wer",
                rules.max_critical_bucket_wer_delta,
            )
            if not isinstance(high, int | float):
                violations.append(
                    f"Critical bucket {bucket_path} paired WER confidence interval is unavailable."
                )
            elif float(high) > float(margin):
                violations.append(
                    f"Critical bucket {bucket_path} WER CI upper bound {float(high):.6f} "
                    f"exceeds {float(margin):.6f}."
                )
            cer_report = critical_cer_statistics.get(bucket_path, {})
            cer_high = cer_report.get("ci_high") if isinstance(cer_report, dict) else None
            cer_margin = rules.noninferiority_margins.get(
                f"bucket:{bucket_path}:cer",
                rules.max_critical_bucket_cer_delta,
            )
            if not isinstance(cer_high, int | float):
                violations.append(
                    f"Critical bucket {bucket_path} paired CER confidence interval is unavailable."
                )
            elif float(cer_high) > float(cer_margin):
                violations.append(
                    f"Critical bucket {bucket_path} CER CI upper bound {float(cer_high):.6f} "
                    f"exceeds {float(cer_margin):.6f}."
                )

    def validate_repeat_evidence(
        label: str,
        evidence: dict[str, Any] | None,
        run: dict[str, Any],
        *,
        required: bool,
    ) -> None:
        if not isinstance(evidence, dict):
            if required:
                violations.append(f"{label} repeat/stability evidence is missing.")
            return
        partitions = evidence.get("partitions", {})
        warm = partitions.get("warm", {}) if isinstance(partitions, dict) else {}
        cold = partitions.get("cold", {}) if isinstance(partitions, dict) else {}
        warm_count = int(
            evidence.get(
                "observed_warm_runs",
                warm.get("run_count", 0) if isinstance(warm, dict) else 0,
            )
            or 0
        )
        cold_count = int(
            evidence.get(
                "observed_cold_runs",
                cold.get("run_count", 0) if isinstance(cold, dict) else 0,
            )
            or 0
        )
        if rules.required_repeat_count > 1 and warm_count < rules.required_repeat_count:
            violations.append(
                f"{label} has {warm_count} evidenced warm repeats; "
                f"{rules.required_repeat_count} required."
            )
        if rules.require_cold_run and cold_count < 1:
            violations.append(f"{label} has no separately evidenced cold run.")
        if evidence.get("complete") is not True:
            violations.append(f"{label} stability evidence is incomplete.")
        run_ids = evidence.get("run_ids", [])
        if isinstance(run_ids, list) and run.get("run_id") not in run_ids:
            violations.append(f"{label} selected run is absent from its stability evidence.")
        expected_links = {
            "corpus_identity": run.get("corpus_identity"),
            "evaluation_policy_identity": run.get("evaluation_policy_identity"),
            "dependency_identity": run.get("dependency_identity"),
            "model_identity": run.get("model_identity"),
            "configuration_identity": run.get("configuration", {}).get("configuration_identity"),
            "hardware_label": run.get("hardware_label"),
            "random_seed": run.get("random_seed"),
        }
        for key, expected in expected_links.items():
            if evidence.get(key) != expected:
                violations.append(f"{label} stability evidence has incompatible {key}.")

    candidate_required = rules.required_repeat_count > 1 or rules.require_cold_run
    validate_repeat_evidence(
        "Candidate",
        candidate_repeat_evidence,
        candidate,
        required=candidate_required,
    )
    validate_repeat_evidence(
        "Baseline",
        baseline_repeat_evidence,
        baseline,
        required=rules.require_baseline_repeat_evidence,
    )
    if isinstance(baseline_repeat_evidence, dict) and isinstance(
        candidate_repeat_evidence, dict
    ):
        for key in (
            "corpus_identity",
            "evaluation_policy_identity",
            "dependency_identity",
            "model_identity",
            "configuration_identity",
            "hardware_label",
            "random_seed",
        ):
            if baseline_repeat_evidence.get(key) != candidate_repeat_evidence.get(key):
                violations.append(f"Baseline/candidate stability evidence differs in {key}.")
    performance_evidence = comparison.get("performance_evidence")
    if isinstance(performance_evidence, dict):
        # Do not expose a positive performance-claim flag when either the
        # repeat linkage or the actual regression thresholds failed.
        performance_evidence["claim_eligible"] = not violations

    return RegressionGateResult(not violations, tuple(violations), comparison)


def save_gate_result(
    path: Path | str,
    result: RegressionGateResult,
    *,
    rules_path: Path | str | None = None,
) -> Path:
    destination = Path(path).expanduser().resolve()
    payload = result.to_dict()
    if rules_path is not None:
        payload["regression_rules_sha256"] = sha256_file(Path(rules_path).expanduser().resolve())
    write_json(destination, payload)
    return destination
