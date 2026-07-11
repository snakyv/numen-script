from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.evaluation.comparison import compare_runs
from app.storage.manifest import write_json


@dataclass(frozen=True, slots=True)
class RegressionRules:
    max_wer_delta: float
    max_cer_delta: float
    max_rtf_ratio: float
    max_harmful_repair_rate_delta: float
    max_hallucinated_words_per_silence_minute_delta: float
    min_short_utterance_recall_delta: float
    max_failed_samples: int = 0
    require_reference_metrics: bool = True
    critical_buckets: tuple[str, ...] = ()
    max_critical_bucket_wer_delta: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RegressionRules:
        return cls(
            max_wer_delta=float(payload["max_wer_delta"]),
            max_cer_delta=float(payload["max_cer_delta"]),
            max_rtf_ratio=float(payload["max_rtf_ratio"]),
            max_harmful_repair_rate_delta=float(payload["max_harmful_repair_rate_delta"]),
            max_hallucinated_words_per_silence_minute_delta=float(
                payload["max_hallucinated_words_per_silence_minute_delta"]
            ),
            min_short_utterance_recall_delta=float(payload["min_short_utterance_recall_delta"]),
            max_failed_samples=int(payload.get("max_failed_samples", 0)),
            require_reference_metrics=bool(payload.get("require_reference_metrics", True)),
            critical_buckets=tuple(str(item) for item in payload.get("critical_buckets", [])),
            max_critical_bucket_wer_delta=float(payload.get("max_critical_bucket_wer_delta", 0.0)),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["critical_buckets"] = list(self.critical_buckets)
        return payload


@dataclass(frozen=True, slots=True)
class RegressionGateResult:
    passed: bool
    violations: tuple[str, ...]
    comparison: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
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
) -> RegressionGateResult:
    from app.storage.manifest import read_json

    comparison = compare_runs(baseline_path, candidate_path)
    baseline = read_json(Path(baseline_path))
    candidate = read_json(Path(candidate_path))
    deltas = comparison["aggregate_deltas"]
    violations: list[str] = []

    if rules.require_reference_metrics:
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
    for name, value, limit, mode in checks:
        if value is None:
            continue
        if mode == "max" and float(value) > limit:
            violations.append(f"{name} delta {float(value):.6f} exceeds {limit:.6f}.")
        if mode == "min" and float(value) < limit:
            violations.append(f"{name} delta {float(value):.6f} is below {limit:.6f}.")

    baseline_rtf = baseline.get("aggregate", {}).get("rtf")
    candidate_rtf = candidate.get("aggregate", {}).get("rtf")
    if isinstance(baseline_rtf, int | float) and baseline_rtf > 0 and isinstance(candidate_rtf, int | float):
        ratio = float(candidate_rtf) / float(baseline_rtf)
        if ratio > rules.max_rtf_ratio:
            violations.append(f"RTF ratio {ratio:.4f} exceeds {rules.max_rtf_ratio:.4f}.")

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

    return RegressionGateResult(not violations, tuple(violations), comparison)


def save_gate_result(path: Path | str, result: RegressionGateResult) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, result.to_dict())
    return destination
