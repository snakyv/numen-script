from __future__ import annotations

from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Any

from app.evaluation.identity import semantic_identity
from app.storage.manifest import read_json, write_json

_STABILITY_METRICS = (
    "wer",
    "cer",
    "rtf",
    "rtf_p95",
    "processing_seconds",
    "processing_seconds_p95",
    "short_utterance_recall",
    "harmful_repair_rate",
    "hallucinated_words_per_silence_minute",
)


def _metric(run: dict[str, Any], name: str) -> float | None:
    envelope = run.get("metric_availability", {}).get(name, {})
    if isinstance(envelope, dict) and envelope.get("status") == "measured":
        value = envelope.get("value")
        return float(value) if isinstance(value, int | float) else None
    value = run.get("aggregate", {}).get(name)
    return float(value) if isinstance(value, int | float) else None


def _quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = min(1.0, max(0.0, probability)) * (len(ordered) - 1)
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _performance_mode(run: dict[str, Any]) -> str:
    value = run.get("performance_mode")
    if isinstance(value, str) and value:
        return value
    run_context = run.get("configuration", {}).get("evaluation_run", {})
    if isinstance(run_context, dict) and isinstance(run_context.get("performance_mode"), str):
        return str(run_context["performance_mode"])
    return "unspecified"


def _configuration_identity(run: dict[str, Any]) -> str:
    configuration = run.get("configuration", {})
    if isinstance(configuration, dict):
        recorded = configuration.get("configuration_identity")
        if isinstance(recorded, str) and recorded:
            return recorded
        stable = {
            key: value
            for key, value in configuration.items()
            if key not in {"evaluation_run", "split", "qualification_profile"}
        }
        return semantic_identity(stable)
    return semantic_identity(configuration)


def _metric_summary(values: list[float], *, expected_count: int) -> dict[str, Any]:
    if not values:
        return {
            "status": "unavailable",
            "count": 0,
            "expected_count": expected_count,
            "missing_count": expected_count,
            "reason": "Metric was unavailable in every repeated run.",
        }
    mean = fmean(values)
    deviation = pstdev(values) if len(values) > 1 else 0.0
    center = median(values)
    absolute_deviations = [abs(item - center) for item in values]
    return {
        "status": "measured" if len(values) == expected_count else "incomplete",
        "count": len(values),
        "expected_count": expected_count,
        "missing_count": max(0, expected_count - len(values)),
        "mean": mean,
        "median": center,
        "mad": median(absolute_deviations),
        "stddev": deviation,
        "between_run_variance": deviation**2,
        "minimum": min(values),
        "p05": _quantile(values, 0.05),
        "p50": _quantile(values, 0.50),
        "p95": _quantile(values, 0.95),
        "maximum": max(values),
        "observed_range": max(values) - min(values),
        "three_sigma_observation": 3.0 * deviation,
    }


def analyze_run_stability(
    run_paths: list[Path | str],
    *,
    expected_run_count: int | None = None,
) -> dict[str, Any]:
    if len(run_paths) < 2:
        raise ValueError("Stability analysis requires at least two repeated runs.")
    if expected_run_count is not None and expected_run_count < 2:
        raise ValueError("expected_run_count must be at least two.")
    runs = [read_json(Path(path).expanduser().resolve()) for path in run_paths]
    identities = {str(run.get("corpus_identity")) for run in runs}
    if len(identities) != 1:
        raise ValueError("Repeated runs use different corpus identities.")
    configurations = {_configuration_identity(run) for run in runs}
    if len(configurations) != 1:
        raise ValueError("Repeated runs use different quality-lab configurations.")
    stage9 = any(int(run.get("schema_version", 1) or 1) >= 2 for run in runs)
    identity_keys = (
        "evaluation_policy_identity",
        "source_identity",
        "dependency_identity",
        "model_identity",
    )
    if stage9:
        for key in identity_keys:
            values = {run.get(key) for run in runs}
            if None in values or "" in values or len(values) != 1:
                raise ValueError(f"Repeated runs have incompatible {key} values.")
        hardware_labels = {run.get("hardware_label") for run in runs}
        if None in hardware_labels or "" in hardware_labels:
            raise ValueError("Repeated Stage 9 runs require an explicit hardware label.")
        if len(hardware_labels) != 1:
            raise ValueError("Repeated runs use different hardware labels.")
        seeds = {run.get("random_seed") for run in runs}
        if None in seeds or len(seeds) != 1:
            raise ValueError("Repeated Stage 9 runs require one identical fixed random seed.")

    required_count = expected_run_count or len(runs)
    metrics: dict[str, Any] = {}
    diagnostics: list[str] = []
    for metric in _STABILITY_METRICS:
        values = [value for run in runs if (value := _metric(run, metric)) is not None]
        missing = len(runs) - len(values)
        if not values:
            metrics[metric] = {
                "status": "unavailable",
                "count": 0,
                "expected_count": required_count,
                "missing_count": len(runs),
                "reason": "Metric was unavailable in every repeated run.",
            }
            diagnostics.append(f"{metric} is unavailable in every run.")
            continue
        metrics[metric] = _metric_summary(values, expected_count=required_count)
        metrics[metric]["missing_count"] = missing + max(0, required_count - len(runs))
        status = str(metrics[metric]["status"])
        if status != "measured":
            diagnostics.append(f"{metric} has {len(values)} measured runs; {required_count} required.")
    partitions: dict[str, Any] = {}
    modes = sorted({_performance_mode(run) for run in runs})
    for mode in modes:
        partition_runs = [run for run in runs if _performance_mode(run) == mode]
        partitions[mode] = {
            "run_ids": [run.get("run_id") for run in partition_runs],
            "run_count": len(partition_runs),
            "metrics": {
                metric: _metric_summary(
                    [value for run in partition_runs if (value := _metric(run, metric)) is not None],
                    expected_count=len(partition_runs),
                )
                for metric in _STABILITY_METRICS
            },
        }
    complete = len(runs) == required_count and not diagnostics
    warm_count = len([run for run in runs if _performance_mode(run) == "warm"])
    cold_count = len([run for run in runs if _performance_mode(run) == "cold"])
    return {
        "schema_version": 3,
        "corpus_identity": next(iter(identities)),
        "evaluation_policy_identity": runs[0].get("evaluation_policy_identity"),
        "source_identity": runs[0].get("source_identity"),
        "dependency_identity": runs[0].get("dependency_identity"),
        "model_identity": runs[0].get("model_identity"),
        "configuration_identity": _configuration_identity(runs[0]),
        "run_ids": [run.get("run_id") for run in runs],
        "expected_run_count": required_count,
        "observed_run_count": len(runs),
        "complete": complete,
        "diagnostics": diagnostics,
        "metrics": metrics,
        "partitions": partitions,
        "seeds": [run.get("random_seed") for run in runs],
        "random_seed": runs[0].get("random_seed"),
        "hardware_label": runs[0].get("hardware_label"),
        "observed_warm_runs": warm_count,
        "observed_cold_runs": cold_count,
        "performance_claim_eligible": complete and warm_count >= 3 and cold_count >= 1,
        "note": (
            "Performance claims require at least three warm repeats and a separately "
            "evidenced process-cold run. three_sigma_observation is descriptive only."
        ),
    }


def save_stability_report(path: Path | str, payload: dict[str, Any]) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, payload)
    return destination


__all__ = ["analyze_run_stability", "save_stability_report"]
