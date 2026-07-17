from __future__ import annotations

from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from app.evaluation.identity import semantic_identity
from app.storage.manifest import read_json, write_json

_STABILITY_METRICS = (
    "wer",
    "cer",
    "rtf",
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
    configurations = {semantic_identity(run.get("configuration", {})) for run in runs}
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
        mean = fmean(values)
        deviation = pstdev(values) if len(values) > 1 else 0.0
        status = "measured" if len(values) == required_count else "incomplete"
        metrics[metric] = {
            "status": status,
            "count": len(values),
            "expected_count": required_count,
            "missing_count": missing + max(0, required_count - len(runs)),
            "mean": mean,
            "stddev": deviation,
            "minimum": min(values),
            "maximum": max(values),
            "observed_range": max(values) - min(values),
            "three_sigma_observation": 3.0 * deviation,
        }
        if status != "measured":
            diagnostics.append(f"{metric} has {len(values)} measured runs; {required_count} required.")
    complete = len(runs) == required_count and not diagnostics
    return {
        "schema_version": 2,
        "corpus_identity": next(iter(identities)),
        "evaluation_policy_identity": runs[0].get("evaluation_policy_identity"),
        "source_identity": runs[0].get("source_identity"),
        "run_ids": [run.get("run_id") for run in runs],
        "expected_run_count": required_count,
        "observed_run_count": len(runs),
        "complete": complete,
        "diagnostics": diagnostics,
        "metrics": metrics,
        "note": (
            "three_sigma_observation is descriptive only. Review repeated-run variance "
            "before choosing explicit regression thresholds."
        ),
    }


def save_stability_report(path: Path | str, payload: dict[str, Any]) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, payload)
    return destination


__all__ = ["analyze_run_stability", "save_stability_report"]
