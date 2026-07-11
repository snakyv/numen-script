from __future__ import annotations

from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from app.storage.manifest import read_json, write_json

_STABILITY_METRICS = (
    "wer",
    "cer",
    "rtf",
    "short_utterance_recall",
    "harmful_repair_rate",
    "hallucinated_words_per_silence_minute",
)


def analyze_run_stability(run_paths: list[Path | str]) -> dict[str, Any]:
    if len(run_paths) < 2:
        raise ValueError("Stability analysis requires at least two repeated runs.")
    runs = [read_json(Path(path).expanduser().resolve()) for path in run_paths]
    identities = {str(run.get("corpus_identity")) for run in runs}
    if len(identities) != 1:
        raise ValueError("Repeated runs use different corpus identities.")
    configurations = {
        str(run.get("configuration", {}))
        for run in runs
    }
    if len(configurations) != 1:
        raise ValueError("Repeated runs use different quality-lab configurations.")

    metrics: dict[str, Any] = {}
    for metric in _STABILITY_METRICS:
        values = [
            float(value)
            for run in runs
            if isinstance((value := run.get("aggregate", {}).get(metric)), int | float)
        ]
        if not values:
            metrics[metric] = None
            continue
        mean = fmean(values)
        deviation = pstdev(values) if len(values) > 1 else 0.0
        metrics[metric] = {
            "count": len(values),
            "mean": mean,
            "stddev": deviation,
            "minimum": min(values),
            "maximum": max(values),
            "observed_range": max(values) - min(values),
            "three_sigma_observation": 3.0 * deviation,
        }
    return {
        "schema_version": 1,
        "corpus_identity": next(iter(identities)),
        "run_ids": [run.get("run_id") for run in runs],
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
