from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.storage.manifest import read_json, write_json


class ComparisonVerdict(StrEnum):
    IMPROVED = "improved"
    UNCHANGED = "unchanged"
    REGRESSED = "regressed"
    INCOMPARABLE = "incomparable"


@dataclass(frozen=True, slots=True)
class SampleComparison:
    sample_id: str
    verdict: ComparisonVerdict
    wer_delta: float | None
    cer_delta: float | None
    rtf_delta: float | None
    short_utterance_recall_delta: float | None
    hallucinated_words_per_silence_minute_delta: float | None
    extra_decode_attempts_delta: int | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["verdict"] = self.verdict.value
        payload["reasons"] = list(self.reasons)
        return payload


def _value(payload: dict[str, Any], *path: str) -> float | int | None:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current if isinstance(current, int | float) else None


def _delta(candidate: float | int | None, baseline: float | int | None) -> float | None:
    if candidate is None or baseline is None:
        return None
    return float(candidate) - float(baseline)


def compare_sample(baseline: dict[str, Any], candidate: dict[str, Any]) -> SampleComparison:
    if baseline.get("status") != "completed" or candidate.get("status") != "completed":
        return SampleComparison(
            sample_id=str(candidate.get("sample_id", baseline.get("sample_id", "unknown"))),
            verdict=ComparisonVerdict.INCOMPARABLE,
            wer_delta=None,
            cer_delta=None,
            rtf_delta=None,
            short_utterance_recall_delta=None,
            hallucinated_words_per_silence_minute_delta=None,
            extra_decode_attempts_delta=None,
            reasons=("One of the sample runs did not complete.",),
        )
    baseline_metrics = dict(baseline.get("metrics", {}))
    candidate_metrics = dict(candidate.get("metrics", {}))
    wer_delta = _delta(
        _value(candidate_metrics, "text", "wer"),
        _value(baseline_metrics, "text", "wer"),
    )
    cer_delta = _delta(
        _value(candidate_metrics, "text", "cer"),
        _value(baseline_metrics, "text", "cer"),
    )
    rtf_delta = _delta(
        _value(candidate.get("runtime", {}), "rtf"),
        _value(baseline.get("runtime", {}), "rtf"),
    )
    short_delta = _delta(
        _value(candidate_metrics, "boundary", "short_utterance_recall"),
        _value(baseline_metrics, "boundary", "short_utterance_recall"),
    )
    hallucination_delta = _delta(
        _value(candidate_metrics, "silence", "hallucinated_words_per_silence_minute"),
        _value(baseline_metrics, "silence", "hallucinated_words_per_silence_minute"),
    )
    repair_delta_raw = _delta(
        _value(candidate_metrics, "repair", "extra_decode_attempts"),
        _value(baseline_metrics, "repair", "extra_decode_attempts"),
    )
    repair_delta = None if repair_delta_raw is None else int(repair_delta_raw)

    quality_deltas = [item for item in (wer_delta, cer_delta) if item is not None]
    reasons: list[str] = []
    if quality_deltas and any(item > 1e-9 for item in quality_deltas):
        verdict = ComparisonVerdict.REGRESSED
        reasons.append("At least one reference-backed error rate increased.")
    elif quality_deltas and any(item < -1e-9 for item in quality_deltas):
        verdict = ComparisonVerdict.IMPROVED
        reasons.append("At least one reference-backed error rate decreased without another increasing.")
    elif quality_deltas:
        verdict = ComparisonVerdict.UNCHANGED
        reasons.append("Reference-backed error rates are unchanged.")
    else:
        verdict = ComparisonVerdict.INCOMPARABLE
        reasons.append("Reference-backed WER/CER is unavailable.")
    return SampleComparison(
        sample_id=str(candidate["sample_id"]),
        verdict=verdict,
        wer_delta=wer_delta,
        cer_delta=cer_delta,
        rtf_delta=rtf_delta,
        short_utterance_recall_delta=short_delta,
        hallucinated_words_per_silence_minute_delta=hallucination_delta,
        extra_decode_attempts_delta=repair_delta,
        reasons=tuple(reasons),
    )


def compare_runs(baseline_path: Path | str, candidate_path: Path | str) -> dict[str, Any]:
    baseline = read_json(Path(baseline_path))
    candidate = read_json(Path(candidate_path))
    if baseline.get("corpus_identity") != candidate.get("corpus_identity"):
        raise ValueError("Baseline and candidate use different corpus identities.")
    baseline_samples = {item["sample_id"]: item for item in baseline.get("samples", [])}
    candidate_samples = {item["sample_id"]: item for item in candidate.get("samples", [])}
    common = sorted(set(baseline_samples) & set(candidate_samples))
    comparisons = [compare_sample(baseline_samples[item], candidate_samples[item]) for item in common]
    verdict_counts = {verdict.value: 0 for verdict in ComparisonVerdict}
    for comparison in comparisons:
        verdict_counts[comparison.verdict.value] += 1

    aggregate_deltas: dict[str, float | None] = {}
    for key in (
        "wer",
        "cer",
        "rtf",
        "short_utterance_recall",
        "harmful_repair_rate",
        "hallucinated_words_per_silence_minute",
    ):
        aggregate_deltas[key] = _delta(
            _value(candidate.get("aggregate", {}), key),
            _value(baseline.get("aggregate", {}), key),
        )
    return {
        "schema_version": 1,
        "baseline_run_id": baseline.get("run_id"),
        "candidate_run_id": candidate.get("run_id"),
        "corpus_identity": candidate.get("corpus_identity"),
        "aggregate_deltas": aggregate_deltas,
        "verdict_counts": verdict_counts,
        "samples": [item.to_dict() for item in comparisons],
    }


def save_comparison(path: Path | str, comparison: dict[str, Any]) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, comparison)
    return destination
