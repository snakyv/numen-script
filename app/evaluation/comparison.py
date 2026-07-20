from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.evaluation.statistics import PairedObservation, paired_block_bootstrap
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


def _value(payload: Mapping[str, Any], *path: str) -> float | int | None:
    current: Any = payload
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    if isinstance(current, bool) or not isinstance(current, int | float):
        return None
    value = float(current)
    return current if math.isfinite(value) else None


def _delta(candidate: float | int | None, baseline: float | int | None) -> float | None:
    if candidate is None or baseline is None:
        return None
    return float(candidate) - float(baseline)


def _aggregate_value(payload: dict[str, Any], key: str) -> float | int | None:
    envelope = payload.get("metric_availability", {}).get(key, {})
    if isinstance(envelope, dict):
        value = envelope.get("value")
        if envelope.get("status") == "measured" and isinstance(value, int | float):
            return value
    return _value(payload.get("aggregate", {}), key)


def _validate_run_identities(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    allow_source_change: bool,
) -> dict[str, Any]:
    if baseline.get("corpus_identity") != candidate.get("corpus_identity"):
        raise ValueError("Baseline and candidate use different corpus identities.")
    stage9 = (
        int(baseline.get("schema_version", 1) or 1) >= 2 or int(candidate.get("schema_version", 1) or 1) >= 2
    )
    identities: dict[str, Any] = {
        "corpus_identity": candidate.get("corpus_identity"),
        "corpus_revision": candidate.get("corpus_revision"),
        "evaluation_policy_identity": candidate.get("evaluation_policy_identity"),
        "baseline_source_identity": baseline.get("source_identity"),
        "candidate_source_identity": candidate.get("source_identity"),
        "dependency_identity": candidate.get("dependency_identity"),
        "model_identity": candidate.get("model_identity"),
        "normalization_policy_digest": candidate.get("normalization_policy_digest"),
        "annotation_guide_digest": candidate.get("annotation_guide_digest"),
        "hardware_label": candidate.get("hardware_label"),
    }
    if not stage9:
        return identities
    for key in ("evaluation_policy_identity", "source_identity", "dependency_identity", "model_identity"):
        if not baseline.get(key) or not candidate.get(key):
            raise ValueError(f"Stage 9 comparison requires {key} in both runs.")
    if baseline.get("evaluation_policy_identity") != candidate.get("evaluation_policy_identity"):
        raise ValueError("Baseline and candidate use different evaluation policy identities.")
    if not allow_source_change and baseline.get("source_identity") != candidate.get("source_identity"):
        raise ValueError("Baseline and candidate use different source identities.")
    if baseline.get("dependency_identity") != candidate.get("dependency_identity"):
        raise ValueError("Baseline and candidate use different dependency identities.")
    if baseline.get("model_identity") != candidate.get("model_identity"):
        raise ValueError("Baseline and candidate use different model identities.")
    for key in ("corpus_revision", "normalization_policy_digest", "annotation_guide_digest"):
        left = baseline.get(key)
        right = candidate.get(key)
        if (left is not None or right is not None) and (not left or not right or left != right):
            raise ValueError(f"Baseline and candidate use incompatible {key} values.")
    baseline_hardware = baseline.get("hardware_label")
    candidate_hardware = candidate.get("hardware_label")
    if (baseline_hardware or candidate_hardware) and (
        not baseline_hardware or baseline_hardware != candidate_hardware
    ):
        raise ValueError("Baseline and candidate use different hardware labels.")
    return identities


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
            reasons=("One of the paired sample runs did not complete.",),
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


def _index_samples(values: Iterable[dict[str, Any]], *, label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for item in values:
        sample_id = str(item.get("sample_id", ""))
        if not sample_id:
            raise ValueError(f"{label} contains a sample without sample_id.")
        if sample_id in indexed:
            raise ValueError(f"{label} contains duplicate sample_id {sample_id!r}.")
        indexed[sample_id] = item
    return indexed


def _pair_identity_issues(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    stage9: bool,
) -> list[str]:
    sample_id = str(candidate.get("sample_id", baseline.get("sample_id", "unknown")))
    issues: list[str] = []
    for key in ("language", "split", "source_group_id", "strata"):
        left = baseline.get(key)
        right = candidate.get(key)
        if (left is not None or right is not None) and left != right:
            issues.append(f"Sample {sample_id!r} has different {key} values.")
    left_duration = baseline.get("duration_seconds")
    right_duration = candidate.get("duration_seconds")
    if (
        isinstance(left_duration, int | float)
        and isinstance(right_duration, int | float)
        and abs(float(left_duration) - float(right_duration)) > 1e-6
    ):
        issues.append(f"Sample {sample_id!r} has different duration_seconds values.")
    if stage9:
        left_reference = baseline.get("reference_sha256")
        right_reference = candidate.get("reference_sha256")
        if not left_reference or not right_reference or left_reference != right_reference:
            issues.append(f"Sample {sample_id!r} has missing or mismatched reference_sha256.")
        left_plan = baseline.get("plan_hash")
        right_plan = candidate.get("plan_hash")
        if not left_plan or not right_plan:
            issues.append(f"Sample {sample_id!r} is missing an execution plan hash.")
        elif left_plan != right_plan:
            issues.append(f"Sample {sample_id!r} has a mismatched execution plan hash.")
    if baseline.get("status") != "completed" or candidate.get("status") != "completed":
        issues.append(f"Sample {sample_id!r} is missing a completed paired result.")
    return issues


def _repair_harmful_rate(sample: Mapping[str, Any]) -> float | None:
    attribution = sample.get("metrics", {}).get("repair", {}).get("reference_attribution", {})
    if not isinstance(attribution, Mapping):
        return None
    harmful = _value(attribution, "harmful_repairs")
    improved = _value(attribution, "improved_repairs")
    unchanged = _value(attribution, "unchanged_repairs")
    if harmful is None:
        return None
    denominator = float(harmful) + float(improved or 0.0) + float(unchanged or 0.0)
    return float(harmful) / denominator if denominator > 0.0 else None


def _repair_acceptance_precision(sample: Mapping[str, Any]) -> float | None:
    attribution = sample.get("metrics", {}).get("repair", {}).get("reference_attribution", {})
    if not isinstance(attribution, Mapping):
        return None
    harmful = _value(attribution, "harmful_repairs")
    improved = _value(attribution, "improved_repairs")
    if harmful is None or improved is None:
        return None
    denominator = float(harmful) + float(improved)
    return float(improved) / denominator if denominator > 0.0 else None


def _metric_ratio(
    sample: Mapping[str, Any],
    numerator_path: tuple[str, ...],
    denominator_path: tuple[str, ...],
) -> float | None:
    numerator = _value(sample, *numerator_path)
    denominator = _value(sample, *denominator_path)
    if numerator is None or denominator is None or float(denominator) <= 0.0:
        return None
    return float(numerator) / float(denominator)


MetricAccessor = Callable[[Mapping[str, Any]], float | None]


_PAIRED_METRICS: dict[str, tuple[MetricAccessor, bool]] = {
    "wer": (lambda item: _as_float(_value(item, "metrics", "text", "wer")), False),
    "cer": (lambda item: _as_float(_value(item, "metrics", "text", "cer")), False),
    "rtf": (lambda item: _as_float(_value(item, "runtime", "rtf")), False),
    "short_utterance_recall": (
        lambda item: _as_float(_value(item, "metrics", "boundary", "short_utterance_recall")),
        True,
    ),
    "hallucinated_words_per_silence_minute": (
        lambda item: _as_float(_value(item, "metrics", "silence", "hallucinated_words_per_silence_minute")),
        False,
    ),
    "harmful_repair_rate": (_repair_harmful_rate, False),
    "repair_acceptance_precision": (_repair_acceptance_precision, True),
    "boundary_wer": (
        lambda item: _as_float(_value(item, "metrics", "boundary", "boundary_wer")),
        False,
    ),
    "alignment_word_timestamp_mae_seconds": (
        lambda item: _as_float(_value(item, "metrics", "alignment", "word_timestamp_mae_seconds")),
        False,
    ),
    "alignment_word_coverage": (
        lambda item: _as_float(_value(item, "metrics", "alignment", "word_coverage")),
        True,
    ),
    "der": (lambda item: _as_float(_value(item, "metrics", "diarization", "der")), False),
    "jer": (lambda item: _as_float(_value(item, "metrics", "diarization", "jer")), False),
    "vad_precision": (
        lambda item: _as_float(_value(item, "metrics", "challenge", "vad", "precision")),
        True,
    ),
    "vad_recall": (
        lambda item: _as_float(_value(item, "metrics", "challenge", "vad", "recall")),
        True,
    ),
    "speech_deletion_rate": (
        lambda item: _as_float(_value(item, "metrics", "challenge", "vad", "speech_deletion_rate")),
        False,
    ),
    "cpwer": (lambda item: _as_float(_value(item, "metrics", "meeting", "cpwer")), False),
    "tcpwer": (lambda item: _as_float(_value(item, "metrics", "meeting", "tcpwer")), False),
    "timing_invariant_violation_rate": (
        lambda item: _metric_ratio(
            item,
            ("metrics", "alignment", "timing_invariant_violation_count"),
            ("metrics", "alignment", "reference_words"),
        ),
        False,
    ),
    "subtitle_timing_violation_rate": (
        lambda item: _metric_ratio(
            item,
            ("metrics", "challenge", "subtitles", "timing_violation_count"),
            ("metrics", "challenge", "subtitles", "cue_count"),
        ),
        False,
    ),
}


def _as_float(value: float | int | None) -> float | None:
    return None if value is None else float(value)


def _duration_bucket(seconds: float) -> str:
    if seconds < 60.0:
        return "under_1m"
    if seconds < 600.0:
        return "1m_to_10m"
    if seconds < 3600.0:
        return "10m_to_1h"
    return "over_1h"


def _sample_in_bucket(sample: Mapping[str, Any], bucket_path: str) -> bool:
    parts = bucket_path.split("/", 1)
    if len(parts) != 2:
        return False
    group, name = parts
    mappings: dict[str, Any] = {
        "language": sample.get("language"),
        "difficulty": sample.get("difficulty"),
        "split": sample.get("split"),
        "profile": sample.get("profile") or "unknown",
        "device": sample.get("device") or "unknown",
        "segmentation_owner": sample.get("segmentation_owner") or "unknown",
        "repair_used": str(bool(sample.get("repair_used"))).lower(),
        "duration": _duration_bucket(float(sample.get("duration_seconds", 0.0) or 0.0)),
        "expected_speakers": (
            "unknown" if sample.get("expected_speakers") is None else str(sample["expected_speakers"])
        ),
        "contains_music": str(bool(sample.get("contains_music"))).lower(),
        "contains_code_switching": str(bool(sample.get("contains_code_switching"))).lower(),
    }
    if group == "tags":
        return name in {str(item) for item in sample.get("tags", [])}
    raw_strata = sample.get("strata", {})
    if isinstance(raw_strata, Mapping) and group in raw_strata:
        values = raw_strata[group]
        if isinstance(values, list | tuple | set):
            return name in {str(item) for item in values}
    return str(mappings.get(group)) == name if group in mappings else False


def _paired_statistics(
    sample_ids: Iterable[str],
    baseline_samples: Mapping[str, dict[str, Any]],
    candidate_samples: Mapping[str, dict[str, Any]],
    *,
    resamples: int,
    seed: int,
    confidence_level: float,
    block_size: int,
    margins: Mapping[str, float],
    metrics: Mapping[str, tuple[MetricAccessor, bool]] = _PAIRED_METRICS,
) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    ordered_ids = tuple(sample_ids)
    for metric, (accessor, higher_is_better) in metrics.items():
        observations: list[PairedObservation] = []
        for sample_id in ordered_ids:
            baseline = baseline_samples[sample_id]
            candidate = candidate_samples[sample_id]
            if baseline.get("status") != "completed" or candidate.get("status") != "completed":
                continue
            baseline_value = accessor(baseline)
            candidate_value = accessor(candidate)
            if baseline_value is None or candidate_value is None:
                continue
            block_id = str(candidate.get("source_group_id") or baseline.get("source_group_id") or sample_id)
            observations.append(
                PairedObservation(
                    sample_id=sample_id,
                    baseline=baseline_value,
                    candidate=candidate_value,
                    block_id=block_id,
                )
            )
        reports[metric] = paired_block_bootstrap(
            observations,
            metric=metric,
            resamples=resamples,
            seed=seed,
            confidence_level=confidence_level,
            margin=float(margins.get(metric, 0.0)),
            higher_is_better=higher_is_better,
            block_size=block_size,
        ).to_dict()
    return reports


def compare_runs(
    baseline_path: Path | str,
    candidate_path: Path | str,
    *,
    allow_source_change: bool = False,
    bootstrap_resamples: int = 0,
    bootstrap_seed: int = 20_260_720,
    bootstrap_block_size: int = 1,
    confidence_level: float = 0.95,
    noninferiority_margins: Mapping[str, float] | None = None,
    critical_buckets: Iterable[str] = (),
) -> dict[str, Any]:
    baseline = read_json(Path(baseline_path))
    candidate = read_json(Path(candidate_path))
    identities = _validate_run_identities(
        baseline,
        candidate,
        allow_source_change=allow_source_change,
    )
    baseline_samples = _index_samples(baseline.get("samples", []), label="Baseline")
    candidate_samples = _index_samples(candidate.get("samples", []), label="Candidate")
    baseline_ids = set(baseline_samples)
    candidate_ids = set(candidate_samples)
    common = sorted(baseline_ids & candidate_ids)
    missing_from_candidate = sorted(baseline_ids - candidate_ids)
    missing_from_baseline = sorted(candidate_ids - baseline_ids)
    pairing_issues = [
        *(f"Candidate is missing sample {item!r}." for item in missing_from_candidate),
        *(f"Baseline is missing sample {item!r}." for item in missing_from_baseline),
    ]
    stage9 = (
        int(baseline.get("schema_version", 1) or 1) >= 2 or int(candidate.get("schema_version", 1) or 1) >= 2
    )
    for sample_id in common:
        pairing_issues.extend(
            _pair_identity_issues(
                baseline_samples[sample_id],
                candidate_samples[sample_id],
                stage9=stage9,
            )
        )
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
        "vad_precision",
        "vad_recall",
        "speech_deletion_rate",
        "cpwer",
        "tcpwer",
        "boundary_wer",
        "alignment_word_timestamp_mae_seconds",
        "alignment_word_coverage",
        "der",
        "jer",
        "repair_acceptance_precision",
        "timing_invariant_violation_rate",
        "subtitle_timing_violation_rate",
    ):
        aggregate_deltas[key] = _delta(
            _aggregate_value(candidate, key),
            _aggregate_value(baseline, key),
        )

    margins = dict(noninferiority_margins or {})
    statistics: dict[str, Any] = {}
    critical_statistics: dict[str, Any] = {}
    critical_cer_statistics: dict[str, Any] = {}
    if bootstrap_resamples > 0:
        statistics = _paired_statistics(
            common,
            baseline_samples,
            candidate_samples,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed,
            confidence_level=confidence_level,
            block_size=bootstrap_block_size,
            margins=margins,
        )
        for bucket_path in sorted(set(critical_buckets)):
            bucket_ids = [
                sample_id
                for sample_id in common
                if _sample_in_bucket(baseline_samples[sample_id], bucket_path)
                and _sample_in_bucket(candidate_samples[sample_id], bucket_path)
            ]
            bucket_statistics = _paired_statistics(
                bucket_ids,
                baseline_samples,
                candidate_samples,
                resamples=bootstrap_resamples,
                seed=bootstrap_seed,
                confidence_level=confidence_level,
                block_size=bootstrap_block_size,
                margins=margins,
                metrics={
                    "wer": _PAIRED_METRICS["wer"],
                    "cer": _PAIRED_METRICS["cer"],
                },
            )
            critical_statistics[bucket_path] = bucket_statistics["wer"]
            critical_cer_statistics[bucket_path] = bucket_statistics["cer"]
    return {
        "schema_version": 3,
        "baseline_run_id": baseline.get("run_id"),
        "candidate_run_id": candidate.get("run_id"),
        "corpus_identity": candidate.get("corpus_identity"),
        "identities": identities,
        "pairing": {
            "complete": not pairing_issues,
            "baseline_sample_count": len(baseline_samples),
            "candidate_sample_count": len(candidate_samples),
            "paired_sample_count": len(common),
            "missing_from_candidate": missing_from_candidate,
            "missing_from_baseline": missing_from_baseline,
            "issues": pairing_issues,
        },
        "bootstrap": {
            "enabled": bootstrap_resamples > 0,
            "resamples": bootstrap_resamples,
            "seed": bootstrap_seed,
            "block_size": bootstrap_block_size,
            "confidence_level": confidence_level,
            "noninferiority_margins": margins,
        },
        "aggregate_deltas": aggregate_deltas,
        "paired_statistics": statistics,
        "critical_bucket_statistics": critical_statistics,
        "critical_bucket_cer_statistics": critical_cer_statistics,
        "verdict_counts": verdict_counts,
        "samples": [item.to_dict() for item in comparisons],
    }


def save_comparison(path: Path | str, comparison: dict[str, Any]) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, comparison)
    return destination


__all__ = [
    "ComparisonVerdict",
    "SampleComparison",
    "compare_runs",
    "compare_sample",
    "save_comparison",
]
