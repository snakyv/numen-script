from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from app.evaluation.results import SampleEvaluationResult


def _nested(metrics: dict[str, Any], *path: str) -> float | int | None:
    current: Any = metrics
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current if isinstance(current, int | float) else None


def aggregate_samples(samples: Iterable[SampleEvaluationResult]) -> dict[str, Any]:
    all_samples = list(samples)
    items = [sample for sample in all_samples if sample.status == "completed"]
    total_duration = sum(max(0.0, sample.duration_seconds) for sample in items)
    reference_words = sum(int(_nested(sample.metrics, "text", "reference_word_count") or 0) for sample in items)
    total_errors = sum(
        int(_nested(sample.metrics, "text", "substitutions") or 0)
        + int(_nested(sample.metrics, "text", "deletions") or 0)
        + int(_nested(sample.metrics, "text", "insertions") or 0)
        for sample in items
    )
    reference_chars = sum(int(_nested(sample.metrics, "text", "reference_char_count") or 0) for sample in items)
    weighted_cer_numerator = sum(
        float(cer) * int(chars)
        for sample in items
        if (cer := _nested(sample.metrics, "text", "cer")) is not None
        and (chars := _nested(sample.metrics, "text", "reference_char_count")) is not None
    )
    processing = sum(float(_nested(sample.runtime, "processing_seconds") or 0.0) for sample in items)
    extra_attempts = sum(int(_nested(sample.metrics, "repair", "extra_decode_attempts") or 0) for sample in items)
    harmful = sum(int(_nested(sample.metrics, "repair", "harmful_repairs") or 0) for sample in items)
    accepted = sum(int(_nested(sample.metrics, "repair", "accepted_repairs") or 0) for sample in items)
    primary_candidates = sum(
        int(_nested(sample.metrics, "repair", "primary_candidates") or 0)
        for sample in items
    )
    policy_triggered = sum(
        int(_nested(sample.metrics, "repair", "policy_triggered_repairs") or 0)
        for sample in items
    )
    policy_suppressed = sum(
        int(_nested(sample.metrics, "repair", "policy_suppressed_repairs") or 0)
        for sample in items
    )
    natural_suppressed = sum(
        int(_nested(sample.metrics, "repair", "natural_repetition_suppressed") or 0)
        for sample in items
    )
    shadow_disagreements = sum(
        int(_nested(sample.metrics, "repair", "shadow_disagreements") or 0)
        for sample in items
    )
    no_op_retries = sum(
        int(_nested(sample.metrics, "repair", "no_op_retry_attempts") or 0)
        for sample in items
    )
    equivalent_retries = sum(
        int(_nested(sample.metrics, "repair", "equivalent_retry_candidates") or 0)
        for sample in items
    )
    material_retries = sum(
        int(_nested(sample.metrics, "repair", "material_retry_candidates") or 0)
        for sample in items
    )
    hallucinated = sum(int(_nested(sample.metrics, "silence", "hallucinated_words") or 0) for sample in items)
    silence_seconds = sum(float(_nested(sample.metrics, "silence", "silence_duration_seconds") or 0.0) for sample in items)
    short_counts = sum(int(_nested(sample.metrics, "boundary", "short_utterance_count") or 0) for sample in items)
    short_recalled = sum(
        int(
            _nested(sample.metrics, "boundary", "short_utterance_recalled")
            or round(
                float(_nested(sample.metrics, "boundary", "short_utterance_recall") or 0.0)
                * int(_nested(sample.metrics, "boundary", "short_utterance_count") or 0)
            )
        )
        for sample in items
    )
    return {
        "sample_count": len(items),
        "failed_sample_count": sum(1 for sample in all_samples if sample.status != "completed"),
        "audio_duration_seconds": round(total_duration, 4),
        "processing_seconds": round(processing, 4),
        "wer": (total_errors / reference_words if reference_words else None),
        "cer": (weighted_cer_numerator / reference_chars if reference_chars else None),
        "reference_word_count": reference_words,
        "reference_char_count": reference_chars,
        "rtf": (processing / total_duration if total_duration > 0.0 else 0.0),
        "short_utterance_recall": (short_recalled / short_counts if short_counts else None),
        "accepted_repairs": accepted,
        "harmful_repairs": harmful,
        "harmful_repair_rate": (harmful / accepted if accepted else None),
        "extra_decode_attempts": extra_attempts,
        "repair_trigger_rate": (
            policy_triggered / primary_candidates if primary_candidates else 0.0
        ),
        "extra_decode_rate": (
            extra_attempts / primary_candidates if primary_candidates else 0.0
        ),
        "retry_acceptance_rate": (accepted / extra_attempts if extra_attempts else None),
        "no_op_retry_rate": (no_op_retries / extra_attempts if extra_attempts else None),
        "equivalent_candidate_rate": (
            equivalent_retries / (equivalent_retries + material_retries)
            if equivalent_retries + material_retries
            else None
        ),
        "natural_repetition_false_positive_rate": (
            natural_suppressed / policy_suppressed if policy_suppressed else None
        ),
        "policy_suppression_rate": (
            policy_suppressed / (policy_triggered + policy_suppressed)
            if policy_triggered + policy_suppressed
            else 0.0
        ),
        "shadow_disagreement_rate": (
            shadow_disagreements / primary_candidates if primary_candidates else 0.0
        ),
        "hallucinated_words_per_silence_minute": (
            hallucinated / (silence_seconds / 60.0) if silence_seconds > 0.0 else 0.0
        ),
    }


def _bucket(samples: list[SampleEvaluationResult], key: Callable[[SampleEvaluationResult], str]) -> dict[str, Any]:
    groups: dict[str, list[SampleEvaluationResult]] = defaultdict(list)
    for sample in samples:
        groups[key(sample)].append(sample)
    return {name: aggregate_samples(group) for name, group in sorted(groups.items())}



def _duration_bucket(seconds: float) -> str:
    if seconds < 60.0:
        return "under_1m"
    if seconds < 600.0:
        return "1m_to_10m"
    if seconds < 3600.0:
        return "10m_to_1h"
    return "over_1h"

def build_buckets(samples: Iterable[SampleEvaluationResult]) -> dict[str, Any]:
    items = list(samples)
    by_tag: dict[str, list[SampleEvaluationResult]] = defaultdict(list)
    for sample in items:
        for tag in sample.tags:
            by_tag[tag].append(sample)
    return {
        "language": _bucket(items, lambda item: item.language),
        "difficulty": _bucket(items, lambda item: item.difficulty),
        "split": _bucket(items, lambda item: item.split),
        "profile": _bucket(items, lambda item: item.profile or "unknown"),
        "device": _bucket(items, lambda item: item.device or "unknown"),
        "segmentation_owner": _bucket(items, lambda item: item.segmentation_owner or "unknown"),
        "repair_used": _bucket(items, lambda item: str(item.repair_used).lower()),
        "duration": _bucket(items, lambda item: _duration_bucket(item.duration_seconds)),
        "expected_speakers": _bucket(
            items,
            lambda item: "unknown" if item.expected_speakers is None else str(item.expected_speakers),
        ),
        "contains_music": _bucket(items, lambda item: str(item.contains_music).lower()),
        "contains_code_switching": _bucket(
            items, lambda item: str(item.contains_code_switching).lower()
        ),
        "tags": {name: aggregate_samples(group) for name, group in sorted(by_tag.items())},
    }
