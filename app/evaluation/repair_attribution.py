from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.evaluation.corpus import BenchmarkReference
from app.evaluation.metrics import calculate_error_rates
from app.evaluation.repair_metrics import (
    RepairEvaluationMetrics,
    RepairEvaluationSample,
    calculate_repair_evaluation_metrics,
)

_REPAIR_ACTIONS = {"chunk_retry", "language_retry", "slice_repair"}
_PRIMARY_ACTIONS = {"primary_decode", "baseline_evaluation"}


def _overlap_text(reference: BenchmarkReference, start: float, end: float) -> str:
    texts = [
        segment.text.strip()
        for segment in reference.segments
        if max(0.0, min(end, segment.end) - max(start, segment.start)) > 0.0
        and segment.text.strip()
    ]
    return " ".join(texts).strip()


def _flag_count(summary: dict[str, Any], key: str) -> int:
    evidence = summary.get("evidence", {})
    values = evidence.get(key, []) if isinstance(evidence, dict) else []
    return len(values) if isinstance(values, Sequence) and not isinstance(values, str) else 0


def build_repair_evaluation(
    reference: BenchmarkReference,
    repair_report: dict[str, Any],
    *,
    audio_duration_seconds: float,
) -> RepairEvaluationMetrics:
    summaries = {
        str(item.get("candidate_id")): dict(item)
        for item in repair_report.get("candidate_summaries", [])
        if isinstance(item, dict) and item.get("candidate_id")
    }
    by_chunk: dict[str, list[dict[str, Any]]] = {}
    for summary in summaries.values():
        by_chunk.setdefault(str(summary.get("chunk_id", "")), []).append(summary)

    samples: list[RepairEvaluationSample] = []
    accepted_candidates = repair_report.get("accepted_candidates", {})
    if not isinstance(accepted_candidates, dict):
        accepted_candidates = {}
    for chunk_id, selected_id in accepted_candidates.items():
        selected = summaries.get(str(selected_id))
        if selected is None or selected.get("action") not in _REPAIR_ACTIONS:
            continue
        primary_candidates = [
            item for item in by_chunk.get(str(chunk_id), []) if item.get("action") in _PRIMARY_ACTIONS
        ]
        if not primary_candidates:
            continue
        primary = min(primary_candidates, key=lambda item: int(item.get("attempt_index", 1) or 1))
        start = float(selected.get("audio_start", 0.0) or 0.0)
        end = float(selected.get("audio_end", start) or start)
        reference_text = _overlap_text(reference, start, end)
        before = calculate_error_rates(reference_text, str(primary.get("text", ""))) if reference_text else None
        after = calculate_error_rates(reference_text, str(selected.get("text", ""))) if reference_text else None
        primary_evidence = primary.get("evidence", {}) if isinstance(primary.get("evidence"), dict) else {}
        selected_evidence = selected.get("evidence", {}) if isinstance(selected.get("evidence"), dict) else {}
        samples.append(
            RepairEvaluationSample(
                accepted=True,
                reference_has_speech=bool(reference_text),
                predicted_silence=str(selected.get("outcome")) == "confirmed_silence",
                wer_before=None if before is None else before.wer,
                wer_after=None if after is None else after.wer,
                cer_before=None if before is None else before.cer,
                cer_after=None if after is None else after.cer,
                hallucination_signals_before=_flag_count(primary, "hallucination_flags"),
                hallucination_signals_after=_flag_count(selected, "hallucination_flags"),
                repetition_ratio_before=float(primary_evidence.get("repetition_ratio", 0.0) or 0.0),
                repetition_ratio_after=float(selected_evidence.get("repetition_ratio", 0.0) or 0.0),
            )
        )

    budget = repair_report.get("budget", {})
    if not isinstance(budget, dict):
        budget = {}
    return calculate_repair_evaluation_metrics(
        samples,
        audio_duration_seconds=audio_duration_seconds,
        extra_decode_audio_seconds=float(budget.get("extra_audio_seconds_used", 0.0) or 0.0),
        repair_wall_seconds=float(budget.get("wall_seconds_used", 0.0) or 0.0),
        review_required_count=int(repair_report.get("review_required", 0) or 0),
        budget_exhausted_count=int(repair_report.get("budget_exhausted", 0) or 0),
        decision_count=int(repair_report.get("primary_candidates", 0) or 0),
        extra_decode_attempts=int(repair_report.get("extra_decode_attempts", 0) or 0),
        accepted_repair_count=int(repair_report.get("accepted_repairs", 0) or 0),
        policy_triggered_repairs=int(
            repair_report.get("policy_triggered_repairs", 0) or 0
        ),
        policy_suppressed_repairs=int(
            repair_report.get("policy_suppressed_repairs", 0) or 0
        ),
        natural_repetition_suppressed=int(
            repair_report.get("natural_repetition_suppressed", 0) or 0
        ),
        shadow_disagreements=int(repair_report.get("shadow_disagreements", 0) or 0),
        equivalent_retry_candidates=int(
            repair_report.get("equivalent_retry_candidates", 0) or 0
        ),
        no_op_retry_attempts=int(repair_report.get("no_op_retry_attempts", 0) or 0),
        material_retry_candidates=int(
            repair_report.get("material_retry_candidates", 0) or 0
        ),
    )
