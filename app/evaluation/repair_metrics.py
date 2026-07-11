from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any


@dataclass(frozen=True, slots=True)
class RepairEvaluationSample:
    """Human-evaluable before/after observation for one accepted repair decision."""

    accepted: bool
    reference_has_speech: bool
    predicted_silence: bool
    wer_before: float | None = None
    wer_after: float | None = None
    cer_before: float | None = None
    cer_after: float | None = None
    hallucination_signals_before: int = 0
    hallucination_signals_after: int = 0
    repetition_ratio_before: float = 0.0
    repetition_ratio_after: float = 0.0


@dataclass(frozen=True, slots=True)
class RepairEvaluationMetrics:
    """Quality-versus-cost release metrics for the unified repair engine."""

    evaluated_repairs: int
    accepted_repairs: int
    improved_repairs: int
    harmful_repairs: int
    unchanged_repairs: int
    repair_improvement_rate: float | None
    harmful_repair_rate: float | None
    repair_acceptance_precision: float | None
    mean_wer_delta: float | None
    mean_cer_delta: float | None
    confirmed_silence_precision: float | None
    hallucination_reduction_rate: float | None
    repetition_reduction_rate: float | None
    extra_decode_seconds_per_audio_hour: float
    repair_wall_seconds_per_audio_hour: float
    review_required_rate: float
    budget_exhaustion_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calculate_repair_evaluation_metrics(
    samples: Sequence[RepairEvaluationSample],
    *,
    audio_duration_seconds: float,
    extra_decode_audio_seconds: float,
    repair_wall_seconds: float,
    review_required_count: int = 0,
    budget_exhausted_count: int = 0,
    decision_count: int | None = None,
) -> RepairEvaluationMetrics:
    """Calculate deterministic repair quality and normalized compute metrics.

    A repair is considered improved or harmful only when a reference-backed WER
    or CER pair is available. This deliberately avoids presenting heuristic
    quality scores as objective benchmark truth.
    """

    accepted = [sample for sample in samples if sample.accepted]
    wer_deltas: list[float] = []
    cer_deltas: list[float] = []
    improved = 0
    harmful = 0
    unchanged = 0

    for sample in accepted:
        deltas: list[float] = []
        if sample.wer_before is not None and sample.wer_after is not None:
            delta = float(sample.wer_after) - float(sample.wer_before)
            wer_deltas.append(delta)
            deltas.append(delta)
        if sample.cer_before is not None and sample.cer_after is not None:
            delta = float(sample.cer_after) - float(sample.cer_before)
            cer_deltas.append(delta)
            deltas.append(delta)
        if not deltas:
            continue
        best_signal = min(deltas)
        worst_signal = max(deltas)
        if worst_signal > 1e-9:
            harmful += 1
        elif best_signal < -1e-9:
            improved += 1
        else:
            unchanged += 1

    measurable = improved + harmful + unchanged
    silence_predictions = [
        sample for sample in samples if sample.accepted and sample.predicted_silence
    ]
    correct_silence = sum(1 for sample in silence_predictions if not sample.reference_has_speech)

    hallucination_before = sum(max(0, sample.hallucination_signals_before) for sample in accepted)
    hallucination_after = sum(max(0, sample.hallucination_signals_after) for sample in accepted)
    repetition_before = sum(max(0.0, sample.repetition_ratio_before) for sample in accepted)
    repetition_after = sum(max(0.0, sample.repetition_ratio_after) for sample in accepted)

    total_decisions = max(
        0,
        int(decision_count if decision_count is not None else len(samples)),
    )
    duration_hours = max(0.0, float(audio_duration_seconds)) / 3600.0

    return RepairEvaluationMetrics(
        evaluated_repairs=len(samples),
        accepted_repairs=len(accepted),
        improved_repairs=improved,
        harmful_repairs=harmful,
        unchanged_repairs=unchanged,
        repair_improvement_rate=(improved / measurable if measurable else None),
        harmful_repair_rate=(harmful / measurable if measurable else None),
        repair_acceptance_precision=(improved / (improved + harmful) if improved + harmful else None),
        mean_wer_delta=(fmean(wer_deltas) if wer_deltas else None),
        mean_cer_delta=(fmean(cer_deltas) if cer_deltas else None),
        confirmed_silence_precision=(
            correct_silence / len(silence_predictions) if silence_predictions else None
        ),
        hallucination_reduction_rate=(
            (hallucination_before - hallucination_after) / hallucination_before
            if hallucination_before > 0
            else None
        ),
        repetition_reduction_rate=(
            (repetition_before - repetition_after) / repetition_before
            if repetition_before > 0.0
            else None
        ),
        extra_decode_seconds_per_audio_hour=(
            max(0.0, float(extra_decode_audio_seconds)) / duration_hours
            if duration_hours > 0.0
            else 0.0
        ),
        repair_wall_seconds_per_audio_hour=(
            max(0.0, float(repair_wall_seconds)) / duration_hours
            if duration_hours > 0.0
            else 0.0
        ),
        review_required_rate=(review_required_count / total_decisions if total_decisions else 0.0),
        budget_exhaustion_rate=(budget_exhausted_count / total_decisions if total_decisions else 0.0),
    )
