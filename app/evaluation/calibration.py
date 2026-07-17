from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.storage.manifest import write_json

ALLOWED_CALIBRATION_PARAMETERS = frozenset(
    {
        "low_confidence_threshold",
        "repetition_threshold",
        "minimum_improvement_required",
        "silence_confirmation_threshold",
        "language_uncertainty_threshold",
        "maximum_useful_repair_duration",
        "comparator_acceptance_margin",
    }
)


@dataclass(frozen=True, slots=True)
class CalibrationConstraints:
    max_harmful_repair_rate: float
    max_rtf: float
    max_false_silence_rate: float
    min_short_utterance_recall: float
    wer_weight: float = 1.0
    cer_weight: float = 0.25
    rtf_weight: float = 0.05

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CalibrationConstraints:
        return cls(**{key: float(value) for key, value in payload.items()})


@dataclass(frozen=True, slots=True)
class CalibrationTrial:
    trial_id: str
    split: str
    parameters: dict[str, float]
    metrics: dict[str, float | None]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CalibrationTrial:
        parameters = {str(key): float(value) for key, value in dict(payload["parameters"]).items()}
        unknown = sorted(set(parameters) - ALLOWED_CALIBRATION_PARAMETERS)
        if unknown:
            raise ValueError(f"Calibration trial uses non-allowlisted parameters: {unknown}")
        return cls(
            trial_id=str(payload["trial_id"]),
            split=str(payload.get("split", "")),
            parameters=parameters,
            metrics={
                str(key): (None if value is None else float(value))
                for key, value in dict(payload["metrics"]).items()
            },
        )


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    selected_trial_id: str | None
    selected_parameters: dict[str, float]
    objective: float | None
    rejected_trials: dict[str, tuple[str, ...]]
    eligible_trial_count: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rejected_trials"] = {key: list(value) for key, value in self.rejected_trials.items()}
        return payload


def _metric(trial: CalibrationTrial, key: str) -> float | None:
    value = trial.metrics.get(key)
    return None if value is None else float(value)


def calibrate_trials(
    trials: list[CalibrationTrial],
    constraints: CalibrationConstraints,
) -> CalibrationResult:
    rejected: dict[str, tuple[str, ...]] = {}
    eligible: list[tuple[float, CalibrationTrial]] = []
    for trial in trials:
        reasons: list[str] = []
        if trial.split != "calibration":
            reasons.append("Trial is not from the calibration split.")
        harmful = _metric(trial, "harmful_repair_rate")
        rtf = _metric(trial, "rtf")
        false_silence = _metric(trial, "false_silence_rate")
        short_recall = _metric(trial, "short_utterance_recall")
        wer = _metric(trial, "wer")
        cer = _metric(trial, "cer")
        if wer is None or cer is None or rtf is None:
            reasons.append("WER, CER, and RTF are required.")
        if harmful is None:
            reasons.append("harmful_repair_rate is required for fail-closed calibration.")
        if false_silence is None:
            reasons.append("false_silence_rate is required for fail-closed calibration.")
        if short_recall is None:
            reasons.append("short_utterance_recall is required for fail-closed calibration.")
        if harmful is not None and harmful > constraints.max_harmful_repair_rate:
            reasons.append("harmful_repair_rate exceeds constraint.")
        if rtf is not None and rtf > constraints.max_rtf:
            reasons.append("RTF exceeds constraint.")
        if false_silence is not None and false_silence > constraints.max_false_silence_rate:
            reasons.append("false_silence_rate exceeds constraint.")
        if short_recall is not None and short_recall < constraints.min_short_utterance_recall:
            reasons.append("short_utterance_recall is below constraint.")
        if reasons:
            rejected[trial.trial_id] = tuple(reasons)
            continue
        assert wer is not None and cer is not None and rtf is not None
        objective = constraints.wer_weight * wer + constraints.cer_weight * cer + constraints.rtf_weight * rtf
        eligible.append((objective, trial))

    if not eligible:
        return CalibrationResult(None, {}, None, rejected, 0)
    objective, selected = min(eligible, key=lambda item: (item[0], item[1].trial_id))
    return CalibrationResult(
        selected.trial_id,
        selected.parameters,
        objective,
        rejected,
        len(eligible),
    )


def calibrate_from_file(path: Path | str) -> CalibrationResult:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Calibration input root must be a JSON object.")
    constraints = CalibrationConstraints.from_dict(dict(payload["constraints"]))
    trials = [CalibrationTrial.from_dict(item) for item in payload.get("trials", [])]
    return calibrate_trials(trials, constraints)


def save_calibration(path: Path | str, result: CalibrationResult) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, result.to_dict())
    return destination
