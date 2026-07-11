from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

from app.core.config import AppConfig
from app.core.experiments import EvaluationControls


@dataclass(frozen=True, slots=True)
class AblationSpec:
    name: str
    description: str
    overrides: dict[str, Any]
    evaluation_controls: EvaluationControls = EvaluationControls()

    def apply(self, config: AppConfig) -> AppConfig:
        valid_fields = {item.name for item in fields(config)}
        unknown = sorted(set(self.overrides) - valid_fields)
        if unknown:
            raise ValueError(f"Ablation {self.name!r} uses unknown AppConfig fields: {unknown}")
        return replace(config, **self.overrides)


ABLATIONS: dict[str, AblationSpec] = {
    "full": AblationSpec("full", "Complete production pipeline.", {}),
    "repair_disabled": AblationSpec(
        "repair_disabled",
        "Disable all optional repair paths while keeping primary decoding unchanged.",
        {
            "confidence_retry": False,
            "realtime_quality_cascade": False,
            "realtime_micro_rescue": False,
        },
    ),
    "slice_repair_disabled": AblationSpec(
        "slice_repair_disabled",
        "Disable localized MicroRescue/slice repair.",
        {"realtime_micro_rescue": False},
    ),
    "language_retry_disabled": AblationSpec(
        "language_retry_disabled",
        "Disable dynamic language-policy retries.",
        {"dynamic_language_policy": False},
    ),
    "boundary_reconciliation_disabled": AblationSpec(
        "boundary_reconciliation_disabled",
        "Disable only deterministic boundary reconciliation after chunk decoding.",
        {},
        EvaluationControls(boundary_reconciliation_enabled=False),
    ),
    "alignment_disabled": AblationSpec(
        "alignment_disabled",
        "Disable WhisperX alignment.",
        {"align_words": False},
    ),
    "diarization_disabled": AblationSpec(
        "diarization_disabled",
        "Disable speaker diarization.",
        {"diarize": False},
    ),
}


def get_ablation(name: str) -> AblationSpec:
    try:
        return ABLATIONS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown ablation {name!r}. Available: {', '.join(sorted(ABLATIONS))}") from exc
