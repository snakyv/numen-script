from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

QUALITY_RUN_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class SampleEvaluationResult:
    sample_id: str
    status: str
    split: str
    language: str
    difficulty: str
    tags: tuple[str, ...]
    duration_seconds: float
    expected_speakers: int | None
    contains_music: bool
    contains_code_switching: bool
    profile: str | None
    model_size: str | None
    device: str | None
    compute_type: str | None
    segmentation_owner: str | None
    repair_used: bool
    metrics: dict[str, Any]
    runtime: dict[str, Any]
    artifacts: dict[str, str]
    hypothesis_text: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tags"] = list(self.tags)
        return payload


@dataclass(frozen=True, slots=True)
class QualityRunReport:
    run_id: str
    created_at_utc: str
    corpus_id: str
    corpus_version: str
    corpus_identity: str
    environment: dict[str, Any]
    configuration: dict[str, Any]
    aggregate: dict[str, Any]
    buckets: dict[str, Any]
    samples: tuple[SampleEvaluationResult, ...]
    schema_version: int = QUALITY_RUN_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "corpus_id": self.corpus_id,
            "corpus_version": self.corpus_version,
            "corpus_identity": self.corpus_identity,
            "environment": self.environment,
            "configuration": self.configuration,
            "aggregate": self.aggregate,
            "buckets": self.buckets,
            "metadata": self.metadata,
            "samples": [sample.to_dict() for sample in self.samples],
        }
