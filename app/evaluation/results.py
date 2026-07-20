from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

QUALITY_RUN_SCHEMA_VERSION = 3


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
    transcription_identity: str | None = None
    evaluation_identity: str | None = None
    reference_sha256: str | None = None
    source_group_id: str | None = None
    plan_hash: str | None = None
    reused: bool = False
    artifact_integrity: tuple[dict[str, Any], ...] = ()
    strata: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SampleEvaluationResult:
        return cls(
            sample_id=str(payload["sample_id"]),
            status=str(payload["status"]),
            split=str(payload.get("split", "")),
            language=str(payload.get("language", "auto")),
            difficulty=str(payload.get("difficulty", "medium")),
            tags=tuple(str(item) for item in payload.get("tags", [])),
            duration_seconds=float(payload.get("duration_seconds", 0.0)),
            expected_speakers=(
                None if payload.get("expected_speakers") is None else int(payload["expected_speakers"])
            ),
            contains_music=bool(payload.get("contains_music", False)),
            contains_code_switching=bool(payload.get("contains_code_switching", False)),
            profile=(None if payload.get("profile") is None else str(payload["profile"])),
            model_size=(None if payload.get("model_size") is None else str(payload["model_size"])),
            device=None if payload.get("device") is None else str(payload["device"]),
            compute_type=(None if payload.get("compute_type") is None else str(payload["compute_type"])),
            segmentation_owner=(
                None if payload.get("segmentation_owner") is None else str(payload["segmentation_owner"])
            ),
            repair_used=bool(payload.get("repair_used", False)),
            metrics=dict(payload.get("metrics", {})),
            runtime=dict(payload.get("runtime", {})),
            artifacts={str(key): str(value) for key, value in payload.get("artifacts", {}).items()},
            hypothesis_text=str(payload.get("hypothesis_text", "")),
            error=None if payload.get("error") is None else str(payload["error"]),
            transcription_identity=(
                None
                if payload.get("transcription_identity") is None
                else str(payload["transcription_identity"])
            ),
            evaluation_identity=(
                None if payload.get("evaluation_identity") is None else str(payload["evaluation_identity"])
            ),
            reference_sha256=(
                None if payload.get("reference_sha256") is None else str(payload["reference_sha256"])
            ),
            source_group_id=(
                None if payload.get("source_group_id") is None else str(payload["source_group_id"])
            ),
            plan_hash=(None if payload.get("plan_hash") is None else str(payload["plan_hash"])),
            reused=bool(payload.get("reused", False)),
            artifact_integrity=tuple(dict(item) for item in payload.get("artifact_integrity", [])),
            strata={
                str(key): tuple(str(item) for item in value)
                for key, value in dict(payload.get("strata", {})).items()
                if isinstance(value, list | tuple)
            },
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tags"] = list(self.tags)
        payload["artifact_integrity"] = [dict(item) for item in self.artifact_integrity]
        payload["strata"] = {key: list(value) for key, value in sorted(self.strata.items())}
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
    evaluation_policy_identity: str | None = None
    source_identity: str | None = None
    dependency_identity: str | None = None
    model_identity: str | None = None
    qualification: dict[str, Any] = field(default_factory=dict)
    metric_availability: dict[str, Any] = field(default_factory=dict)
    artifact_manifest_sha256: str | None = None
    corpus_revision: str | None = None
    normalization_policy_digest: str | None = None
    annotation_guide_digest: str | None = None
    data_governance_digest: str | None = None
    repeat_index: int = 1
    repeat_count: int = 1
    random_seed: int | None = None
    performance_mode: str = "unspecified"
    hardware_label: str | None = None
    uncertainty: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "corpus_id": self.corpus_id,
            "corpus_version": self.corpus_version,
            "corpus_identity": self.corpus_identity,
            "evaluation_policy_identity": self.evaluation_policy_identity,
            "source_identity": self.source_identity,
            "dependency_identity": self.dependency_identity,
            "model_identity": self.model_identity,
            "environment": self.environment,
            "configuration": self.configuration,
            "aggregate": self.aggregate,
            "metric_availability": self.metric_availability,
            "qualification": self.qualification,
            "buckets": self.buckets,
            "metadata": self.metadata,
            "artifact_manifest_sha256": self.artifact_manifest_sha256,
            "corpus_revision": self.corpus_revision,
            "normalization_policy_digest": self.normalization_policy_digest,
            "annotation_guide_digest": self.annotation_guide_digest,
            "data_governance_digest": self.data_governance_digest,
            "repeat_index": self.repeat_index,
            "repeat_count": self.repeat_count,
            "random_seed": self.random_seed,
            "performance_mode": self.performance_mode,
            "hardware_label": self.hardware_label,
            "uncertainty": self.uncertainty,
            "samples": [sample.to_dict() for sample in self.samples],
        }
