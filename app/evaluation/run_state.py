from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.evaluation.artifacts import ArtifactIntegrityRecord, EvaluationArtifactStore
from app.storage.manifest import now_utc_iso, read_json, write_json

RUN_STATE_SCHEMA_VERSION = 1


class SampleRunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INVALIDATED = "invalidated"


@dataclass(frozen=True, slots=True)
class SampleRunState:
    sample_id: str
    status: SampleRunStatus
    transcription_identity: str
    evaluation_identity: str
    attempts: int = 0
    updated_at_utc: str = field(default_factory=now_utc_iso)
    error: str | None = None
    artifacts: tuple[ArtifactIntegrityRecord, ...] = ()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SampleRunState:
        return cls(
            sample_id=str(payload["sample_id"]),
            status=SampleRunStatus(str(payload["status"])),
            transcription_identity=str(payload["transcription_identity"]),
            evaluation_identity=str(payload["evaluation_identity"]),
            attempts=int(payload.get("attempts", 0)),
            updated_at_utc=str(payload.get("updated_at_utc") or now_utc_iso()),
            error=None if payload.get("error") is None else str(payload["error"]),
            artifacts=tuple(
                ArtifactIntegrityRecord.from_dict(dict(item)) for item in payload.get("artifacts", [])
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "status": self.status.value,
            "transcription_identity": self.transcription_identity,
            "evaluation_identity": self.evaluation_identity,
            "attempts": self.attempts,
            "updated_at_utc": self.updated_at_utc,
            "error": self.error,
            "artifacts": [item.to_dict() for item in self.artifacts],
        }


@dataclass(frozen=True, slots=True)
class QualityRunState:
    run_id: str
    corpus_identity: str
    evaluation_policy_identity: str
    source_identity: str
    configuration_identity: str
    samples: dict[str, SampleRunState]
    schema_version: int = RUN_STATE_SCHEMA_VERSION
    created_at_utc: str = field(default_factory=now_utc_iso)
    updated_at_utc: str = field(default_factory=now_utc_iso)
    resume_count: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> QualityRunState:
        schema_version = int(payload.get("schema_version", 0))
        if schema_version != RUN_STATE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported quality run-state schema: {schema_version}.")
        raw_samples = payload.get("samples", {})
        if not isinstance(raw_samples, dict):
            raise ValueError("Quality run-state samples must be an object.")
        samples = {
            str(sample_id): SampleRunState.from_dict(dict(item)) for sample_id, item in raw_samples.items()
        }
        if any(key != value.sample_id for key, value in samples.items()):
            raise ValueError("Quality run-state sample keys do not match sample_id values.")
        return cls(
            run_id=str(payload["run_id"]),
            corpus_identity=str(payload["corpus_identity"]),
            evaluation_policy_identity=str(payload["evaluation_policy_identity"]),
            source_identity=str(payload["source_identity"]),
            configuration_identity=str(payload["configuration_identity"]),
            samples=samples,
            schema_version=schema_version,
            created_at_utc=str(payload.get("created_at_utc") or now_utc_iso()),
            updated_at_utc=str(payload.get("updated_at_utc") or now_utc_iso()),
            resume_count=int(payload.get("resume_count", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "resume_count": self.resume_count,
            "corpus_identity": self.corpus_identity,
            "evaluation_policy_identity": self.evaluation_policy_identity,
            "source_identity": self.source_identity,
            "configuration_identity": self.configuration_identity,
            "samples": {key: value.to_dict() for key, value in sorted(self.samples.items())},
        }


class QualityRunStateStore:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "run_state.json"
        self.artifacts = EvaluationArtifactStore(self.root)

    def exists(self) -> bool:
        return self.path.is_file()

    def load(self) -> QualityRunState:
        return QualityRunState.from_dict(read_json(self.path))

    def save(self, state: QualityRunState) -> QualityRunState:
        updated = replace(state, updated_at_utc=now_utc_iso())
        write_json(self.path, updated.to_dict())
        return updated

    def create(
        self,
        *,
        run_id: str,
        corpus_identity: str,
        evaluation_policy_identity: str,
        source_identity: str,
        configuration_identity: str,
        samples: dict[str, tuple[str, str]],
    ) -> QualityRunState:
        if self.path.exists():
            raise FileExistsError(f"Quality run state already exists: {self.path}")
        state = QualityRunState(
            run_id=run_id,
            corpus_identity=corpus_identity,
            evaluation_policy_identity=evaluation_policy_identity,
            source_identity=source_identity,
            configuration_identity=configuration_identity,
            samples={
                sample_id: SampleRunState(
                    sample_id=sample_id,
                    status=SampleRunStatus.PENDING,
                    transcription_identity=identities[0],
                    evaluation_identity=identities[1],
                )
                for sample_id, identities in sorted(samples.items())
            },
        )
        return self.save(state)

    def prepare_resume(
        self,
        state: QualityRunState,
        *,
        corpus_identity: str,
        evaluation_policy_identity: str,
        source_identity: str,
        configuration_identity: str,
        samples: dict[str, tuple[str, str]],
    ) -> QualityRunState:
        merged: dict[str, SampleRunState] = {}
        for sample_id, (transcription_identity, evaluation_identity) in sorted(samples.items()):
            previous = state.samples.get(sample_id)
            if previous is None:
                merged[sample_id] = SampleRunState(
                    sample_id=sample_id,
                    status=SampleRunStatus.PENDING,
                    transcription_identity=transcription_identity,
                    evaluation_identity=evaluation_identity,
                )
                continue
            status = previous.status
            error = previous.error
            if previous.transcription_identity != transcription_identity:
                status = SampleRunStatus.INVALIDATED
                error = "Transcription identity changed."
            elif previous.evaluation_identity != evaluation_identity:
                status = SampleRunStatus.INVALIDATED
                error = "Evaluation identity changed."
            elif status is SampleRunStatus.RUNNING:
                status = SampleRunStatus.PENDING
                error = "Previous process stopped while the sample was running."
            merged[sample_id] = replace(
                previous,
                status=status,
                transcription_identity=transcription_identity,
                evaluation_identity=evaluation_identity,
                error=error,
                updated_at_utc=now_utc_iso(),
            )
        resumed = replace(
            state,
            corpus_identity=corpus_identity,
            evaluation_policy_identity=evaluation_policy_identity,
            source_identity=source_identity,
            configuration_identity=configuration_identity,
            samples=merged,
            resume_count=state.resume_count + 1,
        )
        return self.save(resumed)

    def update_sample(
        self,
        state: QualityRunState,
        sample_id: str,
        *,
        status: SampleRunStatus,
        artifacts: tuple[ArtifactIntegrityRecord, ...] | None = None,
        error: str | None = None,
        increment_attempt: bool = False,
    ) -> QualityRunState:
        sample = state.samples[sample_id]
        updated_sample = replace(
            sample,
            status=status,
            artifacts=sample.artifacts if artifacts is None else artifacts,
            error=error,
            attempts=sample.attempts + (1 if increment_attempt else 0),
            updated_at_utc=now_utc_iso(),
        )
        samples = dict(state.samples)
        samples[sample_id] = updated_sample
        return self.save(replace(state, samples=samples))

    def verify_sample(self, sample: SampleRunState) -> tuple[bool, tuple[str, ...]]:
        failures = tuple(item.path for item in sample.artifacts if not self.artifacts.verify(item))
        return not failures, failures

    def quarantine_paths(
        self,
        sample_id: str,
        paths: tuple[str, ...] | list[str],
        *,
        reason: str,
    ) -> tuple[str, ...]:
        timestamp = now_utc_iso().replace(":", "").replace("+", "_")
        destination_root = self.root / "quarantine" / f"{sample_id}_{timestamp}"
        moved: list[str] = []
        for relative in sorted(set(paths)):
            source = (self.root / relative).resolve()
            try:
                source.relative_to(self.root)
            except ValueError:
                continue
            if not source.exists():
                continue
            target = destination_root / source.relative_to(self.root)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            moved.append(relative)
        if moved:
            write_json(
                destination_root / "quarantine.json",
                {
                    "schema_version": 1,
                    "created_at_utc": now_utc_iso(),
                    "sample_id": sample_id,
                    "reason": reason,
                    "paths": moved,
                },
            )
        return tuple(moved)


__all__ = [
    "QualityRunState",
    "QualityRunStateStore",
    "RUN_STATE_SCHEMA_VERSION",
    "SampleRunState",
    "SampleRunStatus",
]
