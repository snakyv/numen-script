from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.evaluation.identity import (
    CorpusRevisionV2,
    content_addressed_root,
    normalize_relative_path,
    semantic_identity,
    sha256_file,
)
from app.storage.manifest import now_utc_iso, write_json

LEGACY_CORPUS_SCHEMA_VERSION = 1
CORPUS_SCHEMA_VERSION = 2
SUPPORTED_CORPUS_SCHEMA_VERSIONS = frozenset({LEGACY_CORPUS_SCHEMA_VERSION, CORPUS_SCHEMA_VERSION})


class CorpusSplit(StrEnum):
    CALIBRATION = "calibration"
    VALIDATION = "validation"
    TEST = "test"


class SampleDifficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXTREME = "extreme"


class CorpusState(StrEnum):
    DRAFT = "draft"
    FROZEN = "frozen"


class AnnotationState(StrEnum):
    DRAFT = "draft"
    REVIEWED = "reviewed"
    FROZEN = "frozen"


def _reject_unknown(payload: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown {context} fields: {unknown}")


def _require_fields(payload: dict[str, Any], required: set[str], context: str) -> None:
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"Missing required {context} fields: {missing}")


@dataclass(frozen=True, slots=True)
class AnnotationRecord:
    state: AnnotationState = AnnotationState.DRAFT
    annotator_id: str | None = None
    reviewer_id: str | None = None
    adjudicator_id: str | None = None
    secondary_annotator_id: str | None = None
    annotated_at_utc: str | None = None
    reviewed_at_utc: str | None = None
    frozen_at_utc: str | None = None
    tool_name: str | None = None
    tool_version: str | None = None
    policy_version: str = ""
    agreement_score: float | None = None
    adjudication_required: bool = False
    adjudication_complete: bool = False
    notes: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, strict: bool = True) -> AnnotationRecord:
        if strict:
            _reject_unknown(
                payload,
                {
                    "state",
                    "annotator_id",
                    "reviewer_id",
                    "adjudicator_id",
                    "secondary_annotator_id",
                    "annotated_at_utc",
                    "reviewed_at_utc",
                    "frozen_at_utc",
                    "tool_name",
                    "tool_version",
                    "policy_version",
                    "agreement_score",
                    "adjudication_required",
                    "adjudication_complete",
                    "notes",
                },
                "annotation",
            )
        return cls(
            state=AnnotationState(str(payload.get("state", AnnotationState.DRAFT.value))),
            annotator_id=_optional_string(payload.get("annotator_id")),
            reviewer_id=_optional_string(payload.get("reviewer_id")),
            adjudicator_id=_optional_string(payload.get("adjudicator_id")),
            secondary_annotator_id=_optional_string(payload.get("secondary_annotator_id")),
            annotated_at_utc=_optional_string(payload.get("annotated_at_utc")),
            reviewed_at_utc=_optional_string(payload.get("reviewed_at_utc")),
            frozen_at_utc=_optional_string(payload.get("frozen_at_utc")),
            tool_name=_optional_string(payload.get("tool_name")),
            tool_version=_optional_string(payload.get("tool_version")),
            policy_version=str(payload.get("policy_version", "")),
            agreement_score=(
                None if payload.get("agreement_score") is None else float(payload["agreement_score"])
            ),
            adjudication_required=bool(payload.get("adjudication_required", False)),
            adjudication_complete=bool(payload.get("adjudication_complete", False)),
            notes=str(payload.get("notes", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "annotator_id": self.annotator_id,
            "reviewer_id": self.reviewer_id,
            "adjudicator_id": self.adjudicator_id,
            "secondary_annotator_id": self.secondary_annotator_id,
            "annotated_at_utc": self.annotated_at_utc,
            "reviewed_at_utc": self.reviewed_at_utc,
            "frozen_at_utc": self.frozen_at_utc,
            "tool_name": self.tool_name,
            "tool_version": self.tool_version,
            "policy_version": self.policy_version,
            "agreement_score": self.agreement_score,
            "adjudication_required": self.adjudication_required,
            "adjudication_complete": self.adjudication_complete,
            "notes": self.notes,
        }

    def semantic_dict(self) -> dict[str, Any]:
        """Exclude wall-clock timestamps while retaining review provenance."""

        return {
            "state": self.state.value,
            "annotator_id": self.annotator_id,
            "reviewer_id": self.reviewer_id,
            "adjudicator_id": self.adjudicator_id,
            "secondary_annotator_id": self.secondary_annotator_id,
            "tool_name": self.tool_name,
            "tool_version": self.tool_version,
            "policy_version": self.policy_version,
            "agreement_score": self.agreement_score,
            "adjudication_required": self.adjudication_required,
            "adjudication_complete": self.adjudication_complete,
            "notes": self.notes,
        }


def _optional_string(value: Any) -> str | None:
    return None if value is None else str(value)


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    sample_id: str
    audio_path: str
    reference_path: str
    audio_sha256: str
    language: str
    duration_seconds: float
    split: CorpusSplit
    tags: tuple[str, ...] = ()
    expected_speakers: int | None = None
    contains_music: bool = False
    contains_code_switching: bool = False
    difficulty: SampleDifficulty = SampleDifficulty.MEDIUM
    metadata: dict[str, Any] = field(default_factory=dict)
    reference_sha256: str | None = None
    reference_schema_version: int | None = None
    source_group_id: str | None = None
    speaker_group_ids: tuple[str, ...] = ()
    annotation: AnnotationRecord | None = None
    audio_size_bytes: int | None = None
    reference_size_bytes: int | None = None
    license_record_id: str | None = None
    consent_record_id: str | None = None

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        schema_version: int = LEGACY_CORPUS_SCHEMA_VERSION,
    ) -> BenchmarkSample:
        if schema_version == CORPUS_SCHEMA_VERSION:
            _require_fields(
                payload,
                {
                    "sample_id",
                    "audio_path",
                    "reference_path",
                    "audio_sha256",
                    "reference_sha256",
                    "reference_schema_version",
                    "language",
                    "duration_seconds",
                    "split",
                    "source_group_id",
                    "speaker_group_ids",
                    "annotation",
                },
                "corpus sample",
            )
            _reject_unknown(
                payload,
                {
                    "sample_id",
                    "audio_path",
                    "reference_path",
                    "audio_sha256",
                    "reference_sha256",
                    "reference_schema_version",
                    "language",
                    "duration_seconds",
                    "split",
                    "source_group_id",
                    "speaker_group_ids",
                    "tags",
                    "expected_speakers",
                    "contains_music",
                    "contains_code_switching",
                    "difficulty",
                    "annotation",
                    "audio_size_bytes",
                    "reference_size_bytes",
                    "license_record_id",
                    "consent_record_id",
                    "metadata",
                },
                "corpus sample",
            )
        annotation_payload = payload.get("annotation")
        if annotation_payload is not None and not isinstance(annotation_payload, dict):
            raise ValueError("Corpus sample field 'annotation' must be an object or null.")
        if schema_version == CORPUS_SCHEMA_VERSION and annotation_payload is None:
            raise ValueError("Corpus schema v2 requires an annotation object for every sample.")
        return cls(
            sample_id=str(payload["sample_id"]),
            audio_path=str(payload["audio_path"]),
            reference_path=str(payload["reference_path"]),
            audio_sha256=str(payload["audio_sha256"]).lower(),
            language=str(payload.get("language", "auto")),
            duration_seconds=float(payload["duration_seconds"]),
            split=CorpusSplit(str(payload["split"])),
            tags=tuple(sorted({str(item) for item in payload.get("tags", [])})),
            expected_speakers=(
                None if payload.get("expected_speakers") is None else int(payload["expected_speakers"])
            ),
            contains_music=bool(payload.get("contains_music", False)),
            contains_code_switching=bool(payload.get("contains_code_switching", False)),
            difficulty=SampleDifficulty(str(payload.get("difficulty", SampleDifficulty.MEDIUM.value))),
            metadata=dict(payload.get("metadata", {})),
            reference_sha256=(
                None if payload.get("reference_sha256") is None else str(payload["reference_sha256"]).lower()
            ),
            reference_schema_version=(
                None
                if payload.get("reference_schema_version") is None
                else int(payload["reference_schema_version"])
            ),
            source_group_id=_optional_string(payload.get("source_group_id")),
            speaker_group_ids=tuple(sorted({str(item) for item in payload.get("speaker_group_ids", [])})),
            annotation=(
                None
                if annotation_payload is None
                else AnnotationRecord.from_dict(
                    annotation_payload,
                    strict=schema_version == CORPUS_SCHEMA_VERSION,
                )
            ),
            audio_size_bytes=(
                None if payload.get("audio_size_bytes") is None else int(payload["audio_size_bytes"])
            ),
            reference_size_bytes=(
                None if payload.get("reference_size_bytes") is None else int(payload["reference_size_bytes"])
            ),
            license_record_id=_optional_string(payload.get("license_record_id")),
            consent_record_id=_optional_string(payload.get("consent_record_id")),
        )

    def to_dict(self, *, schema_version: int | None = None) -> dict[str, Any]:
        version = schema_version or (
            CORPUS_SCHEMA_VERSION if self.reference_sha256 is not None else LEGACY_CORPUS_SCHEMA_VERSION
        )
        payload: dict[str, Any] = {
            "sample_id": self.sample_id,
            "audio_path": self.audio_path,
            "reference_path": self.reference_path,
            "audio_sha256": self.audio_sha256,
            "language": self.language,
            "duration_seconds": self.duration_seconds,
            "split": self.split.value,
            "tags": list(self.tags),
            "expected_speakers": self.expected_speakers,
            "contains_music": self.contains_music,
            "contains_code_switching": self.contains_code_switching,
            "difficulty": self.difficulty.value,
            "metadata": self.metadata,
        }
        if version == CORPUS_SCHEMA_VERSION:
            payload.update(
                {
                    "reference_sha256": self.reference_sha256,
                    "reference_schema_version": self.reference_schema_version,
                    "source_group_id": self.source_group_id,
                    "speaker_group_ids": list(self.speaker_group_ids),
                    "annotation": None if self.annotation is None else self.annotation.to_dict(),
                    "audio_size_bytes": self.audio_size_bytes,
                    "reference_size_bytes": self.reference_size_bytes,
                    "license_record_id": self.license_record_id,
                    "consent_record_id": self.consent_record_id,
                }
            )
        return payload

    def semantic_dict(
        self,
        *,
        schema_version: int,
        actual_audio_sha256: str | None = None,
        actual_reference_sha256: str | None = None,
    ) -> dict[str, Any]:
        if schema_version == LEGACY_CORPUS_SCHEMA_VERSION:
            return self.to_dict(schema_version=schema_version)
        return {
            "sample_id": self.sample_id,
            "audio_path": normalize_relative_path(self.audio_path),
            "reference_path": normalize_relative_path(self.reference_path),
            "audio_sha256": actual_audio_sha256 or self.audio_sha256,
            "reference_sha256": actual_reference_sha256 or self.reference_sha256,
            "reference_schema_version": self.reference_schema_version,
            "language": self.language,
            "duration_seconds": self.duration_seconds,
            "split": self.split.value,
            "source_group_id": self.source_group_id,
            "speaker_group_ids": list(self.speaker_group_ids),
            "tags": list(self.tags),
            "expected_speakers": self.expected_speakers,
            "contains_music": self.contains_music,
            "contains_code_switching": self.contains_code_switching,
            "difficulty": self.difficulty.value,
            "annotation": None if self.annotation is None else self.annotation.semantic_dict(),
            "audio_size_bytes": self.audio_size_bytes,
            "reference_size_bytes": self.reference_size_bytes,
            "license_record_id": self.license_record_id,
            "consent_record_id": self.consent_record_id,
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class CorpusManifest:
    corpus_id: str
    corpus_version: str
    samples: tuple[BenchmarkSample, ...]
    # Direct construction remains legacy-compatible. New builders explicitly emit v2.
    schema_version: int = LEGACY_CORPUS_SCHEMA_VERSION
    created_at_utc: str = field(default_factory=now_utc_iso)
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    annotation_policy_version: str = ""
    normalization_policy_version: str = ""
    state: CorpusState = CorpusState.DRAFT
    tier1_languages: tuple[str, ...] = ()
    corpus_revision: str = ""
    frozen_at_utc: str | None = None
    annotation_guide_path: str | None = None
    annotation_guide_digest: str | None = None
    normalization_policy_path: str | None = None
    normalization_policy_digest: str | None = None
    data_governance_path: str | None = None
    data_governance_digest: str | None = None
    _manifest_path: str | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CorpusManifest:
        schema_version = int(payload.get("schema_version", 0))
        if schema_version not in SUPPORTED_CORPUS_SCHEMA_VERSIONS:
            supported = ", ".join(str(item) for item in sorted(SUPPORTED_CORPUS_SCHEMA_VERSIONS))
            raise ValueError(f"Unsupported corpus schema version: {schema_version}; supported: {supported}.")
        if schema_version == CORPUS_SCHEMA_VERSION:
            _require_fields(
                payload,
                {
                    "schema_version",
                    "corpus_id",
                    "corpus_version",
                    "annotation_policy_version",
                    "normalization_policy_version",
                    "state",
                    "samples",
                },
                "corpus manifest",
            )
            _reject_unknown(
                payload,
                {
                    "schema_version",
                    "corpus_id",
                    "corpus_version",
                    "created_at_utc",
                    "description",
                    "metadata",
                    "annotation_policy_version",
                    "normalization_policy_version",
                    "state",
                    "tier1_languages",
                    "corpus_revision",
                    "frozen_at_utc",
                    "annotation_guide_path",
                    "annotation_guide_digest",
                    "normalization_policy_path",
                    "normalization_policy_digest",
                    "data_governance_path",
                    "data_governance_digest",
                    "samples",
                },
                "corpus manifest",
            )
        raw_samples = payload.get("samples", [])
        if not isinstance(raw_samples, list):
            raise ValueError("Corpus manifest field 'samples' must be a list.")
        if not all(isinstance(item, dict) for item in raw_samples):
            raise ValueError("Every corpus sample must be a JSON object.")
        return cls(
            corpus_id=str(payload["corpus_id"]),
            corpus_version=str(payload["corpus_version"]),
            samples=tuple(
                BenchmarkSample.from_dict(item, schema_version=schema_version) for item in raw_samples
            ),
            schema_version=schema_version,
            created_at_utc=str(payload.get("created_at_utc") or now_utc_iso()),
            description=str(payload.get("description", "")),
            metadata=dict(payload.get("metadata", {})),
            annotation_policy_version=str(payload.get("annotation_policy_version", "")),
            normalization_policy_version=str(payload.get("normalization_policy_version", "")),
            state=CorpusState(str(payload.get("state", CorpusState.DRAFT.value))),
            tier1_languages=tuple(sorted({str(item) for item in payload.get("tier1_languages", [])})),
            corpus_revision=str(payload.get("corpus_revision", "")),
            frozen_at_utc=_optional_string(payload.get("frozen_at_utc")),
            annotation_guide_path=_optional_string(payload.get("annotation_guide_path")),
            annotation_guide_digest=_optional_string(payload.get("annotation_guide_digest")),
            normalization_policy_path=_optional_string(payload.get("normalization_policy_path")),
            normalization_policy_digest=_optional_string(payload.get("normalization_policy_digest")),
            data_governance_path=_optional_string(payload.get("data_governance_path")),
            data_governance_digest=_optional_string(payload.get("data_governance_digest")),
        )

    @property
    def is_legacy(self) -> bool:
        return self.schema_version == LEGACY_CORPUS_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "corpus_version": self.corpus_version,
            "created_at_utc": self.created_at_utc,
            "description": self.description,
            "metadata": self.metadata,
            "samples": [sample.to_dict(schema_version=self.schema_version) for sample in self.samples],
        }
        if self.schema_version == CORPUS_SCHEMA_VERSION:
            payload.update(
                {
                    "annotation_policy_version": self.annotation_policy_version,
                    "normalization_policy_version": self.normalization_policy_version,
                    "state": self.state.value,
                    "tier1_languages": list(self.tier1_languages),
                    "corpus_revision": self.corpus_revision,
                    "frozen_at_utc": self.frozen_at_utc,
                    "annotation_guide_path": self.annotation_guide_path,
                    "annotation_guide_digest": self.annotation_guide_digest,
                    "normalization_policy_path": self.normalization_policy_path,
                    "normalization_policy_digest": self.normalization_policy_digest,
                    "data_governance_path": self.data_governance_path,
                    "data_governance_digest": self.data_governance_digest,
                }
            )
        return payload

    def _semantic_payload(self, *, use_actual_files: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if self.schema_version == LEGACY_CORPUS_SCHEMA_VERSION:
            return (
                {
                    "schema_version": self.schema_version,
                    "corpus_id": self.corpus_id,
                    "corpus_version": self.corpus_version,
                    "metadata": self.metadata,
                    "samples": [
                        sample.semantic_dict(schema_version=self.schema_version)
                        for sample in sorted(self.samples, key=lambda item: item.sample_id)
                    ],
                },
                [],
            )
        root = None
        if use_actual_files and self._manifest_path:
            root = Path(self._manifest_path).expanduser().resolve().parent
        samples: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []
        for sample in sorted(self.samples, key=lambda item: item.sample_id):
            actual_audio: str | None = None
            actual_reference: str | None = None
            actual_audio_size = sample.audio_size_bytes
            actual_reference_size = sample.reference_size_bytes
            if root is not None:
                audio = (root / normalize_relative_path(sample.audio_path)).resolve()
                reference = (root / normalize_relative_path(sample.reference_path)).resolve()
                if audio.is_file():
                    actual_audio = sha256_file(audio)
                    # A draft may intentionally omit byte-size declarations. Do not
                    # silently add undeclared semantics to its computed identity: a
                    # frozen/release corpus is required to declare these sizes and is
                    # validated separately. When a size is declared, use the observed
                    # value so a mismatch changes the computed root as well as raising
                    # a validation error.
                    if sample.audio_size_bytes is not None:
                        actual_audio_size = audio.stat().st_size
                if reference.is_file():
                    actual_reference = sha256_file(reference)
                    if sample.reference_size_bytes is not None:
                        actual_reference_size = reference.stat().st_size
            semantic_sample = sample.semantic_dict(
                schema_version=self.schema_version,
                actual_audio_sha256=actual_audio,
                actual_reference_sha256=actual_reference,
            )
            semantic_sample["audio_size_bytes"] = actual_audio_size
            semantic_sample["reference_size_bytes"] = actual_reference_size
            samples.append(semantic_sample)
            records.extend(
                (
                    {
                        "path": normalize_relative_path(sample.audio_path),
                        "size_bytes": actual_audio_size,
                        "sha256": actual_audio or sample.audio_sha256,
                        "kind": "audio",
                    },
                    {
                        "path": normalize_relative_path(sample.reference_path),
                        "size_bytes": actual_reference_size,
                        "sha256": actual_reference or sample.reference_sha256,
                        "kind": "reference",
                    },
                )
            )
        support_fields = (
            (
                "annotation_guide",
                self.annotation_guide_path,
                self.annotation_guide_digest,
            ),
            (
                "normalization_policy",
                self.normalization_policy_path,
                self.normalization_policy_digest,
            ),
            (
                "data_governance",
                self.data_governance_path,
                self.data_governance_digest,
            ),
        )
        for kind, raw_path, declared_digest in support_fields:
            if raw_path is None or declared_digest is None:
                continue
            path = normalize_relative_path(raw_path)
            digest = declared_digest
            if root is not None:
                resolved = (root / path).resolve()
                if resolved.is_file():
                    digest = sha256_file(resolved)
            # Supporting-artifact sizes are not fields in corpus schema v2. Keep
            # their identity record size-less so declared and observed roots differ
            # only when bytes (the SHA-256) differ, not merely because the file is
            # available on disk.
            records.append({"path": path, "size_bytes": None, "sha256": digest, "kind": kind})
        payload = {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "corpus_version": self.corpus_version,
            "description": self.description,
            "annotation_policy_version": self.annotation_policy_version,
            "normalization_policy_version": self.normalization_policy_version,
            "state": self.state.value,
            "tier1_languages": list(self.tier1_languages),
            "corpus_revision": self.corpus_revision,
            "frozen_at_utc": self.frozen_at_utc,
            "annotation_guide_path": self.annotation_guide_path,
            "normalization_policy_path": self.normalization_policy_path,
            "data_governance_path": self.data_governance_path,
            "metadata": self.metadata,
            "samples": samples,
        }
        return payload, records

    @property
    def declared_identity(self) -> str:
        payload, records = self._semantic_payload(use_actual_files=False)
        if self.is_legacy:
            return semantic_identity(payload)
        return content_addressed_root(payload, records)

    @property
    def identity(self) -> str:
        """Content-aware for v2 manifests loaded from disk; semantic for legacy data."""

        payload, records = self._semantic_payload(use_actual_files=True)
        if self.is_legacy:
            return semantic_identity(payload)
        return content_addressed_root(payload, records)

    @property
    def revision_record(self) -> CorpusRevisionV2:
        payload, _ = self._semantic_payload(use_actual_files=False)
        return CorpusRevisionV2(
            corpus_id=self.corpus_id,
            revision=self.corpus_revision,
            manifest_sha256=semantic_identity(payload),
            root_sha256=self.identity,
            normalization_digest=self.normalization_policy_digest,
            annotation_guide_digest=self.annotation_guide_digest,
            data_governance_digest=self.data_governance_digest,
            frozen_at_utc=self.frozen_at_utc,
        )


def load_corpus_manifest(path: Path | str) -> CorpusManifest:
    manifest_path = Path(path).expanduser().resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Corpus manifest root must be a JSON object.")
    manifest = CorpusManifest.from_dict(payload)
    object.__setattr__(manifest, "_manifest_path", str(manifest_path))
    return manifest


def save_corpus_manifest(path: Path | str, manifest: CorpusManifest) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, manifest.to_dict())
    object.__setattr__(manifest, "_manifest_path", str(destination))
    return destination


__all__ = [
    "AnnotationRecord",
    "AnnotationState",
    "BenchmarkSample",
    "CORPUS_SCHEMA_VERSION",
    "CorpusManifest",
    "CorpusSplit",
    "CorpusState",
    "LEGACY_CORPUS_SCHEMA_VERSION",
    "SampleDifficulty",
    "load_corpus_manifest",
    "save_corpus_manifest",
    "sha256_file",
]
