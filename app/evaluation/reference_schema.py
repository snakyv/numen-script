from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.storage.manifest import write_json

LEGACY_REFERENCE_SCHEMA_VERSION = 1
REFERENCE_SCHEMA_VERSION = 2
REFERENCE_REVIEW_COMPONENTS = frozenset(
    {"text", "segments", "words", "speakers", "silence", "boundaries", "challenges"}
)


def _reject_unknown(payload: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown {context} fields: {unknown}")


def _require_fields(payload: dict[str, Any], required: set[str], context: str) -> None:
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"Missing required {context} fields: {missing}")


def _optional_text(value: Any) -> str | None:
    return None if value is None else str(value)


@dataclass(frozen=True, slots=True)
class ReferenceWord:
    start: float
    end: float
    word: str
    speaker: str | None = None
    word_id: str | None = None

    def to_dict(self, *, schema_version: int = REFERENCE_SCHEMA_VERSION) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "start": self.start,
            "end": self.end,
            "word": self.word,
            "speaker": self.speaker,
        }
        if schema_version == REFERENCE_SCHEMA_VERSION:
            payload["id"] = self.word_id
        return payload


@dataclass(frozen=True, slots=True)
class ReferenceSegment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: tuple[ReferenceWord, ...] = ()
    segment_id: str | None = None

    def to_dict(self, *, schema_version: int = REFERENCE_SCHEMA_VERSION) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "speaker": self.speaker,
            "words": [item.to_dict(schema_version=schema_version) for item in self.words],
        }
        if schema_version == REFERENCE_SCHEMA_VERSION:
            payload["id"] = self.segment_id
        return payload


@dataclass(frozen=True, slots=True)
class ReferenceRegion:
    start: float
    end: float
    label: str = "silence"
    region_id: str | None = None

    def to_dict(self, *, schema_version: int = REFERENCE_SCHEMA_VERSION) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "start": self.start,
            "end": self.end,
            "label": self.label,
        }
        if schema_version == REFERENCE_SCHEMA_VERSION:
            payload["id"] = self.region_id
        return payload


@dataclass(frozen=True, slots=True)
class ChallengeLabel:
    start: float
    end: float
    kind: str
    label_id: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.label_id,
            "start": self.start,
            "end": self.end,
            "kind": self.kind,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class ReferenceProvenance:
    annotation_policy_version: str
    normalization_policy_version: str
    source_revision: str | None = None
    annotation_tool: str | None = None
    annotation_tool_version: str | None = None
    annotation_state: str = "draft"
    annotator_id: str | None = None
    reviewer_id: str | None = None
    adjudicator_id: str | None = None
    reviewed_components: tuple[str, ...] = ()
    annotation_guide_digest: str | None = None
    normalization_policy_digest: str | None = None
    automated_transcript_used: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, strict: bool) -> ReferenceProvenance:
        if strict:
            _require_fields(
                payload,
                {"annotation_policy_version", "normalization_policy_version"},
                "reference provenance",
            )
            _reject_unknown(
                payload,
                {
                    "annotation_policy_version",
                    "normalization_policy_version",
                    "source_revision",
                    "annotation_tool",
                    "annotation_tool_version",
                    "annotation_state",
                    "annotator_id",
                    "reviewer_id",
                    "adjudicator_id",
                    "reviewed_components",
                    "annotation_guide_digest",
                    "normalization_policy_digest",
                    "automated_transcript_used",
                    "metadata",
                },
                "reference provenance",
            )
        return cls(
            annotation_policy_version=str(payload.get("annotation_policy_version", "")),
            normalization_policy_version=str(payload.get("normalization_policy_version", "")),
            source_revision=_optional_text(payload.get("source_revision")),
            annotation_tool=_optional_text(payload.get("annotation_tool")),
            annotation_tool_version=_optional_text(payload.get("annotation_tool_version")),
            annotation_state=str(payload.get("annotation_state", "draft")),
            annotator_id=_optional_text(payload.get("annotator_id")),
            reviewer_id=_optional_text(payload.get("reviewer_id")),
            adjudicator_id=_optional_text(payload.get("adjudicator_id")),
            reviewed_components=tuple(sorted({str(item) for item in payload.get("reviewed_components", [])})),
            annotation_guide_digest=_optional_text(payload.get("annotation_guide_digest")),
            normalization_policy_digest=_optional_text(payload.get("normalization_policy_digest")),
            automated_transcript_used=bool(payload.get("automated_transcript_used", False)),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "annotation_policy_version": self.annotation_policy_version,
            "normalization_policy_version": self.normalization_policy_version,
            "source_revision": self.source_revision,
            "annotation_tool": self.annotation_tool,
            "annotation_tool_version": self.annotation_tool_version,
            "annotation_state": self.annotation_state,
            "annotator_id": self.annotator_id,
            "reviewer_id": self.reviewer_id,
            "adjudicator_id": self.adjudicator_id,
            "reviewed_components": list(self.reviewed_components),
            "annotation_guide_digest": self.annotation_guide_digest,
            "normalization_policy_digest": self.normalization_policy_digest,
            "automated_transcript_used": self.automated_transcript_used,
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkReference:
    text: str
    segments: tuple[ReferenceSegment, ...] = ()
    words: tuple[ReferenceWord, ...] = ()
    silence_regions: tuple[ReferenceRegion, ...] = ()
    boundary_events: tuple[ReferenceRegion, ...] = ()
    speakers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = LEGACY_REFERENCE_SCHEMA_VERSION
    revision: int = 1
    challenge_labels: tuple[ChallengeLabel, ...] = ()
    provenance: ReferenceProvenance | None = None

    @property
    def all_words(self) -> tuple[ReferenceWord, ...]:
        if self.words:
            return self.words
        return tuple(word for segment in self.segments for word in segment.words)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": self.text,
            "segments": [item.to_dict(schema_version=self.schema_version) for item in self.segments],
            "words": [item.to_dict(schema_version=self.schema_version) for item in self.words],
            "silence_regions": [
                item.to_dict(schema_version=self.schema_version) for item in self.silence_regions
            ],
            "boundary_events": [
                item.to_dict(schema_version=self.schema_version) for item in self.boundary_events
            ],
            "speakers": list(self.speakers),
            "metadata": self.metadata,
        }
        if self.schema_version == REFERENCE_SCHEMA_VERSION:
            return {
                "schema_version": self.schema_version,
                "revision": self.revision,
                **payload,
                "challenge_labels": [item.to_dict() for item in self.challenge_labels],
                "provenance": None if self.provenance is None else self.provenance.to_dict(),
            }
        return payload


def _word_from_dict(payload: dict[str, Any], *, strict: bool) -> ReferenceWord:
    if strict:
        _require_fields(payload, {"id", "start", "end", "word"}, "word")
        _reject_unknown(payload, {"id", "start", "end", "word", "text", "speaker"}, "word")
    return ReferenceWord(
        start=float(payload["start"]),
        end=float(payload["end"]),
        word=str(payload.get("word", payload.get("text", ""))).strip(),
        speaker=_optional_text(payload.get("speaker")),
        word_id=_optional_text(payload.get("id")),
    )


def _segment_from_dict(payload: dict[str, Any], *, strict: bool) -> ReferenceSegment:
    if strict:
        _require_fields(payload, {"id", "start", "end", "text", "words"}, "segment")
        _reject_unknown(
            payload,
            {"id", "start", "end", "text", "speaker", "words"},
            "segment",
        )
    raw_words = payload.get("words", [])
    if not isinstance(raw_words, list) or not all(isinstance(item, dict) for item in raw_words):
        raise ValueError("Reference segment field 'words' must be a list of objects.")
    return ReferenceSegment(
        start=float(payload["start"]),
        end=float(payload["end"]),
        text=str(payload.get("text", "")).strip(),
        speaker=_optional_text(payload.get("speaker")),
        words=tuple(_word_from_dict(item, strict=strict) for item in raw_words),
        segment_id=_optional_text(payload.get("id")),
    )


def _region_from_dict(
    payload: dict[str, Any],
    *,
    default_label: str,
    strict: bool,
) -> ReferenceRegion:
    if strict:
        _require_fields(payload, {"id", "start", "end", "label"}, "reference region")
        _reject_unknown(payload, {"id", "start", "end", "label"}, "reference region")
    return ReferenceRegion(
        start=float(payload["start"]),
        end=float(payload["end"]),
        label=str(payload.get("label", default_label)),
        region_id=_optional_text(payload.get("id")),
    )


def _challenge_from_dict(payload: dict[str, Any], *, strict: bool) -> ChallengeLabel:
    if strict:
        _require_fields(payload, {"id", "start", "end", "kind"}, "challenge label")
        _reject_unknown(payload, {"id", "start", "end", "kind", "notes"}, "challenge label")
    return ChallengeLabel(
        start=float(payload["start"]),
        end=float(payload["end"]),
        kind=str(payload["kind"]),
        label_id=_optional_text(payload.get("id")),
        notes=str(payload.get("notes", "")),
    )


def reference_from_dict(payload: dict[str, Any]) -> BenchmarkReference:
    schema_version = int(payload.get("schema_version", LEGACY_REFERENCE_SCHEMA_VERSION))
    if schema_version not in {LEGACY_REFERENCE_SCHEMA_VERSION, REFERENCE_SCHEMA_VERSION}:
        raise ValueError(f"Unsupported reference schema version: {schema_version}.")
    strict = schema_version == REFERENCE_SCHEMA_VERSION
    if strict:
        _require_fields(
            payload,
            {
                "schema_version",
                "revision",
                "text",
                "segments",
                "words",
                "silence_regions",
                "boundary_events",
                "speakers",
                "challenge_labels",
                "provenance",
            },
            "structured reference",
        )
        _reject_unknown(
            payload,
            {
                "schema_version",
                "revision",
                "text",
                "segments",
                "words",
                "silence_regions",
                "boundary_events",
                "speakers",
                "challenge_labels",
                "provenance",
                "metadata",
            },
            "structured reference",
        )
    list_fields = (
        "segments",
        "words",
        "silence_regions",
        "boundary_events",
        "speakers",
        "challenge_labels",
    )
    for name in list_fields:
        if name in payload and not isinstance(payload[name], list):
            raise ValueError(f"Structured reference field {name!r} must be a list.")
    segments = tuple(_segment_from_dict(item, strict=strict) for item in payload.get("segments", []))
    text = str(payload.get("text", "")).strip()
    if not text:
        text = " ".join(item.text for item in segments if item.text).strip()
    provenance_payload = payload.get("provenance")
    if provenance_payload is not None and not isinstance(provenance_payload, dict):
        raise ValueError("Structured reference field 'provenance' must be an object or null.")
    reference = BenchmarkReference(
        text=text,
        segments=segments,
        words=tuple(_word_from_dict(item, strict=strict) for item in payload.get("words", [])),
        silence_regions=tuple(
            _region_from_dict(item, default_label="silence", strict=strict)
            for item in payload.get("silence_regions", [])
        ),
        boundary_events=tuple(
            _region_from_dict(item, default_label="boundary", strict=strict)
            for item in payload.get("boundary_events", [])
        ),
        speakers=tuple(str(item) for item in payload.get("speakers", [])),
        metadata=dict(payload.get("metadata", {})),
        schema_version=schema_version,
        revision=int(payload.get("revision", 1)),
        challenge_labels=tuple(
            _challenge_from_dict(item, strict=strict) for item in payload.get("challenge_labels", [])
        ),
        provenance=(
            None
            if provenance_payload is None
            else ReferenceProvenance.from_dict(provenance_payload, strict=strict)
        ),
    )
    validate_reference_contract(reference)
    return reference


def validate_reference_contract(reference: BenchmarkReference) -> None:
    if reference.revision <= 0:
        raise ValueError("Reference revision must be a positive integer.")
    if not reference.text and not reference.silence_regions:
        raise ValueError("Reference must contain text or explicit silence regions.")
    if reference.schema_version == REFERENCE_SCHEMA_VERSION:
        if reference.provenance is None:
            raise ValueError("Reference schema v2 requires provenance.")
        if not reference.provenance.annotation_policy_version:
            raise ValueError("Reference schema v2 requires annotation_policy_version.")
        if not reference.provenance.normalization_policy_version:
            raise ValueError("Reference schema v2 requires normalization_policy_version.")
        unknown_components = sorted(
            set(reference.provenance.reviewed_components) - REFERENCE_REVIEW_COMPONENTS
        )
        if unknown_components:
            raise ValueError(f"Unknown reviewed reference components: {unknown_components}.")
        if reference.provenance.annotation_state not in {"draft", "reviewed", "frozen"}:
            raise ValueError("Reference annotation_state must be draft, reviewed, or frozen.")
        if reference.provenance.annotation_state in {"reviewed", "frozen"} and (
            not reference.provenance.annotator_id
            or not reference.provenance.reviewer_id
            or reference.provenance.annotator_id == reference.provenance.reviewer_id
        ):
            raise ValueError("Reviewed reference provenance requires distinct annotator and reviewer IDs.")
    identifiers: list[str] = []
    for segment in reference.segments:
        if reference.schema_version == REFERENCE_SCHEMA_VERSION and not segment.segment_id:
            raise ValueError("Every reference v2 segment requires a stable id.")
        if segment.segment_id:
            identifiers.append(f"segment:{segment.segment_id}")
        for word in segment.words:
            if reference.schema_version == REFERENCE_SCHEMA_VERSION and not word.word_id:
                raise ValueError("Every reference v2 word requires a stable id.")
            if word.word_id:
                identifiers.append(f"word:{word.word_id}")
    for word in reference.words:
        if reference.schema_version == REFERENCE_SCHEMA_VERSION and not word.word_id:
            raise ValueError("Every reference v2 word requires a stable id.")
        if word.word_id:
            identifiers.append(f"word:{word.word_id}")
    for region in (*reference.silence_regions, *reference.boundary_events):
        if reference.schema_version == REFERENCE_SCHEMA_VERSION and not region.region_id:
            raise ValueError("Every reference v2 region requires a stable id.")
        if region.region_id:
            identifiers.append(f"region:{region.region_id}")
    for challenge in reference.challenge_labels:
        if reference.schema_version == REFERENCE_SCHEMA_VERSION and not challenge.label_id:
            raise ValueError("Every reference v2 challenge label requires a stable id.")
        if challenge.label_id:
            identifiers.append(f"challenge:{challenge.label_id}")
        if not challenge.kind.strip():
            raise ValueError("Challenge label kind must not be empty.")
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Reference stable identifiers must be unique within their entity type.")


def load_benchmark_reference(
    path: Path | str,
    *,
    expected_schema_version: int | None = None,
) -> BenchmarkReference:
    reference_path = Path(path)
    suffix = reference_path.suffix.lower()
    if suffix == ".txt":
        reference = BenchmarkReference(text=reference_path.read_text(encoding="utf-8").strip())
    elif suffix == ".json":
        payload = json.loads(reference_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Structured reference must be a JSON object.")
        reference = reference_from_dict(payload)
    else:
        raise ValueError(f"Unsupported benchmark reference format: {suffix}")
    if expected_schema_version is not None and reference.schema_version != expected_schema_version:
        raise ValueError(
            f"Reference schema version {reference.schema_version} does not match expected "
            f"version {expected_schema_version}."
        )
    return reference


def save_benchmark_reference(path: Path | str, reference: BenchmarkReference) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, reference.to_dict())
    return destination


__all__ = [
    "BenchmarkReference",
    "ChallengeLabel",
    "LEGACY_REFERENCE_SCHEMA_VERSION",
    "REFERENCE_SCHEMA_VERSION",
    "REFERENCE_REVIEW_COMPONENTS",
    "ReferenceProvenance",
    "ReferenceRegion",
    "ReferenceSegment",
    "ReferenceWord",
    "load_benchmark_reference",
    "reference_from_dict",
    "save_benchmark_reference",
    "validate_reference_contract",
]
