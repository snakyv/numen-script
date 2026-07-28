from __future__ import annotations

import json
import re
import wave
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.evaluation.corpus import BenchmarkReference, load_benchmark_reference
from app.evaluation.identity import normalize_relative_path
from app.evaluation.manifest import (
    CORPUS_SCHEMA_VERSION,
    AnnotationState,
    CorpusManifest,
    CorpusSplit,
    CorpusState,
    sha256_file,
)
from app.evaluation.timing_invariants import (
    TimingInvariantSummary,
    validate_nested_words,
    validate_timing_sequence,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LANGUAGE_RE = re.compile(r"^(auto|[a-z]{2,3}(?:-[A-Z]{2})?)$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


@dataclass(frozen=True, slots=True)
class CorpusValidationIssue:
    severity: str
    code: str
    message: str
    sample_id: str | None = None


@dataclass(frozen=True, slots=True)
class CorpusValidationReport:
    issues: tuple[CorpusValidationIssue, ...]
    sample_count: int
    schema_version: int

    @property
    def errors(self) -> tuple[CorpusValidationIssue, ...]:
        return tuple(item for item in self.issues if item.severity == "error")

    @property
    def warnings(self) -> tuple[CorpusValidationIssue, ...]:
        return tuple(item for item in self.issues if item.severity == "warning")

    @property
    def valid(self) -> bool:
        return not self.errors

    def raise_for_errors(self) -> None:
        if self.valid:
            return
        lines = [
            f"[{item.code}]" + (f" ({item.sample_id})" if item.sample_id else "") + f" {item.message}"
            for item in self.errors
        ]
        raise ValueError("Invalid benchmark corpus:\n" + "\n".join(lines))

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "schema_version": self.schema_version,
            "sample_count": self.sample_count,
            "errors": [asdict(item) for item in self.errors],
            "warnings": [asdict(item) for item in self.warnings],
        }


def _inside(root: Path, path: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _has_symlink_component(root: Path, relative: str) -> bool:
    """Reject final and intermediate links before resolving corpus content."""

    candidate = root
    for component in Path(relative).parts:
        candidate /= component
        if candidate.is_symlink():
            return True
    return False


def _validate_intervals(
    reference: BenchmarkReference,
    duration: float,
    sample_id: str,
) -> list[CorpusValidationIssue]:
    issues: list[CorpusValidationIssue] = []

    summaries: list[TimingInvariantSummary] = [
        validate_timing_sequence(
            reference.segments,
            path="segments",
            duration_seconds=duration + 0.25,
            allow_overlap=True,
        ),
        validate_nested_words(reference.segments),
        validate_timing_sequence(
            reference.words,
            path="words",
            duration_seconds=duration + 0.25,
            allow_overlap=False,
        ),
        validate_timing_sequence(
            reference.silence_regions,
            path="silence_regions",
            duration_seconds=duration + 0.25,
            allow_overlap=False,
        ),
        validate_timing_sequence(
            reference.boundary_events,
            path="boundary_events",
            duration_seconds=duration + 0.25,
            allow_overlap=False,
        ),
        validate_timing_sequence(
            reference.challenge_labels,
            path="challenge_labels",
            duration_seconds=duration + 0.25,
            allow_overlap=True,
        ),
    ]
    segments_by_speaker: dict[str, list[Any]] = defaultdict(list)
    for segment in reference.segments:
        segments_by_speaker[segment.speaker or "__unassigned__"].append(segment)
    summaries.extend(
        validate_timing_sequence(
            segments,
            path=f"speaker_segments.{speaker}",
            duration_seconds=duration + 0.25,
            allow_overlap=False,
        )
        for speaker, segments in sorted(segments_by_speaker.items())
    )
    for summary in summaries:
        for timing_issue in summary.issues:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    f"timing_{timing_issue.code}",
                    f"{timing_issue.path}: {timing_issue.message}",
                    sample_id,
                )
            )
    return issues


def _supporting_artifact_issues(
    root: Path,
    *,
    label: str,
    path_value: str | None,
    digest_value: str | None,
    required: bool = False,
) -> list[CorpusValidationIssue]:
    if path_value is None and digest_value is None:
        if not required:
            return []
        return [
            CorpusValidationIssue(
                "error",
                "missing_supporting_artifact",
                f"Frozen corpus requires {label} with a relative path and SHA-256 digest.",
            )
        ]
    if not path_value or not digest_value:
        return [
            CorpusValidationIssue(
                "error",
                "incomplete_supporting_artifact",
                f"{label} requires both a relative path and SHA-256 digest.",
            )
        ]
    if not _SHA256_RE.fullmatch(digest_value):
        return [
            CorpusValidationIssue(
                "error",
                "invalid_supporting_artifact_digest",
                f"{label} digest must contain 64 lowercase hex characters.",
            )
        ]
    try:
        relative = normalize_relative_path(path_value)
    except ValueError as exc:
        return [CorpusValidationIssue("error", "path_escape", f"{label}: {exc}")]
    candidate = root / relative
    if _has_symlink_component(root, relative):
        return [
            CorpusValidationIssue(
                "error",
                "unsafe_supporting_artifact",
                f"{label} must not be a symbolic link: {relative}",
            )
        ]
    resolved = candidate.resolve()
    if not _inside(root, resolved):
        return [CorpusValidationIssue("error", "path_escape", f"{label} escapes corpus root.")]
    if not resolved.is_file():
        return [
            CorpusValidationIssue(
                "error",
                "missing_supporting_artifact",
                f"{label} does not exist: {relative}",
            )
        ]
    actual = sha256_file(resolved)
    if actual != digest_value:
        return [
            CorpusValidationIssue(
                "error",
                "supporting_artifact_hash_mismatch",
                f"{label} expected {digest_value}, got {actual}.",
            )
        ]
    return []


def _data_governance_issues(
    root: Path,
    manifest: CorpusManifest,
) -> list[CorpusValidationIssue]:
    """Validate the sanitized ledger and every frozen sample-to-record link."""

    if not manifest.data_governance_path or not manifest.data_governance_digest:
        return []
    try:
        relative = normalize_relative_path(manifest.data_governance_path)
    except ValueError:
        return []  # The generic supporting-artifact validator reports this.
    candidate = root / relative
    if _has_symlink_component(root, relative):
        return []
    path = candidate.resolve()
    if not _inside(root, path) or not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return [
            CorpusValidationIssue(
                "error",
                "invalid_data_governance",
                f"Data-governance ledger is not valid JSON: {type(exc).__name__}: {exc}",
            )
        ]
    if not isinstance(payload, dict):
        return [
            CorpusValidationIssue(
                "error",
                "invalid_data_governance",
                "Data-governance ledger root must be a JSON object.",
            )
        ]

    issues: list[CorpusValidationIssue] = []
    if payload.get("schema_version") != 1:
        issues.append(
            CorpusValidationIssue(
                "error",
                "invalid_data_governance_schema",
                "Data-governance ledger must use schema_version=1.",
            )
        )
    ledger_id = payload.get("ledger_id")
    if not isinstance(ledger_id, str) or not _IDENTIFIER_RE.fullmatch(ledger_id):
        issues.append(
            CorpusValidationIssue(
                "error",
                "invalid_data_governance_ledger_id",
                "Data-governance ledger_id is missing or invalid.",
            )
        )
    if payload.get("contains_personal_data") is not False:
        issues.append(
            CorpusValidationIssue(
                "error",
                "unsafe_data_governance_content",
                "The corpus ledger must be sanitized and declare contains_personal_data=false.",
            )
        )
    raw_records = payload.get("records")
    if not isinstance(raw_records, list):
        issues.append(
            CorpusValidationIssue(
                "error",
                "invalid_data_governance_records",
                "Data-governance records must be an array.",
            )
        )
        raw_records = []

    records: dict[str, tuple[str, str]] = {}
    seen_record_ids: set[str] = set()
    allowed_record_fields = {"record_id", "record_type", "status"}
    for index, record in enumerate(raw_records):
        if not isinstance(record, dict):
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "invalid_data_governance_record",
                    f"Data-governance record {index} must be an object.",
                )
            )
            continue
        unknown_fields = sorted(set(record) - allowed_record_fields)
        if unknown_fields:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "unsafe_data_governance_record_fields",
                    f"Data-governance record {index} contains non-sanitized fields: "
                    f"{unknown_fields}.",
                )
            )
        record_id = record.get("record_id")
        record_type = record.get("record_type")
        status = record.get("status")
        if not isinstance(record_id, str) or not _IDENTIFIER_RE.fullmatch(record_id):
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "invalid_data_governance_record_id",
                    f"Data-governance record {index} has an invalid record_id.",
                )
            )
            continue
        if record_id in seen_record_ids:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "duplicate_data_governance_record",
                    f"Data-governance record_id {record_id!r} is duplicated.",
                )
            )
            continue
        seen_record_ids.add(record_id)
        if record_type not in {"license", "consent"}:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "invalid_data_governance_record_type",
                    f"Record {record_id!r} must have record_type license or consent.",
                )
            )
            continue
        if status not in {"active", "approved", "valid"}:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "inactive_data_governance_record",
                    f"Record {record_id!r} is not active/approved/valid.",
                )
            )
            continue
        records[record_id] = (str(record_type), str(status))

    if manifest.state is not CorpusState.FROZEN:
        return issues
    if payload.get("state") not in {"approved", "frozen"}:
        issues.append(
            CorpusValidationIssue(
                "error",
                "data_governance_not_approved",
                "A frozen corpus requires an approved or frozen data-governance ledger.",
            )
        )
    if payload.get("corpus_revision") != manifest.corpus_revision:
        issues.append(
            CorpusValidationIssue(
                "error",
                "data_governance_revision_mismatch",
                "Data-governance corpus_revision does not match the frozen manifest.",
            )
        )
    for sample in manifest.samples:
        for record_type, record_id in (
            ("license", sample.license_record_id),
            ("consent", sample.consent_record_id),
        ):
            if not record_id:
                continue  # Existing sample-field validation reports the omission.
            record = records.get(record_id)
            if record is None:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "missing_data_governance_record",
                        f"Referenced {record_type} record {record_id!r} is absent from the ledger.",
                        sample.sample_id,
                    )
                )
            elif record[0] != record_type:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "data_governance_record_type_mismatch",
                        f"Record {record_id!r} is {record[0]!r}, expected {record_type!r}.",
                        sample.sample_id,
                    )
                )
    return issues


def _probe_duration(path: Path) -> float | None:
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as stream:
                rate = stream.getframerate()
                return stream.getnframes() / rate if rate > 0 else None
        except (wave.Error, OSError):
            return None
    try:
        from app.media.probe import get_media_duration_seconds

        return float(get_media_duration_seconds(path))
    except Exception:
        return None


def _check_identifier(
    value: str | None,
    *,
    name: str,
    sample_id: str | None = None,
) -> CorpusValidationIssue | None:
    if value is None or not _IDENTIFIER_RE.fullmatch(value):
        return CorpusValidationIssue(
            "error",
            "invalid_identifier",
            f"{name} must match {_IDENTIFIER_RE.pattern!r}.",
            sample_id,
        )
    return None


def validate_corpus_manifest(
    manifest: CorpusManifest,
    manifest_path: Path | str,
) -> CorpusValidationReport:
    root = Path(manifest_path).expanduser().resolve().parent
    issues: list[CorpusValidationIssue] = []
    seen_ids: set[str] = set()
    audio_splits: dict[str, set[CorpusSplit]] = {}
    source_splits: dict[str, set[CorpusSplit]] = {}
    speaker_splits: dict[str, set[CorpusSplit]] = {}

    corpus_id_issue = _check_identifier(manifest.corpus_id, name="corpus_id")
    if corpus_id_issue:
        issues.append(corpus_id_issue)
    if not manifest.samples:
        issues.append(CorpusValidationIssue("warning", "empty_corpus", "Corpus contains no samples."))
    if manifest.schema_version < CORPUS_SCHEMA_VERSION:
        issues.append(
            CorpusValidationIssue(
                "warning",
                "legacy_unqualified",
                "Corpus schema v1 is readable only in exploratory mode and cannot qualify a release.",
            )
        )
    else:
        if not manifest.annotation_policy_version:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "missing_annotation_policy",
                    "Corpus v2 requires annotation_policy_version.",
                )
            )
        if not manifest.normalization_policy_version:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "missing_normalization_policy",
                    "Corpus v2 requires normalization_policy_version.",
                )
            )
        if manifest.state is not CorpusState.FROZEN:
            issues.append(
                CorpusValidationIssue(
                    "warning",
                    "corpus_not_frozen",
                    "Draft corpus is valid for authoring but not release-qualified.",
                )
            )
        if manifest.state is CorpusState.FROZEN and not manifest.corpus_revision:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "missing_corpus_revision",
                    "Frozen corpus has no explicit corpus_revision and cannot satisfy PCQ-v1.",
                )
            )
        if manifest.state is CorpusState.FROZEN and not manifest.frozen_at_utc:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "missing_corpus_freeze_time",
                    "Frozen corpus has no frozen_at_utc provenance and cannot satisfy PCQ-v1.",
                )
            )
        for label, path_value, digest_value in (
            (
                "annotation guide",
                manifest.annotation_guide_path,
                manifest.annotation_guide_digest,
            ),
            (
                "normalization policy",
                manifest.normalization_policy_path,
                manifest.normalization_policy_digest,
            ),
            (
                "data-governance ledger",
                manifest.data_governance_path,
                manifest.data_governance_digest,
            ),
        ):
            issues.extend(
                _supporting_artifact_issues(
                    root,
                    label=label,
                    path_value=path_value,
                    digest_value=digest_value,
                    required=manifest.state is CorpusState.FROZEN,
                )
            )
        issues.extend(_data_governance_issues(root, manifest))

    if bool(manifest.metadata.get("scaffolded")):
        issues.append(
            CorpusValidationIssue(
                "warning",
                "scaffolded_corpus",
                "Scaffolded corpus requires human review before qualification.",
            )
        )

    for sample in manifest.samples:
        if sample.sample_id in seen_ids:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "duplicate_sample_id",
                    "Duplicate sample_id.",
                    sample.sample_id,
                )
            )
        seen_ids.add(sample.sample_id)
        identifier_issue = _check_identifier(
            sample.sample_id,
            name="sample_id",
            sample_id=sample.sample_id,
        )
        if identifier_issue:
            issues.append(identifier_issue)

        if not _SHA256_RE.fullmatch(sample.audio_sha256):
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "invalid_audio_sha256",
                    "audio_sha256 must contain 64 lowercase hex characters.",
                    sample.sample_id,
                )
            )
        if not _LANGUAGE_RE.fullmatch(sample.language):
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "invalid_language",
                    f"Unsupported language code: {sample.language}",
                    sample.sample_id,
                )
            )
        if sample.duration_seconds <= 0.0:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "invalid_duration",
                    "duration_seconds must be > 0.",
                    sample.sample_id,
                )
            )
        if sample.expected_speakers is not None and sample.expected_speakers <= 0:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "invalid_speaker_count",
                    "expected_speakers must be > 0.",
                    sample.sample_id,
                )
            )

        if manifest.schema_version == CORPUS_SCHEMA_VERSION:
            if sample.reference_sha256 is None or not _SHA256_RE.fullmatch(sample.reference_sha256):
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "invalid_reference_sha256",
                        "Corpus v2 sample requires a lowercase SHA-256 reference hash.",
                        sample.sample_id,
                    )
                )
            if sample.reference_schema_version != 2:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "invalid_reference_schema",
                        "Corpus v2 sample must declare reference_schema_version=2.",
                        sample.sample_id,
                    )
                )
            source_issue = _check_identifier(
                sample.source_group_id,
                name="source_group_id",
                sample_id=sample.sample_id,
            )
            if source_issue:
                issues.append(source_issue)
            if sample.annotation is None:
                issues.append(
                    CorpusValidationIssue(
                        "warning",
                        "missing_annotation_record",
                        "Sample has no annotation lifecycle record and cannot qualify.",
                        sample.sample_id,
                    )
                )
            else:
                if sample.annotation.policy_version != manifest.annotation_policy_version:
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "annotation_policy_mismatch",
                            "Sample annotation policy does not match the corpus policy.",
                            sample.sample_id,
                        )
                    )
                if sample.annotation.state is AnnotationState.DRAFT:
                    issues.append(
                        CorpusValidationIssue(
                            "warning",
                            "draft_annotation",
                            "Draft annotation cannot qualify a release.",
                            sample.sample_id,
                        )
                    )
                if sample.annotation.secondary_annotator_id and sample.annotation.secondary_annotator_id in {
                    sample.annotation.annotator_id,
                    sample.annotation.reviewer_id,
                }:
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "non_independent_secondary_annotation",
                            "secondary_annotator_id must be independent from annotator/reviewer.",
                            sample.sample_id,
                        )
                    )
                if sample.annotation.agreement_score is not None and not (
                    0.0 <= sample.annotation.agreement_score <= 1.0
                ):
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "invalid_agreement_score",
                            "agreement_score must be between 0 and 1.",
                            sample.sample_id,
                        )
                    )
                if sample.annotation.adjudication_required and (
                    not sample.annotation.adjudication_complete or not sample.annotation.adjudicator_id
                ):
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "incomplete_adjudication",
                            "Required adjudication needs a completed decision and adjudicator_id.",
                            sample.sample_id,
                        )
                    )

        try:
            audio_relative = normalize_relative_path(sample.audio_path)
            reference_relative = normalize_relative_path(sample.reference_path)
        except ValueError as exc:
            issues.append(CorpusValidationIssue("error", "path_escape", str(exc), sample.sample_id))
            continue
        audio_candidate = root / audio_relative
        reference_candidate = root / reference_relative
        if _has_symlink_component(root, audio_relative) or _has_symlink_component(
            root, reference_relative
        ):
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "unsafe_sample_artifact",
                    "Frozen corpus audio/reference files must not be symbolic links.",
                    sample.sample_id,
                )
            )
            continue
        audio_path = audio_candidate.resolve()
        reference_path = reference_candidate.resolve()
        if not _inside(root, audio_path) or not _inside(root, reference_path):
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "path_escape",
                    "Audio/reference path escapes corpus directory.",
                    sample.sample_id,
                )
            )
            continue
        if not audio_path.is_file():
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "missing_audio",
                    f"Audio file does not exist: {sample.audio_path}",
                    sample.sample_id,
                )
            )
        else:
            if sample.audio_size_bytes is not None and sample.audio_size_bytes != audio_path.stat().st_size:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "audio_size_mismatch",
                        f"Expected {sample.audio_size_bytes} bytes, got {audio_path.stat().st_size}.",
                        sample.sample_id,
                    )
                )
            actual_sha = sha256_file(audio_path)
            if actual_sha != sample.audio_sha256:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "audio_hash_mismatch",
                        f"Expected {sample.audio_sha256}, got {actual_sha}.",
                        sample.sample_id,
                    )
                )
            actual_duration = _probe_duration(audio_path)
            if actual_duration is None:
                issues.append(
                    CorpusValidationIssue(
                        "warning",
                        "duration_not_verified",
                        "Could not independently verify media duration.",
                        sample.sample_id,
                    )
                )
            else:
                tolerance = max(0.5, sample.duration_seconds * 0.02)
                if abs(actual_duration - sample.duration_seconds) > tolerance:
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "duration_mismatch",
                            f"Declared duration {sample.duration_seconds:.3f}s differs from measured "
                            f"{actual_duration:.3f}s beyond tolerance {tolerance:.3f}s.",
                            sample.sample_id,
                        )
                    )
        if not reference_path.is_file():
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "missing_reference",
                    f"Reference does not exist: {sample.reference_path}",
                    sample.sample_id,
                )
            )
        else:
            if (
                sample.reference_size_bytes is not None
                and sample.reference_size_bytes != reference_path.stat().st_size
            ):
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "reference_size_mismatch",
                        f"Expected {sample.reference_size_bytes} bytes, got "
                        f"{reference_path.stat().st_size}.",
                        sample.sample_id,
                    )
                )
            if sample.reference_sha256 is not None:
                actual_reference_sha = sha256_file(reference_path)
                if actual_reference_sha != sample.reference_sha256:
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "reference_hash_mismatch",
                            f"Expected {sample.reference_sha256}, got {actual_reference_sha}.",
                            sample.sample_id,
                        )
                    )
            try:
                reference = load_benchmark_reference(
                    reference_path,
                    expected_schema_version=(
                        sample.reference_schema_version
                        if manifest.schema_version == CORPUS_SCHEMA_VERSION
                        else None
                    ),
                )
                issues.extend(_validate_intervals(reference, sample.duration_seconds, sample.sample_id))
                if (sample.expected_speakers or 0) >= 2 and any(
                    not segment.speaker for segment in reference.segments
                ):
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "missing_segment_speaker",
                            "Multi-speaker references require a speaker on every speech segment.",
                            sample.sample_id,
                        )
                    )
                declared_speakers = set(reference.speakers)
                unknown_speakers = sorted(
                    {
                        segment.speaker
                        for segment in reference.segments
                        if segment.speaker and segment.speaker not in declared_speakers
                    }
                )
                if unknown_speakers:
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "undeclared_segment_speaker",
                            f"Segment speakers are absent from reference.speakers: {unknown_speakers}.",
                            sample.sample_id,
                        )
                    )
                if reference.provenance is not None:
                    if reference.provenance.annotation_policy_version != manifest.annotation_policy_version:
                        issues.append(
                            CorpusValidationIssue(
                                "error",
                                "reference_annotation_policy_mismatch",
                                "Reference provenance annotation policy does not match corpus.",
                                sample.sample_id,
                            )
                        )
                    if (
                        reference.provenance.normalization_policy_version
                        != manifest.normalization_policy_version
                    ):
                        issues.append(
                            CorpusValidationIssue(
                                "error",
                                "reference_normalization_policy_mismatch",
                                "Reference provenance normalization policy does not match corpus.",
                                sample.sample_id,
                            )
                        )
                    if (
                        manifest.annotation_guide_digest
                        and reference.provenance.annotation_guide_digest != manifest.annotation_guide_digest
                    ):
                        issues.append(
                            CorpusValidationIssue(
                                "error",
                                "reference_annotation_guide_mismatch",
                                "Reference provenance annotation-guide digest does not match corpus.",
                                sample.sample_id,
                            )
                        )
                    if (
                        manifest.normalization_policy_digest
                        and reference.provenance.normalization_policy_digest
                        != manifest.normalization_policy_digest
                    ):
                        issues.append(
                            CorpusValidationIssue(
                                "error",
                                "reference_normalization_digest_mismatch",
                                "Reference provenance normalization digest does not match corpus.",
                                sample.sample_id,
                            )
                        )
                    if (
                        sample.annotation is not None
                        and sample.annotation.state is AnnotationState.FROZEN
                        and reference.provenance.annotation_state != "frozen"
                    ):
                        issues.append(
                            CorpusValidationIssue(
                                "error",
                                "reference_not_frozen",
                                "A frozen sample requires frozen reference provenance.",
                                sample.sample_id,
                            )
                        )
            except Exception as exc:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "invalid_reference",
                        str(exc),
                        sample.sample_id,
                    )
                )

        audio_splits.setdefault(sample.audio_sha256, set()).add(sample.split)
        if sample.source_group_id:
            source_splits.setdefault(sample.source_group_id, set()).add(sample.split)
        for speaker_group in sample.speaker_group_ids:
            speaker_splits.setdefault(speaker_group, set()).add(sample.split)
        if bool(sample.metadata.get("scaffolded")):
            issues.append(
                CorpusValidationIssue(
                    "warning",
                    "scaffolded_sample",
                    "Scaffolded sample cannot qualify a release.",
                    sample.sample_id,
                )
            )

    for digest, splits in audio_splits.items():
        if len(splits) > 1:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "split_leakage",
                    f"Audio hash {digest[:12]} appears in multiple splits: "
                    f"{sorted(item.value for item in splits)}.",
                )
            )
    for group, splits in source_splits.items():
        if len(splits) > 1:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "source_group_split_leakage",
                    f"Source group {group!r} appears in multiple splits: "
                    f"{sorted(item.value for item in splits)}.",
                )
            )
    for group, splits in speaker_splits.items():
        if len(splits) > 1:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "speaker_group_split_leakage",
                    f"Speaker group {group!r} appears in multiple splits: "
                    f"{sorted(item.value for item in splits)}.",
                )
            )

    if manifest.schema_version == CORPUS_SCHEMA_VERSION:
        try:
            computed_identity = manifest.identity
            declared_identity = manifest.declared_identity
        except (OSError, ValueError) as exc:
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "corpus_identity_unavailable",
                    f"Could not calculate corpus identity: {type(exc).__name__}: {exc}",
                )
            )
        else:
            if computed_identity != declared_identity:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "corpus_identity_mismatch",
                        "Declared corpus content does not match the bytes on disk: "
                        f"declared {declared_identity}, computed {computed_identity}.",
                    )
                )

    return CorpusValidationReport(tuple(issues), len(manifest.samples), manifest.schema_version)


__all__ = [
    "CorpusValidationIssue",
    "CorpusValidationReport",
    "validate_corpus_manifest",
]
