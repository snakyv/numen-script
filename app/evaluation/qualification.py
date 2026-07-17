from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.evaluation.corpus import load_benchmark_reference
from app.evaluation.identity import semantic_identity
from app.evaluation.manifest import (
    CORPUS_SCHEMA_VERSION,
    AnnotationState,
    CorpusManifest,
    CorpusState,
)
from app.evaluation.validation import validate_corpus_manifest

QUALIFICATION_POLICY_SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILTIN_POLICY_DIRECTORY = PROJECT_ROOT / "benchmarks" / "policies"

SUPPORTED_METRIC_NAMES = frozenset(
    {
        "alignment_word_coverage",
        "alignment_word_timestamp_mae_seconds",
        "boundary_wer",
        "cer",
        "der",
        "hallucinated_words_per_silence_minute",
        "harmful_repair_rate",
        "jer",
        "repair_acceptance_precision",
        "rtf",
        "short_utterance_recall",
        "wer",
    }
)

_INTEGER_CORPUS_REQUIREMENTS = frozenset(
    {
        "minimum_boundary_events",
        "minimum_recordings",
        "minimum_recordings_per_split",
        "minimum_recordings_per_tier1_language",
        "minimum_reviewed_words",
        "minimum_short_utterances",
        "minimum_tier1_languages",
    }
)
_FLOAT_CORPUS_REQUIREMENTS = frozenset(
    {
        "minimum_audio_seconds",
        "minimum_audio_seconds_per_tier1_language",
        "minimum_multi_speaker_seconds",
        "minimum_silence_seconds",
    }
)
_BOOLEAN_CORPUS_REQUIREMENTS = frozenset(
    {
        "require_reviewed_text",
        "require_segment_timings",
        "require_speaker_groups",
    }
)
SUPPORTED_CORPUS_REQUIREMENTS = frozenset(
    {
        *_INTEGER_CORPUS_REQUIREMENTS,
        *_FLOAT_CORPUS_REQUIREMENTS,
        *_BOOLEAN_CORPUS_REQUIREMENTS,
        "minimum_challenge_regions",
        "required_splits",
    }
)


class QualificationPolicyError(ValueError):
    """A user-correctable qualification-policy configuration error."""


def _required_text(payload: Mapping[str, Any], field_name: str) -> str:
    if field_name not in payload:
        raise QualificationPolicyError(f"Missing required qualification policy field: {field_name!r}.")
    value = payload[field_name]
    if not isinstance(value, str) or not value.strip():
        raise QualificationPolicyError(
            f"Qualification policy field {field_name!r} must be a non-empty string."
        )
    return value.strip()


def _description_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise QualificationPolicyError(
            f"Qualification policy field {field_name!r} must be a string."
        )
    return value.strip()


def _optional_text(value: Any, field_name: str) -> str:
    if value is None:
        return ""
    return _description_text(value, field_name)


def _strict_boolean(value: Any, field_name: str, *, default: bool) -> bool:
    if value is None:
        return default
    if type(value) is not bool:
        raise QualificationPolicyError(
            f"Qualification policy field {field_name!r} must be true or false."
        )
    return value


def _non_negative_float(value: Any, field_name: str, *, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise QualificationPolicyError(
            f"Qualification policy field {field_name!r} must be a finite non-negative number."
        )
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise QualificationPolicyError(
            f"Qualification policy field {field_name!r} must be a finite non-negative number."
        )
    return parsed


def _non_negative_integer(value: Any, field_name: str, *, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise QualificationPolicyError(
            f"Qualification policy field {field_name!r} must be a non-negative integer."
        )
    return value


def _validate_corpus_requirements(payload: Any) -> dict[str, Any]:
    if payload is None:
        return {}
    if not isinstance(payload, Mapping):
        raise QualificationPolicyError("Qualification policy corpus_requirements must be an object.")
    unknown = sorted(set(payload) - SUPPORTED_CORPUS_REQUIREMENTS)
    if unknown:
        raise QualificationPolicyError(f"Unknown corpus requirement fields: {unknown}")

    validated: dict[str, Any] = {}
    for name in sorted(_INTEGER_CORPUS_REQUIREMENTS & set(payload)):
        validated[name] = _non_negative_integer(payload[name], name, default=0)
    for name in sorted(_FLOAT_CORPUS_REQUIREMENTS & set(payload)):
        validated[name] = _non_negative_float(payload[name], name, default=0.0)
    for name in sorted(_BOOLEAN_CORPUS_REQUIREMENTS & set(payload)):
        validated[name] = _strict_boolean(payload[name], name, default=False)

    if "required_splits" in payload:
        raw_splits = payload["required_splits"]
        if not isinstance(raw_splits, list | tuple) or isinstance(raw_splits, str):
            raise QualificationPolicyError("required_splits must be an array of corpus split names.")
        allowed_splits = {"calibration", "validation", "test"}
        splits: list[str] = []
        for value in raw_splits:
            if not isinstance(value, str) or value not in allowed_splits:
                raise QualificationPolicyError(
                    "required_splits may contain only 'calibration', 'validation', and 'test'."
                )
            if value not in splits:
                splits.append(value)
        validated["required_splits"] = splits

    if "minimum_challenge_regions" in payload:
        raw_challenges = payload["minimum_challenge_regions"]
        if not isinstance(raw_challenges, Mapping):
            raise QualificationPolicyError("minimum_challenge_regions must be an object.")
        challenges: dict[str, int] = {}
        for raw_name, raw_value in sorted(raw_challenges.items(), key=lambda item: str(item[0])):
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise QualificationPolicyError(
                    "minimum_challenge_regions keys must be non-empty strings."
                )
            name = raw_name.strip()
            challenges[name] = _non_negative_integer(
                raw_value,
                f"minimum_challenge_regions.{name}",
                default=0,
            )
        validated["minimum_challenge_regions"] = challenges
    return validated


class MetricAvailabilityStatus(StrEnum):
    MEASURED = "measured"
    NOT_APPLICABLE = "not_applicable"
    INSUFFICIENT_COVERAGE = "insufficient_coverage"
    MISSING_ANNOTATION = "missing_annotation"
    FAILED = "failed"


class MetricPolicyDecision(StrEnum):
    REQUIRED = "required"
    INFORMATIONAL = "informational"


@dataclass(frozen=True, slots=True)
class MetricRequirement:
    required: bool = True
    minimum_denominator: float = 1.0
    minimum_sample_count: int = 1
    minimum_coverage_seconds: float = 0.0
    description: str = ""

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MetricRequirement:
        if not isinstance(payload, Mapping):
            raise QualificationPolicyError("Each metric requirement must be an object.")
        allowed = {
            "required",
            "minimum_denominator",
            "minimum_sample_count",
            "minimum_coverage_seconds",
            "description",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise QualificationPolicyError(f"Unknown metric requirement fields: {unknown}")
        return cls(
            required=_strict_boolean(payload.get("required"), "required", default=True),
            minimum_denominator=_non_negative_float(
                payload.get("minimum_denominator"),
                "minimum_denominator",
                default=1.0,
            ),
            minimum_sample_count=_non_negative_integer(
                payload.get("minimum_sample_count"),
                "minimum_sample_count",
                default=1,
            ),
            minimum_coverage_seconds=_non_negative_float(
                payload.get("minimum_coverage_seconds"),
                "minimum_coverage_seconds",
                default=0.0,
            ),
            description=(
                ""
                if payload.get("description") is None
                else _description_text(payload["description"], "description")
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class QualificationPolicy:
    policy_id: str
    policy_version: str
    profile: str
    release: bool
    required_metrics: dict[str, MetricRequirement]
    corpus_requirements: dict[str, Any]
    normalization_policy_version: str = ""
    schema_version: int = 1
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> QualificationPolicy:
        if not isinstance(payload, Mapping):
            raise QualificationPolicyError("Qualification policy root must be a JSON object.")
        allowed = {
            "schema_version",
            "policy_id",
            "policy_version",
            "profile",
            "release",
            "required_metrics",
            "corpus_requirements",
            "normalization_policy_version",
            "description",
            "metadata",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise QualificationPolicyError(f"Unknown qualification policy fields: {unknown}")
        schema_version = payload.get("schema_version")
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != QUALIFICATION_POLICY_SCHEMA_VERSION
        ):
            raise QualificationPolicyError(
                "Unsupported qualification policy schema: "
                f"{schema_version!r}; expected {QUALIFICATION_POLICY_SCHEMA_VERSION}."
            )
        raw_metrics = payload.get("required_metrics", {})
        if not isinstance(raw_metrics, Mapping):
            raise QualificationPolicyError("Qualification policy required_metrics must be an object.")
        required_metrics: dict[str, MetricRequirement] = {}
        for raw_name, requirement in raw_metrics.items():
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise QualificationPolicyError("Metric names must be non-empty strings.")
            name = raw_name.strip()
            if name not in SUPPORTED_METRIC_NAMES:
                supported = ", ".join(sorted(SUPPORTED_METRIC_NAMES))
                raise QualificationPolicyError(
                    f"Unsupported metric {name!r}. Supported metrics: {supported}."
                )
            required_metrics[name] = MetricRequirement.from_dict(requirement)

        release = _strict_boolean(payload.get("release"), "release", default=False)
        normalization_policy_version = _optional_text(
            payload.get("normalization_policy_version"),
            "normalization_policy_version",
        )
        if release and not normalization_policy_version:
            raise QualificationPolicyError(
                "Release policies must declare normalization_policy_version."
            )
        if release and not any(item.required for item in required_metrics.values()):
            raise QualificationPolicyError("Release policies must require at least one metric.")

        metadata = payload.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise QualificationPolicyError("Qualification policy metadata must be an object.")
        return cls(
            policy_id=_required_text(payload, "policy_id"),
            policy_version=_required_text(payload, "policy_version"),
            profile=_required_text(payload, "profile"),
            release=release,
            required_metrics=required_metrics,
            corpus_requirements=_validate_corpus_requirements(payload.get("corpus_requirements", {})),
            normalization_policy_version=normalization_policy_version,
            schema_version=schema_version,
            description=_optional_text(payload.get("description"), "description"),
            metadata=dict(metadata),
        )

    @classmethod
    def exploratory(cls) -> QualificationPolicy:
        return cls(
            policy_id="numen-exploratory",
            policy_version="1",
            profile="exploratory",
            release=False,
            required_metrics={},
            corpus_requirements={},
            normalization_policy_version="numen-text-v1",
            description="Missing metrics are visible, but this profile can never qualify a release.",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "profile": self.profile,
            "release": self.release,
            "description": self.description,
            "normalization_policy_version": self.normalization_policy_version,
            "required_metrics": {
                name: requirement.to_dict() for name, requirement in sorted(self.required_metrics.items())
            },
            "corpus_requirements": self.corpus_requirements,
            "metadata": self.metadata,
        }

    @property
    def identity(self) -> str:
        return semantic_identity(self.to_dict())


@dataclass(frozen=True, slots=True)
class MetricEnvelope:
    status: MetricAvailabilityStatus
    value: float | None
    numerator: float | int | None
    denominator: float | int | None
    sample_count: int
    coverage_seconds: float
    reason: str | None
    policy_decision: MetricPolicyDecision

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "value": self.value,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "sample_count": self.sample_count,
            "coverage_seconds": self.coverage_seconds,
            "reason": self.reason,
            "policy_decision": self.policy_decision.value,
        }


@dataclass(frozen=True, slots=True)
class CorpusQualificationReport:
    qualified: bool
    release_eligible: bool
    profile: str
    corpus_identity: str
    evaluation_policy_identity: str
    issues: tuple[str, ...]
    coverage: dict[str, Any]
    validation: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "qualified": self.qualified,
            "release_eligible": self.release_eligible,
            "profile": self.profile,
            "corpus_identity": self.corpus_identity,
            "evaluation_policy_identity": self.evaluation_policy_identity,
            "issues": list(self.issues),
            "coverage": self.coverage,
            "validation": self.validation,
        }


def builtin_qualification_policy_paths() -> tuple[Path, ...]:
    if not BUILTIN_POLICY_DIRECTORY.is_dir():
        return ()
    return tuple(sorted(BUILTIN_POLICY_DIRECTORY.glob("*.json"), key=lambda item: item.name))


def resolve_qualification_policy_path(path: Path | str) -> Path:
    raw_value = str(path).strip()
    if not raw_value:
        raise QualificationPolicyError("Qualification policy path cannot be empty.")

    requested = Path(raw_value).expanduser()
    candidates: list[Path] = []
    if requested.is_absolute():
        candidates.append(requested)
    else:
        candidates.extend((Path.cwd() / requested, PROJECT_ROOT / requested))
        if len(requested.parts) == 1:
            filename = requested.name if requested.suffix.lower() == ".json" else f"{requested.name}.json"
            candidates.append(BUILTIN_POLICY_DIRECTORY / filename)

    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(resolved)
        if resolved.is_file():
            return resolved

    available = ", ".join(item.stem for item in builtin_qualification_policy_paths()) or "none"
    searched = "\n".join(f"  - {item}" for item in unique_candidates)
    raise QualificationPolicyError(
        f"Qualification policy {raw_value!r} was not found.\n"
        f"Checked:\n{searched}\n"
        f"Built-in policy names: {available}."
    )


def load_builtin_qualification_policies() -> dict[str, QualificationPolicy]:
    policies: dict[str, QualificationPolicy] = {}
    for path in builtin_qualification_policy_paths():
        policy = load_qualification_policy(path)
        if path.stem in policies:
            raise QualificationPolicyError(f"Duplicate built-in policy name: {path.stem!r}.")
        policies[path.stem] = policy
    return policies


def load_qualification_policy(path: Path | str) -> QualificationPolicy:
    resolved = resolve_qualification_policy_path(path)
    try:
        raw = resolved.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise QualificationPolicyError(
            f"Could not read qualification policy {resolved}: {exc}"
        ) from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise QualificationPolicyError(
            f"Invalid JSON in qualification policy {resolved} at "
            f"line {exc.lineno}, column {exc.colno}: {exc.msg}."
        ) from exc
    try:
        return QualificationPolicy.from_dict(payload)
    except QualificationPolicyError as exc:
        raise QualificationPolicyError(f"Invalid qualification policy {resolved}: {exc}") from exc


def _number(payload: dict[str, Any], *path: str) -> float | int | None:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    if isinstance(current, bool) or not isinstance(current, int | float):
        return None
    return current


def _envelope(
    *,
    name: str,
    value: float | None,
    numerator: float | int | None,
    denominator: float | int | None,
    sample_count: int,
    coverage_seconds: float,
    policy: QualificationPolicy,
    annotation_backed: bool,
    run_failed: bool = False,
) -> MetricEnvelope:
    requirement = policy.required_metrics.get(name, MetricRequirement(required=False))
    decision = MetricPolicyDecision.REQUIRED if requirement.required else MetricPolicyDecision.INFORMATIONAL
    denominator_value = 0.0 if denominator is None else float(denominator)
    if run_failed and sample_count == 0:
        status = MetricAvailabilityStatus.FAILED
        reason = f"No completed samples are available for {name} because evaluation failed."
    elif value is None or denominator_value <= 0.0:
        status = (
            MetricAvailabilityStatus.MISSING_ANNOTATION
            if annotation_backed
            else MetricAvailabilityStatus.INSUFFICIENT_COVERAGE
        )
        reason = (
            f"No reviewed annotations are available for {name}."
            if annotation_backed
            else f"No measurable denominator is available for {name}."
        )
    elif (
        denominator_value < requirement.minimum_denominator
        or sample_count < requirement.minimum_sample_count
        or coverage_seconds < requirement.minimum_coverage_seconds
    ):
        status = MetricAvailabilityStatus.INSUFFICIENT_COVERAGE
        reason = (
            f"Coverage for {name} is below policy minima: denominator "
            f"{denominator_value:g}/{requirement.minimum_denominator:g}, samples "
            f"{sample_count}/{requirement.minimum_sample_count}, seconds "
            f"{coverage_seconds:g}/{requirement.minimum_coverage_seconds:g}."
        )
    else:
        status = MetricAvailabilityStatus.MEASURED
        reason = None
    return MetricEnvelope(
        status=status,
        value=value,
        numerator=numerator,
        denominator=denominator,
        sample_count=sample_count,
        coverage_seconds=round(float(coverage_seconds), 6),
        reason=reason,
        policy_decision=decision,
    )


def build_metric_availability(
    samples: list[Any] | tuple[Any, ...],
    policy: QualificationPolicy,
) -> dict[str, MetricEnvelope]:
    completed = [item for item in samples if getattr(item, "status", None) == "completed"]
    run_failed = any(getattr(item, "status", None) == "failed" for item in samples)

    def sample_metrics(sample: Any) -> dict[str, Any]:
        value = getattr(sample, "metrics", {})
        return value if isinstance(value, dict) else {}

    def duration(sample: Any) -> float:
        return max(0.0, float(getattr(sample, "duration_seconds", 0.0) or 0.0))

    text_samples = [
        item for item in completed if (_number(sample_metrics(item), "text", "reference_word_count") or 0) > 0
    ]
    reference_words = sum(
        int(_number(sample_metrics(item), "text", "reference_word_count") or 0) for item in text_samples
    )
    word_errors = sum(
        int(_number(sample_metrics(item), "text", "substitutions") or 0)
        + int(_number(sample_metrics(item), "text", "deletions") or 0)
        + int(_number(sample_metrics(item), "text", "insertions") or 0)
        for item in text_samples
    )
    reference_chars = sum(
        int(_number(sample_metrics(item), "text", "reference_char_count") or 0) for item in text_samples
    )
    char_errors = sum(
        float(_number(sample_metrics(item), "text", "cer") or 0.0)
        * int(_number(sample_metrics(item), "text", "reference_char_count") or 0)
        for item in text_samples
    )
    total_audio = sum(duration(item) for item in completed)
    processing = sum(
        float(_number(getattr(item, "runtime", {}), "processing_seconds") or 0.0) for item in completed
    )
    short_samples = [
        item
        for item in completed
        if (_number(sample_metrics(item), "boundary", "short_utterance_count") or 0) > 0
    ]
    short_total = sum(
        int(_number(sample_metrics(item), "boundary", "short_utterance_count") or 0) for item in short_samples
    )
    short_recalled = sum(
        int(_number(sample_metrics(item), "boundary", "short_utterance_recalled") or 0)
        for item in short_samples
    )
    silence_samples = [
        item
        for item in completed
        if (_number(sample_metrics(item), "silence", "silence_duration_seconds") or 0.0) > 0
    ]
    silence_seconds = sum(
        float(_number(sample_metrics(item), "silence", "silence_duration_seconds") or 0.0)
        for item in silence_samples
    )
    hallucinated = sum(
        int(_number(sample_metrics(item), "silence", "hallucinated_words") or 0) for item in silence_samples
    )
    boundary_samples = [
        item
        for item in completed
        if (_number(sample_metrics(item), "boundary", "boundary_wer") is not None)
        and (_number(sample_metrics(item), "boundary", "reference_segment_count") or 0) > 0
    ]
    boundary_denominator = sum(
        int(_number(sample_metrics(item), "boundary", "reference_segment_count") or 0)
        for item in boundary_samples
    )
    boundary_numerator = sum(
        float(_number(sample_metrics(item), "boundary", "boundary_wer") or 0.0)
        * int(_number(sample_metrics(item), "boundary", "reference_segment_count") or 0)
        for item in boundary_samples
    )
    alignment_samples = [
        item for item in completed if (_number(sample_metrics(item), "alignment", "reference_words") or 0) > 0
    ]
    alignment_reference = sum(
        int(_number(sample_metrics(item), "alignment", "reference_words") or 0) for item in alignment_samples
    )
    alignment_matched = sum(
        int(_number(sample_metrics(item), "alignment", "matched_words") or 0) for item in alignment_samples
    )
    alignment_mae_numerator = sum(
        float(_number(sample_metrics(item), "alignment", "word_timestamp_mae_seconds") or 0.0)
        * int(_number(sample_metrics(item), "alignment", "matched_words") or 0)
        for item in alignment_samples
    )
    diarization_samples = [
        item
        for item in completed
        if (_number(sample_metrics(item), "diarization", "reference_speech_seconds") or 0.0) > 0.0
    ]
    diarization_seconds = sum(
        float(_number(sample_metrics(item), "diarization", "reference_speech_seconds") or 0.0)
        for item in diarization_samples
    )
    der_numerator = sum(
        float(_number(sample_metrics(item), "diarization", "der") or 0.0)
        * float(_number(sample_metrics(item), "diarization", "reference_speech_seconds") or 0.0)
        for item in diarization_samples
    )
    jer_values = [
        float(value)
        for item in diarization_samples
        if (value := _number(sample_metrics(item), "diarization", "jer")) is not None
    ]
    repair_samples: list[Any] = []
    repair_harmful = 0
    repair_measurable = 0
    repair_improved = 0
    for item in completed:
        attribution = sample_metrics(item).get("repair", {}).get("reference_attribution", {})
        if not isinstance(attribution, dict):
            continue
        measurable = (
            int(attribution.get("improved_repairs", 0) or 0)
            + int(attribution.get("harmful_repairs", 0) or 0)
            + int(attribution.get("unchanged_repairs", 0) or 0)
        )
        if measurable <= 0:
            continue
        repair_samples.append(item)
        repair_measurable += measurable
        repair_harmful += int(attribution.get("harmful_repairs", 0) or 0)
        repair_improved += int(attribution.get("improved_repairs", 0) or 0)

    specifications: dict[
        str, tuple[float | None, float | int | None, float | int | None, list[Any], float, bool]
    ] = {
        "wer": (
            word_errors / reference_words if reference_words else None,
            word_errors,
            reference_words,
            text_samples,
            sum(duration(item) for item in text_samples),
            True,
        ),
        "cer": (
            char_errors / reference_chars if reference_chars else None,
            char_errors,
            reference_chars,
            text_samples,
            sum(duration(item) for item in text_samples),
            True,
        ),
        "rtf": (
            processing / total_audio if total_audio > 0.0 else None,
            processing,
            total_audio,
            completed,
            total_audio,
            False,
        ),
        "short_utterance_recall": (
            short_recalled / short_total if short_total else None,
            short_recalled,
            short_total,
            short_samples,
            sum(duration(item) for item in short_samples),
            True,
        ),
        "hallucinated_words_per_silence_minute": (
            hallucinated / (silence_seconds / 60.0) if silence_seconds > 0.0 else None,
            hallucinated,
            silence_seconds / 60.0,
            silence_samples,
            silence_seconds,
            True,
        ),
        "boundary_wer": (
            boundary_numerator / boundary_denominator if boundary_denominator else None,
            boundary_numerator,
            boundary_denominator,
            boundary_samples,
            sum(duration(item) for item in boundary_samples),
            True,
        ),
        "alignment_word_timestamp_mae_seconds": (
            alignment_mae_numerator / alignment_matched if alignment_matched else None,
            alignment_mae_numerator,
            alignment_matched,
            alignment_samples,
            sum(duration(item) for item in alignment_samples),
            True,
        ),
        "alignment_word_coverage": (
            alignment_matched / alignment_reference if alignment_reference else None,
            alignment_matched,
            alignment_reference,
            alignment_samples,
            sum(duration(item) for item in alignment_samples),
            True,
        ),
        "der": (
            der_numerator / diarization_seconds if diarization_seconds else None,
            der_numerator,
            diarization_seconds,
            diarization_samples,
            diarization_seconds,
            True,
        ),
        "jer": (
            sum(jer_values) / len(jer_values) if jer_values else None,
            sum(jer_values) if jer_values else None,
            len(jer_values),
            diarization_samples,
            diarization_seconds,
            True,
        ),
        "harmful_repair_rate": (
            repair_harmful / repair_measurable if repair_measurable else None,
            repair_harmful,
            repair_measurable,
            repair_samples,
            sum(duration(item) for item in repair_samples),
            True,
        ),
        "repair_acceptance_precision": (
            repair_improved / (repair_improved + repair_harmful)
            if repair_improved + repair_harmful
            else None,
            repair_improved,
            repair_improved + repair_harmful,
            repair_samples,
            sum(duration(item) for item in repair_samples),
            True,
        ),
    }
    for name in policy.required_metrics:
        specifications.setdefault(name, (None, None, None, [], 0.0, True))
    return {
        name: _envelope(
            name=name,
            value=value,
            numerator=numerator,
            denominator=denominator,
            sample_count=len(metric_samples),
            coverage_seconds=coverage,
            policy=policy,
            annotation_backed=annotation_backed,
            run_failed=run_failed,
        )
        for name, (
            value,
            numerator,
            denominator,
            metric_samples,
            coverage,
            annotation_backed,
        ) in sorted(specifications.items())
    }


def metric_qualification_issues(
    envelopes: Mapping[str, MetricEnvelope | Mapping[str, Any]],
) -> tuple[str, ...]:
    issues: list[str] = []
    for name, value in sorted(envelopes.items()):
        if isinstance(value, MetricEnvelope):
            status = value.status.value
            decision = value.policy_decision.value
            reason = value.reason
        else:
            status = str(value.get("status", "failed"))
            decision = str(value.get("policy_decision", "informational"))
            reason = value.get("reason")
        if (
            decision == MetricPolicyDecision.REQUIRED.value
            and status != MetricAvailabilityStatus.MEASURED.value
        ):
            issues.append(f"Required metric {name!r} is {status}: {reason or 'no reason recorded'}")
    return tuple(issues)


def _coverage(manifest: CorpusManifest, manifest_path: Path | str) -> dict[str, Any]:
    root = Path(manifest_path).expanduser().resolve().parent
    by_language: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"samples": 0, "audio_seconds": 0.0}
    )
    by_split: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"samples": 0, "audio_seconds": 0.0}
    )
    groups_by_language: dict[str, set[str]] = defaultdict(set)
    groups_by_split: dict[str, set[str]] = defaultdict(set)
    challenge_counts: Counter[str] = Counter()
    reviewed_samples = 0
    text_samples = 0
    segment_samples = 0
    segment_count = 0
    short_utterances = 0
    boundary_events = 0
    silence_seconds = 0.0
    reviewed_words = 0
    diarization_seconds = 0.0
    speaker_group_complete_samples = 0
    independent_groups: set[str] = set()

    for sample in manifest.samples:
        source_group = sample.source_group_id or sample.audio_sha256
        by_language[sample.language]["samples"] += 1
        by_language[sample.language]["audio_seconds"] += sample.duration_seconds
        by_split[sample.split.value]["samples"] += 1
        by_split[sample.split.value]["audio_seconds"] += sample.duration_seconds
        groups_by_language[sample.language].add(source_group)
        groups_by_split[sample.split.value].add(source_group)
        independent_groups.add(source_group)
        if sample.annotation and sample.annotation.state in {
            AnnotationState.REVIEWED,
            AnnotationState.FROZEN,
        }:
            reviewed_samples += 1
        reference_path = (root / sample.reference_path).resolve()
        if not reference_path.is_file():
            continue
        try:
            reference = load_benchmark_reference(reference_path)
        except Exception:
            continue
        if reference.text:
            text_samples += 1
        if reference.segments:
            segment_samples += 1
        segment_count += len(reference.segments)
        short_utterances += sum(
            1 for segment in reference.segments if segment.text.strip() and segment.end - segment.start <= 2.0
        )
        boundary_events += len(reference.boundary_events)
        silence_seconds += sum(max(0.0, item.end - item.start) for item in reference.silence_regions)
        reviewed_words += len(reference.all_words)
        if (sample.expected_speakers or len(reference.speakers)) >= 2:
            diarization_seconds += sum(
                max(0.0, segment.end - segment.start) for segment in reference.segments if segment.speaker
            )
        required_speakers = sample.expected_speakers or len(reference.speakers)
        if required_speakers == 0 or len(sample.speaker_group_ids) >= required_speakers:
            speaker_group_complete_samples += 1
        challenge_counts.update(item.kind for item in reference.challenge_labels)

    return {
        "sample_count": len(manifest.samples),
        "independent_recording_count": len(independent_groups),
        "audio_seconds": round(sum(item.duration_seconds for item in manifest.samples), 6),
        "reviewed_sample_count": reviewed_samples,
        "reviewed_text_sample_count": text_samples,
        "segment_timing_sample_count": segment_samples,
        "segment_count": segment_count,
        "short_utterance_count": short_utterances,
        "boundary_event_count": boundary_events,
        "silence_seconds": round(silence_seconds, 6),
        "reviewed_word_count": reviewed_words,
        "multi_speaker_seconds": round(diarization_seconds, 6),
        "speaker_group_complete_sample_count": speaker_group_complete_samples,
        "challenge_counts": dict(sorted(challenge_counts.items())),
        "by_language": {
            key: {
                "recordings": len(groups_by_language[key]),
                "samples": int(value["samples"]),
                "audio_seconds": round(float(value["audio_seconds"]), 6),
            }
            for key, value in sorted(by_language.items())
        },
        "by_split": {
            key: {
                "recordings": len(groups_by_split[key]),
                "samples": int(value["samples"]),
                "audio_seconds": round(float(value["audio_seconds"]), 6),
            }
            for key, value in sorted(by_split.items())
        },
    }


def qualify_corpus(
    manifest: CorpusManifest,
    manifest_path: Path | str,
    policy: QualificationPolicy,
) -> CorpusQualificationReport:
    validation = validate_corpus_manifest(manifest, manifest_path)
    coverage = _coverage(manifest, manifest_path)
    requirements = policy.corpus_requirements
    issues = [f"Validation error [{item.code}]: {item.message}" for item in validation.errors]

    if manifest.schema_version != CORPUS_SCHEMA_VERSION:
        issues.append("Release qualification requires corpus schema v2.")
    if (
        policy.normalization_policy_version
        and manifest.normalization_policy_version != policy.normalization_policy_version
    ):
        issues.append("Corpus and evaluation policy use different normalization policy versions.")
    if manifest.state is not CorpusState.FROZEN:
        issues.append("Release qualification requires a frozen corpus.")
    if bool(manifest.metadata.get("scaffolded")):
        issues.append("Scaffolded corpus cannot qualify a release.")
    if any(bool(sample.metadata.get("scaffolded")) for sample in manifest.samples):
        issues.append("Scaffolded samples cannot qualify a release.")
    if coverage["reviewed_sample_count"] != coverage["sample_count"]:
        issues.append("Every sample must have a reviewed or frozen annotation record.")
    if any(
        sample.annotation is not None
        and sample.annotation.state in {AnnotationState.REVIEWED, AnnotationState.FROZEN}
        and (
            not sample.annotation.annotator_id
            or not sample.annotation.reviewer_id
            or sample.annotation.annotator_id == sample.annotation.reviewer_id
        )
        for sample in manifest.samples
    ):
        issues.append("Reviewed samples require distinct annotator and reviewer identities.")

    numeric_checks = {
        "minimum_recordings": "independent_recording_count",
        "minimum_audio_seconds": "audio_seconds",
        "minimum_short_utterances": "short_utterance_count",
        "minimum_boundary_events": "boundary_event_count",
        "minimum_silence_seconds": "silence_seconds",
        "minimum_reviewed_words": "reviewed_word_count",
        "minimum_multi_speaker_seconds": "multi_speaker_seconds",
    }
    for requirement_name, coverage_name in numeric_checks.items():
        required = float(requirements.get(requirement_name, 0) or 0)
        observed = float(coverage[coverage_name])
        if observed < required:
            issues.append(f"{coverage_name} coverage {observed:g} is below required {required:g}.")
    if bool(requirements.get("require_reviewed_text", False)) and (
        coverage["reviewed_text_sample_count"] != coverage["sample_count"]
    ):
        issues.append("Every sample requires reviewed verbatim text.")
    if bool(requirements.get("require_segment_timings", False)) and (
        coverage["segment_timing_sample_count"] != coverage["sample_count"]
    ):
        issues.append("Every sample requires reviewed segment timings.")
    if bool(requirements.get("require_speaker_groups", False)) and (
        coverage["speaker_group_complete_sample_count"] != coverage["sample_count"]
    ):
        issues.append("Every annotated speaker requires a stable speaker_group_id.")

    minimum_split = int(requirements.get("minimum_recordings_per_split", 0) or 0)
    required_splits = tuple(str(item) for item in requirements.get("required_splits", []))
    for split in required_splits:
        observed = int(coverage["by_split"].get(split, {}).get("recordings", 0))
        if observed < minimum_split:
            issues.append(f"Split {split!r} has {observed} recordings; {minimum_split} required.")

    language_minimum = int(requirements.get("minimum_recordings_per_tier1_language", 0) or 0)
    language_seconds = float(requirements.get("minimum_audio_seconds_per_tier1_language", 0) or 0)
    minimum_tier1_languages = int(requirements.get("minimum_tier1_languages", 0) or 0)
    if len(manifest.tier1_languages) < minimum_tier1_languages:
        issues.append(
            f"Corpus declares {len(manifest.tier1_languages)} Tier-1 languages; "
            f"{minimum_tier1_languages} required."
        )
    for language in manifest.tier1_languages:
        values = coverage["by_language"].get(language, {})
        recordings = int(values.get("recordings", 0))
        seconds = float(values.get("audio_seconds", 0.0))
        if recordings < language_minimum or seconds < language_seconds:
            issues.append(
                f"Tier-1 language {language!r} coverage is {recordings} recordings/"
                f"{seconds:g}s; required {language_minimum}/{language_seconds:g}s."
            )

    challenge_minima = requirements.get("minimum_challenge_regions", {})
    if not isinstance(challenge_minima, dict):
        issues.append("minimum_challenge_regions policy field must be an object.")
    else:
        for kind, required_value in sorted(challenge_minima.items()):
            observed = int(coverage["challenge_counts"].get(kind, 0))
            required = int(required_value)
            if observed < required:
                issues.append(f"Challenge {kind!r} has {observed} regions; {required} required.")

    qualified = policy.release and not issues
    if not policy.release:
        issues.append("A non-release policy never produces a release-qualified verdict.")
    return CorpusQualificationReport(
        qualified=qualified,
        release_eligible=qualified,
        profile=policy.profile,
        corpus_identity=manifest.identity,
        evaluation_policy_identity=policy.identity,
        issues=tuple(issues),
        coverage=coverage,
        validation=validation.to_dict(),
    )


__all__ = [
    "BUILTIN_POLICY_DIRECTORY",
    "CorpusQualificationReport",
    "MetricAvailabilityStatus",
    "MetricEnvelope",
    "MetricPolicyDecision",
    "MetricRequirement",
    "QUALIFICATION_POLICY_SCHEMA_VERSION",
    "QualificationPolicy",
    "QualificationPolicyError",
    "SUPPORTED_CORPUS_REQUIREMENTS",
    "SUPPORTED_METRIC_NAMES",
    "builtin_qualification_policy_paths",
    "build_metric_availability",
    "load_builtin_qualification_policies",
    "load_qualification_policy",
    "metric_qualification_issues",
    "qualify_corpus",
    "resolve_qualification_policy_path",
]
