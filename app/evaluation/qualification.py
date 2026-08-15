from __future__ import annotations

import json
import math
import re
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
from app.evaluation.reference_trust import classify_reference_evidence
from app.evaluation.validation import validate_corpus_manifest

QUALIFICATION_POLICY_SCHEMA_VERSION = 2
SUPPORTED_QUALIFICATION_POLICY_SCHEMA_VERSIONS = frozenset({1, 2})
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILTIN_POLICY_DIRECTORY = PROJECT_ROOT / "benchmarks" / "policies"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SUPPORTED_METRIC_NAMES = frozenset(
    {
        "alignment_word_coverage",
        "alignment_word_timestamp_mae_seconds",
        "boundary_wer",
        "cer",
        "cpwer",
        "der",
        "hallucinated_words_per_silence_minute",
        "harmful_repair_rate",
        "jer",
        "repair_acceptance_precision",
        "rtf",
        "speech_deletion_rate",
        "short_utterance_recall",
        "subtitle_timing_violation_rate",
        "tcpwer",
        "timing_invariant_violation_rate",
        "vad_precision",
        "vad_recall",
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
        "minimum_double_annotated_fraction",
    }
)
_BOOLEAN_CORPUS_REQUIREMENTS = frozenset(
    {
        "require_reviewed_text",
        "require_segment_timings",
        "require_speaker_groups",
        "require_content_addressed_supporting_files",
        "require_consent_records",
        "require_frozen_test_annotations",
        "require_license_records",
        "require_reference_component_reviews",
        "require_sample_byte_sizes",
        "require_test_adjudication",
    }
)
SUPPORTED_CORPUS_REQUIREMENTS = frozenset(
    {
        *_INTEGER_CORPUS_REQUIREMENTS,
        *_FLOAT_CORPUS_REQUIREMENTS,
        *_BOOLEAN_CORPUS_REQUIREMENTS,
        "minimum_challenge_regions",
        "required_reviewed_components",
        "required_strata",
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
        raise QualificationPolicyError(f"Qualification policy field {field_name!r} must be a string.")
    return value.strip()


def _optional_text(value: Any, field_name: str) -> str:
    if value is None:
        return ""
    return _description_text(value, field_name)


def _optional_sha256(value: Any, field_name: str) -> str:
    parsed = _optional_text(value, field_name)
    if parsed and not _SHA256_RE.fullmatch(parsed):
        raise QualificationPolicyError(
            f"Qualification policy field {field_name!r} must be a lowercase SHA-256 digest."
        )
    return parsed


def _strict_boolean(value: Any, field_name: str, *, default: bool) -> bool:
    if value is None:
        return default
    if type(value) is not bool:
        raise QualificationPolicyError(f"Qualification policy field {field_name!r} must be true or false.")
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


def _optional_finite_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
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
                raise QualificationPolicyError("minimum_challenge_regions keys must be non-empty strings.")
            name = raw_name.strip()
            challenges[name] = _non_negative_integer(
                raw_value,
                f"minimum_challenge_regions.{name}",
                default=0,
            )
        validated["minimum_challenge_regions"] = challenges
    if "required_reviewed_components" in payload:
        raw_components = payload["required_reviewed_components"]
        if not isinstance(raw_components, list | tuple) or isinstance(raw_components, str):
            raise QualificationPolicyError("required_reviewed_components must be an array.")
        allowed_components = {
            "text",
            "segments",
            "words",
            "speakers",
            "silence",
            "boundaries",
            "challenges",
        }
        components: list[str] = []
        for value in raw_components:
            if not isinstance(value, str) or value not in allowed_components:
                raise QualificationPolicyError(
                    "required_reviewed_components contains an unsupported component."
                )
            if value not in components:
                components.append(value)
        validated["required_reviewed_components"] = components
    if "required_strata" in payload:
        raw_strata = payload["required_strata"]
        if not isinstance(raw_strata, Mapping):
            raise QualificationPolicyError("required_strata must be an object.")
        strata: dict[str, dict[str, float | int]] = {}
        for raw_name, raw_requirement in sorted(raw_strata.items(), key=lambda item: str(item[0])):
            if not isinstance(raw_name, str) or ":" not in raw_name:
                raise QualificationPolicyError("required_strata keys must use '<dimension>:<value>' syntax.")
            if not isinstance(raw_requirement, Mapping):
                raise QualificationPolicyError(f"required_strata.{raw_name} must be an object.")
            unknown = sorted(
                set(raw_requirement)
                - {
                    "minimum_recordings",
                    "minimum_audio_seconds",
                    "minimum_speaker_groups",
                }
            )
            if unknown:
                raise QualificationPolicyError(f"Unknown required_strata.{raw_name} fields: {unknown}")
            strata[raw_name] = {
                "minimum_recordings": _non_negative_integer(
                    raw_requirement.get("minimum_recordings"),
                    f"required_strata.{raw_name}.minimum_recordings",
                    default=0,
                ),
                "minimum_audio_seconds": _non_negative_float(
                    raw_requirement.get("minimum_audio_seconds"),
                    f"required_strata.{raw_name}.minimum_audio_seconds",
                    default=0.0,
                ),
                "minimum_speaker_groups": _non_negative_integer(
                    raw_requirement.get("minimum_speaker_groups"),
                    f"required_strata.{raw_name}.minimum_speaker_groups",
                    default=0,
                ),
            }
        validated["required_strata"] = strata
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


class MetricAcceptanceStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_EVALUATED = "not_evaluated"


@dataclass(frozen=True, slots=True)
class MetricRequirement:
    required: bool = True
    minimum_denominator: float = 1.0
    minimum_sample_count: int = 1
    minimum_coverage_seconds: float = 0.0
    minimum_value: float | None = None
    maximum_value: float | None = None
    description: str = ""

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        require_value_bound: bool = False,
    ) -> MetricRequirement:
        if not isinstance(payload, Mapping):
            raise QualificationPolicyError("Each metric requirement must be an object.")
        allowed = {
            "required",
            "minimum_denominator",
            "minimum_sample_count",
            "minimum_coverage_seconds",
            "minimum_value",
            "maximum_value",
            "description",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise QualificationPolicyError(f"Unknown metric requirement fields: {unknown}")
        required = _strict_boolean(payload.get("required"), "required", default=True)
        minimum_value = _optional_finite_float(payload.get("minimum_value"), "minimum_value")
        maximum_value = _optional_finite_float(payload.get("maximum_value"), "maximum_value")
        if minimum_value is not None and maximum_value is not None and minimum_value > maximum_value:
            raise QualificationPolicyError(
                "Metric requirement minimum_value must not exceed maximum_value."
            )
        if require_value_bound and required and minimum_value is None and maximum_value is None:
            raise QualificationPolicyError(
                "Every required metric in a schema v2 release policy must declare "
                "minimum_value or maximum_value."
            )
        return cls(
            required=required,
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
            minimum_value=minimum_value,
            maximum_value=maximum_value,
            description=(
                ""
                if payload.get("description") is None
                else _description_text(payload["description"], "description")
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "required": self.required,
            "minimum_denominator": self.minimum_denominator,
            "minimum_sample_count": self.minimum_sample_count,
            "minimum_coverage_seconds": self.minimum_coverage_seconds,
            "description": self.description,
        }
        if self.minimum_value is not None:
            payload["minimum_value"] = self.minimum_value
        if self.maximum_value is not None:
            payload["maximum_value"] = self.maximum_value
        return payload


@dataclass(frozen=True, slots=True)
class QualificationPolicy:
    policy_id: str
    policy_version: str
    profile: str
    release: bool
    required_metrics: dict[str, MetricRequirement]
    corpus_requirements: dict[str, Any]
    normalization_policy_version: str = ""
    normalization_policy_digest: str = ""
    annotation_guide_digest: str = ""
    data_governance_digest: str = ""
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
            "normalization_policy_digest",
            "annotation_guide_digest",
            "data_governance_digest",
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
            or schema_version not in SUPPORTED_QUALIFICATION_POLICY_SCHEMA_VERSIONS
        ):
            raise QualificationPolicyError(
                "Unsupported qualification policy schema: "
                f"{schema_version!r}; supported versions are "
                f"{sorted(SUPPORTED_QUALIFICATION_POLICY_SCHEMA_VERSIONS)}."
            )
        release = _strict_boolean(payload.get("release"), "release", default=False)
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
            required_metrics[name] = MetricRequirement.from_dict(
                requirement,
                require_value_bound=schema_version >= 2 and release,
            )

        normalization_policy_version = _optional_text(
            payload.get("normalization_policy_version"),
            "normalization_policy_version",
        )
        normalization_policy_digest = _optional_sha256(
            payload.get("normalization_policy_digest"),
            "normalization_policy_digest",
        )
        annotation_guide_digest = _optional_sha256(
            payload.get("annotation_guide_digest"),
            "annotation_guide_digest",
        )
        data_governance_digest = _optional_sha256(
            payload.get("data_governance_digest"),
            "data_governance_digest",
        )
        if release and not normalization_policy_version:
            raise QualificationPolicyError("Release policies must declare normalization_policy_version.")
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
            normalization_policy_digest=normalization_policy_digest,
            annotation_guide_digest=annotation_guide_digest,
            data_governance_digest=data_governance_digest,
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
            "normalization_policy_digest": self.normalization_policy_digest,
            "annotation_guide_digest": self.annotation_guide_digest,
            "data_governance_digest": self.data_governance_digest,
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
    acceptance_status: MetricAcceptanceStatus = MetricAcceptanceStatus.NOT_EVALUATED
    acceptance_reason: str | None = None
    minimum_value: float | None = None
    maximum_value: float | None = None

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
            "acceptance_status": self.acceptance_status.value,
            "acceptance_reason": self.acceptance_reason,
            "minimum_value": self.minimum_value,
            "maximum_value": self.maximum_value,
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


@dataclass(frozen=True, slots=True)
class StratumCoverage:
    name: str
    recordings: int
    samples: int
    audio_seconds: float
    speaker_groups: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        raise QualificationPolicyError(f"Could not read qualification policy {resolved}: {exc}") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise QualificationPolicyError(
            f"Invalid JSON in qualification policy {resolved} at "
            f"line {exc.lineno}, column {exc.colno}: {exc.msg}."
        ) from exc
    try:
        policy = QualificationPolicy.from_dict(payload)
        if policy.policy_id.startswith("numen-product-challenge-v") or policy.profile.startswith(
            "product_challenge_v"
        ):
            from app.evaluation.pcq_contract import assert_trusted_pcq_policy, pcq_contract_version

            version = pcq_contract_version(policy_id=policy.policy_id, profile=policy.profile)
            assert_trusted_pcq_policy(
                resolved,
                semantic_identity=policy.identity,
                version=version,
            )
        return policy
    except (QualificationPolicyError, ValueError) as exc:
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
    elif value is None or not math.isfinite(float(value)) or denominator_value <= 0.0:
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

    acceptance_status = MetricAcceptanceStatus.NOT_EVALUATED
    acceptance_reason = reason
    if status is MetricAvailabilityStatus.MEASURED:
        assert value is not None
        failures: list[str] = []
        if requirement.minimum_value is not None and float(value) < requirement.minimum_value:
            failures.append(
                f"value {float(value):.12g} is below minimum {requirement.minimum_value:.12g}"
            )
        if requirement.maximum_value is not None and float(value) > requirement.maximum_value:
            failures.append(
                f"value {float(value):.12g} exceeds maximum {requirement.maximum_value:.12g}"
            )
        if failures:
            acceptance_status = MetricAcceptanceStatus.FAILED
            acceptance_reason = f"{name} failed its absolute quality bound: " + "; ".join(failures) + "."
        elif requirement.minimum_value is not None or requirement.maximum_value is not None:
            acceptance_status = MetricAcceptanceStatus.PASSED
            acceptance_reason = None
        else:
            acceptance_reason = f"No absolute acceptance bound is declared for {name}."
    return MetricEnvelope(
        status=status,
        value=value,
        numerator=numerator,
        denominator=denominator,
        sample_count=sample_count,
        coverage_seconds=round(float(coverage_seconds), 6),
        reason=reason,
        policy_decision=decision,
        acceptance_status=acceptance_status,
        acceptance_reason=acceptance_reason,
        minimum_value=requirement.minimum_value,
        maximum_value=requirement.maximum_value,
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
        and (_number(sample_metrics(item), "diarization", "reference_speaker_count") or 0) >= 2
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
    meeting_samples = [
        item
        for item in completed
        if sample_metrics(item).get("meeting", {}).get("status") == "measured"
        and (_number(sample_metrics(item), "meeting", "reference_words") or 0) > 0
        and (_number(sample_metrics(item), "meeting", "reference_speakers") or 0) >= 2
    ]
    meeting_words = sum(
        int(_number(sample_metrics(item), "meeting", "reference_words") or 0) for item in meeting_samples
    )
    cp_errors = sum(
        int(_number(sample_metrics(item), "meeting", "cp_errors") or 0) for item in meeting_samples
    )
    tcp_errors = sum(
        int(_number(sample_metrics(item), "meeting", "tcp_errors") or 0) for item in meeting_samples
    )
    vad_samples = [
        item
        for item in completed
        if sample_metrics(item).get("challenge", {}).get("vad", {}).get("status") == "measured"
        and (_number(sample_metrics(item), "challenge", "vad", "reference_seconds") or 0.0) > 0.0
    ]
    vad_reference_seconds = sum(
        float(_number(sample_metrics(item), "challenge", "vad", "reference_seconds") or 0.0)
        for item in vad_samples
    )
    vad_hypothesis_seconds = sum(
        float(_number(sample_metrics(item), "challenge", "vad", "hypothesis_seconds") or 0.0)
        for item in vad_samples
    )
    vad_true_positive_seconds = sum(
        float(_number(sample_metrics(item), "challenge", "vad", "true_positive_seconds") or 0.0)
        for item in vad_samples
    )
    vad_missed_seconds = sum(
        float(_number(sample_metrics(item), "challenge", "vad", "missed_seconds") or 0.0)
        for item in vad_samples
    )
    timing_samples = [
        item for item in completed if (_number(sample_metrics(item), "alignment", "reference_words") or 0) > 0
    ]
    timing_denominator = sum(
        int(_number(sample_metrics(item), "alignment", "reference_words") or 0) for item in timing_samples
    )
    timing_violations = sum(
        int(_number(sample_metrics(item), "alignment", "timing_invariant_violation_count") or 0)
        for item in timing_samples
    )
    subtitle_samples = [
        item
        for item in completed
        if (_number(sample_metrics(item), "challenge", "subtitles", "cue_count") or 0) > 0
    ]
    subtitle_cues = sum(
        int(_number(sample_metrics(item), "challenge", "subtitles", "cue_count") or 0)
        for item in subtitle_samples
    )
    subtitle_timing_violations = sum(
        int(_number(sample_metrics(item), "challenge", "subtitles", "timing_violation_count") or 0)
        for item in subtitle_samples
    )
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
        "cpwer": (
            cp_errors / meeting_words if meeting_words else None,
            cp_errors,
            meeting_words,
            meeting_samples,
            sum(duration(item) for item in meeting_samples),
            True,
        ),
        "tcpwer": (
            tcp_errors / meeting_words if meeting_words else None,
            tcp_errors,
            meeting_words,
            meeting_samples,
            sum(duration(item) for item in meeting_samples),
            True,
        ),
        "vad_precision": (
            vad_true_positive_seconds / vad_hypothesis_seconds if vad_hypothesis_seconds > 0.0 else None,
            vad_true_positive_seconds,
            vad_hypothesis_seconds,
            vad_samples,
            vad_reference_seconds,
            True,
        ),
        "vad_recall": (
            vad_true_positive_seconds / vad_reference_seconds if vad_reference_seconds > 0.0 else None,
            vad_true_positive_seconds,
            vad_reference_seconds,
            vad_samples,
            vad_reference_seconds,
            True,
        ),
        "speech_deletion_rate": (
            vad_missed_seconds / vad_reference_seconds if vad_reference_seconds > 0.0 else None,
            vad_missed_seconds,
            vad_reference_seconds,
            vad_samples,
            vad_reference_seconds,
            True,
        ),
        "timing_invariant_violation_rate": (
            timing_violations / timing_denominator if timing_denominator else None,
            timing_violations,
            timing_denominator,
            timing_samples,
            sum(duration(item) for item in timing_samples),
            True,
        ),
        "subtitle_timing_violation_rate": (
            subtitle_timing_violations / subtitle_cues if subtitle_cues else None,
            subtitle_timing_violations,
            subtitle_cues,
            subtitle_samples,
            sum(duration(item) for item in subtitle_samples),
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


def metric_acceptance_issues(
    envelopes: Mapping[str, MetricEnvelope | Mapping[str, Any]],
) -> tuple[str, ...]:
    """Return fail-closed absolute-value gate failures for required metrics.

    Availability and acceptance are deliberately independent: a measured value
    can still fail its product quality bound, while a legacy v1 envelope has no
    authority to issue a v2 acceptance verdict.
    """

    issues: list[str] = []
    for name, value in sorted(envelopes.items()):
        if isinstance(value, MetricEnvelope):
            decision = value.policy_decision.value
            status = value.acceptance_status.value
            reason = value.acceptance_reason
        else:
            decision = str(value.get("policy_decision", "informational"))
            status = str(value.get("acceptance_status", "not_evaluated"))
            reason = value.get("acceptance_reason")
        if decision == MetricPolicyDecision.REQUIRED.value and status != MetricAcceptanceStatus.PASSED.value:
            issues.append(
                f"Required metric {name!r} acceptance is {status}: "
                f"{reason or 'no reason recorded'}"
            )
    return tuple(issues)


def execution_qualification_issues(
    samples: list[Any] | tuple[Any, ...],
    policy: QualificationPolicy,
    *,
    configuration: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Validate prerequisites that a numeric metric envelope cannot prove alone.

    A DER of 1.0 and a cpWER of 1.0 are valid numeric scorer outputs when no
    speaker hypotheses exist. They are useful diagnostics, but must never be
    mistaken for evidence that diarization actually ran.
    """

    required = {
        name for name, requirement in policy.required_metrics.items() if requirement.required
    }
    speaker_metrics = required & {"der", "jer", "cpwer", "tcpwer"}
    alignment_metrics = required & {
        "alignment_word_coverage",
        "alignment_word_timestamp_mae_seconds",
        "timing_invariant_violation_rate",
    }
    if not speaker_metrics and not alignment_metrics:
        return ()

    issues: list[str] = []
    transcriber: Mapping[str, Any] = {}
    if isinstance(configuration, Mapping):
        candidate = configuration.get("transcriber", {})
        if isinstance(candidate, Mapping):
            transcriber = candidate
    if not transcriber:
        issues.append(
            "Run configuration evidence is unavailable for required speaker/alignment metrics."
        )
    if speaker_metrics and transcriber:
        if transcriber.get("diarize") is not True:
            issues.append(
                "Speaker metrics require diarization, but the run configuration has diarize=false."
            )
        if not bool(transcriber.get("hf_token_configured")):
            issues.append(
                "Speaker metrics require HF_TOKEN, but the run configuration recorded no token."
            )
    if alignment_metrics and transcriber and transcriber.get("align_words") is not True:
        issues.append(
            "Alignment metrics require align_words=true in the product-challenge configuration."
        )

    def field(item: Any, name: str, default: Any = None) -> Any:
        if isinstance(item, Mapping):
            return item.get(name, default)
        return getattr(item, name, default)

    for sample in samples:
        if field(sample, "status") != "completed":
            continue
        metrics = field(sample, "metrics", {})
        if not isinstance(metrics, Mapping):
            continue
        sample_id = str(field(sample, "sample_id", "unknown"))
        diarization = metrics.get("diarization", {})
        meeting = metrics.get("meeting", {})
        alignment = metrics.get("alignment", {})
        diarization = diarization if isinstance(diarization, Mapping) else {}
        meeting = meeting if isinstance(meeting, Mapping) else {}
        alignment = alignment if isinstance(alignment, Mapping) else {}
        reference_speakers = max(
            int(diarization.get("reference_speaker_count", 0) or 0),
            int(meeting.get("reference_speakers", 0) or 0),
            int(field(sample, "expected_speakers", 0) or 0),
        )
        if speaker_metrics and reference_speakers >= 2:
            diarization_hypotheses = int(
                diarization.get("hypothesis_speaker_count", 0) or 0
            )
            meeting_hypotheses = int(meeting.get("hypothesis_speakers", 0) or 0)
            if diarization_hypotheses <= 0 or meeting_hypotheses <= 0:
                issues.append(
                    f"Multi-speaker sample {sample_id!r} has no speaker hypotheses; "
                    "DER/JER or cpWER/tcpWER=1.0 is a total-miss diagnostic, not PASS evidence."
                )
            if required & {"der", "jer"} and (
                diarization.get("scorer") != "pyannote.metrics"
                or diarization.get("scorer_status") != "measured"
            ):
                issues.append(
                    f"Multi-speaker sample {sample_id!r} lacks measured standard "
                    "pyannote.metrics DER/JER evidence."
                )
            if required & {"cpwer", "tcpwer"} and (
                meeting.get("scorer") != "MeetEval" or meeting.get("status") != "measured"
            ):
                issues.append(
                    f"Multi-speaker sample {sample_id!r} lacks measured MeetEval "
                    "cpWER/tcpWER evidence."
                )
        if (
            alignment_metrics
            and int(alignment.get("reference_words", 0) or 0) > 0
            and int(alignment.get("matched_words", 0) or 0) <= 0
        ):
            issues.append(
                f"Sample {sample_id!r} has reviewed words but no aligned hypothesis words."
            )
    return tuple(issues)


def _coverage(manifest: CorpusManifest, manifest_path: Path | str) -> dict[str, Any]:
    root = Path(manifest_path).expanduser().resolve().parent
    by_language: dict[str, dict[str, float | int]] = defaultdict(lambda: {"samples": 0, "audio_seconds": 0.0})
    by_split: dict[str, dict[str, float | int]] = defaultdict(lambda: {"samples": 0, "audio_seconds": 0.0})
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
    frozen_test_samples = 0
    test_samples = 0
    adjudicated_test_samples = 0
    license_record_samples = 0
    consent_record_samples = 0
    byte_size_samples = 0
    difficult_samples = 0
    double_annotated_difficult_samples = 0
    component_review_counts: Counter[str] = Counter()
    human_reviewed_reference_samples = 0
    frozen_test_reference_samples = 0
    stratum_groups: dict[str, set[str]] = defaultdict(set)
    stratum_speaker_groups: dict[str, set[str]] = defaultdict(set)
    stratum_samples: Counter[str] = Counter()
    stratum_seconds: defaultdict[str, float] = defaultdict(float)

    for sample in manifest.samples:
        source_group = sample.source_group_id or sample.audio_sha256
        by_language[sample.language]["samples"] += 1
        by_language[sample.language]["audio_seconds"] += sample.duration_seconds
        by_split[sample.split.value]["samples"] += 1
        by_split[sample.split.value]["audio_seconds"] += sample.duration_seconds
        groups_by_language[sample.language].add(source_group)
        groups_by_split[sample.split.value].add(source_group)
        independent_groups.add(source_group)
        if sample.license_record_id:
            license_record_samples += 1
        if sample.consent_record_id:
            consent_record_samples += 1
        if sample.audio_size_bytes is not None and sample.reference_size_bytes is not None:
            byte_size_samples += 1
        if sample.difficulty.value in {"hard", "extreme"}:
            difficult_samples += 1
            if sample.annotation and sample.annotation.secondary_annotator_id:
                double_annotated_difficult_samples += 1
        if sample.split.value == "test":
            test_samples += 1
            if sample.annotation and sample.annotation.state is AnnotationState.FROZEN:
                frozen_test_samples += 1
            if sample.annotation and (
                not sample.annotation.adjudication_required
                or (sample.annotation.adjudication_complete and sample.annotation.adjudicator_id)
            ):
                adjudicated_test_samples += 1
        sample_strata: set[str] = {
            f"language:{sample.language}",
            f"difficulty:{sample.difficulty.value}",
            f"speaker_count:{sample.expected_speakers or 0}",
            f"code_switch:{str(sample.contains_code_switching).lower()}",
            f"music:{str(sample.contains_music).lower()}",
        }
        for dimension in ("accent", "domain", "snr_bucket"):
            raw_value = sample.metadata.get(dimension)
            values = raw_value if isinstance(raw_value, list | tuple | set) else [raw_value]
            sample_strata.update(
                f"{dimension}:{str(value)}" for value in values if value is not None and str(value).strip()
            )
        overlap_ratio = sample.metadata.get("overlap_ratio")
        if isinstance(overlap_ratio, int | float) and not isinstance(overlap_ratio, bool):
            sample_strata.add(f"overlap:{str(float(overlap_ratio) > 0.0).lower()}")
        if sample.duration_seconds < 60.0:
            sample_strata.add("duration:under_1m")
        elif sample.duration_seconds < 600.0:
            sample_strata.add("duration:1m_to_10m")
        elif sample.duration_seconds < 3600.0:
            sample_strata.add("duration:10m_to_1h")
        else:
            sample_strata.add("duration:over_1h")
        sample_strata.update(f"tag:{tag}" for tag in sample.tags)
        for stratum in sample_strata:
            stratum_groups[stratum].add(source_group)
            stratum_speaker_groups[stratum].update(sample.speaker_group_ids)
            stratum_samples[stratum] += 1
            stratum_seconds[stratum] += sample.duration_seconds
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
        reference_trust = classify_reference_evidence(reference)
        if reference.text:
            text_samples += 1
        if reference.segments:
            segment_samples += 1
        segment_count += len(reference.segments)
        short_utterances += sum(
            1 for segment in reference.segments if segment.text.strip() and segment.end - segment.start <= 2.0
        )
        boundary_events += len(reference.boundary_events)
        silence_seconds += sum(
            max(0.0, item.end - item.start)
            for item in reference_trust.release_silence_regions
        )
        if reference_trust.timed_words_release_eligible:
            reviewed_words += len(reference_trust.timed_words)
        if (sample.expected_speakers or len(reference.speakers)) >= 2:
            diarization_seconds += sum(
                max(0.0, segment.end - segment.start) for segment in reference.segments if segment.speaker
            )
        required_speakers = sample.expected_speakers or len(reference.speakers)
        if required_speakers == 0 or len(sample.speaker_group_ids) >= required_speakers:
            speaker_group_complete_samples += 1
        challenge_counts.update(item.kind for item in reference.challenge_labels)
        if reference.provenance is not None:
            component_review_counts.update(reference.provenance.reviewed_components)
            human_reviewed = (
                reference.provenance.annotation_state in {"reviewed", "frozen"}
                and bool(reference.provenance.annotator_id)
                and bool(reference.provenance.reviewer_id)
                and reference.provenance.annotator_id != reference.provenance.reviewer_id
            )
            if human_reviewed:
                human_reviewed_reference_samples += 1
            if sample.split.value == "test" and (
                human_reviewed and reference.provenance.annotation_state == "frozen"
            ):
                frozen_test_reference_samples += 1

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
        "test_sample_count": test_samples,
        "frozen_test_sample_count": frozen_test_samples,
        "adjudicated_test_sample_count": adjudicated_test_samples,
        "license_record_sample_count": license_record_samples,
        "consent_record_sample_count": consent_record_samples,
        "byte_size_sample_count": byte_size_samples,
        "difficult_sample_count": difficult_samples,
        "double_annotated_difficult_sample_count": double_annotated_difficult_samples,
        "double_annotated_difficult_fraction": (
            double_annotated_difficult_samples / difficult_samples if difficult_samples else 0.0
        ),
        "reference_component_review_counts": dict(sorted(component_review_counts.items())),
        "human_reviewed_reference_sample_count": human_reviewed_reference_samples,
        "frozen_test_reference_sample_count": frozen_test_reference_samples,
        "supporting_artifacts_complete": all(
            (
                manifest.annotation_guide_path,
                manifest.annotation_guide_digest,
                manifest.normalization_policy_path,
                manifest.normalization_policy_digest,
                manifest.data_governance_path,
                manifest.data_governance_digest,
            )
        ),
        "strata": {
            key: StratumCoverage(
                name=key,
                recordings=len(stratum_groups[key]),
                samples=int(stratum_samples[key]),
                audio_seconds=round(stratum_seconds[key], 6),
                speaker_groups=len(stratum_speaker_groups[key]),
            ).to_dict()
            for key in sorted(stratum_samples)
        },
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
    if (
        policy.normalization_policy_digest
        and manifest.normalization_policy_digest != policy.normalization_policy_digest
    ):
        issues.append("Corpus and evaluation policy use different normalization policy digests.")
    if policy.annotation_guide_digest and manifest.annotation_guide_digest != policy.annotation_guide_digest:
        issues.append("Corpus and evaluation policy use different annotation-guide digests.")
    if (
        policy.data_governance_digest
        and manifest.data_governance_digest != policy.data_governance_digest
    ):
        issues.append("Corpus and evaluation policy use different data-governance digests.")
    if manifest.state is not CorpusState.FROZEN:
        issues.append("Release qualification requires a frozen corpus.")
    if bool(manifest.metadata.get("scaffolded")):
        issues.append("Scaffolded corpus cannot qualify a release.")
    if any(bool(sample.metadata.get("scaffolded")) for sample in manifest.samples):
        issues.append("Scaffolded samples cannot qualify a release.")
    if coverage["reviewed_sample_count"] != coverage["sample_count"]:
        issues.append("Every sample must have a reviewed or frozen annotation record.")
    if coverage["human_reviewed_reference_sample_count"] != coverage["sample_count"]:
        issues.append("Every reference requires independent human annotation and review provenance.")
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
    if bool(requirements.get("require_content_addressed_supporting_files", False)):
        if not coverage["supporting_artifacts_complete"]:
            issues.append(
                "PCQ release requires content-addressed annotation, normalization, and "
                "data-governance files."
            )
        if not manifest.corpus_revision or not manifest.frozen_at_utc:
            issues.append("PCQ release requires corpus_revision and frozen_at_utc provenance.")
    if bool(requirements.get("require_license_records", False)) and (
        coverage["license_record_sample_count"] != coverage["sample_count"]
    ):
        issues.append("Every sample requires a non-PII license_record_id.")
    if bool(requirements.get("require_consent_records", False)) and (
        coverage["consent_record_sample_count"] != coverage["sample_count"]
    ):
        issues.append("Every sample requires a non-PII consent_record_id.")
    if bool(requirements.get("require_sample_byte_sizes", False)) and (
        coverage["byte_size_sample_count"] != coverage["sample_count"]
    ):
        issues.append("Every sample requires declared audio/reference byte sizes.")
    if bool(requirements.get("require_frozen_test_annotations", False)) and (
        coverage["frozen_test_sample_count"] != coverage["test_sample_count"]
        or coverage["frozen_test_reference_sample_count"] != coverage["test_sample_count"]
    ):
        issues.append("Every test sample and reference must be frozen after independent review.")
    if bool(requirements.get("require_test_adjudication", False)) and (
        coverage["adjudicated_test_sample_count"] != coverage["test_sample_count"]
    ):
        issues.append("Every test disagreement must have completed adjudication provenance.")
    minimum_double_fraction = float(requirements.get("minimum_double_annotated_fraction", 0.0) or 0.0)
    if coverage["double_annotated_difficult_fraction"] < minimum_double_fraction:
        issues.append(
            "Difficult-material double-annotation fraction "
            f"{coverage['double_annotated_difficult_fraction']:.3f} is below "
            f"required {minimum_double_fraction:.3f}."
        )
    if bool(requirements.get("require_reference_component_reviews", False)):
        required_components = tuple(
            str(item) for item in requirements.get("required_reviewed_components", [])
        )
        for component in required_components:
            observed = int(coverage["reference_component_review_counts"].get(component, 0))
            if observed != coverage["sample_count"]:
                issues.append(
                    f"Reference component {component!r} is reviewed for {observed}/"
                    f"{coverage['sample_count']} samples."
                )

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

    required_strata = requirements.get("required_strata", {})
    if not isinstance(required_strata, dict):
        issues.append("required_strata policy field must be an object.")
    else:
        for name, requirement in sorted(required_strata.items()):
            observed = coverage["strata"].get(name, {})
            recordings = int(observed.get("recordings", 0))
            seconds = float(observed.get("audio_seconds", 0.0))
            minimum_recordings = int(requirement.get("minimum_recordings", 0))
            minimum_seconds = float(requirement.get("minimum_audio_seconds", 0.0))
            speaker_groups = int(observed.get("speaker_groups", 0))
            minimum_speaker_groups = int(requirement.get("minimum_speaker_groups", 0))
            if (
                recordings < minimum_recordings
                or seconds < minimum_seconds
                or speaker_groups < minimum_speaker_groups
            ):
                issues.append(
                    f"Stratum {name!r} coverage is {recordings} recordings/{seconds:g}s/"
                    f"{speaker_groups} speaker groups; required {minimum_recordings}/"
                    f"{minimum_seconds:g}s/{minimum_speaker_groups}."
                )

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
    "MetricAcceptanceStatus",
    "MetricPolicyDecision",
    "MetricRequirement",
    "QUALIFICATION_POLICY_SCHEMA_VERSION",
    "QualificationPolicy",
    "QualificationPolicyError",
    "SUPPORTED_CORPUS_REQUIREMENTS",
    "SUPPORTED_METRIC_NAMES",
    "StratumCoverage",
    "builtin_qualification_policy_paths",
    "build_metric_availability",
    "execution_qualification_issues",
    "load_builtin_qualification_policies",
    "load_qualification_policy",
    "metric_qualification_issues",
    "metric_acceptance_issues",
    "qualify_corpus",
    "resolve_qualification_policy_path",
]
