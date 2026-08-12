from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from app.core.models import ASRDecodeOptions, TranscriptSegment, TranscriptWord


class RepairOutcome(StrEnum):
    ACCEPTED = "accepted"
    CONFIRMED_SILENCE = "confirmed_silence"
    NEEDS_CHUNK_REPAIR = "needs_chunk_repair"
    NEEDS_SLICE_REPAIR = "needs_slice_repair"
    NEEDS_LANGUAGE_RETRY = "needs_language_retry"
    REVIEW_REQUIRED = "review_required"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"
    FAILED = "failed"


class RepairAction(StrEnum):
    PRIMARY_DECODE = "primary_decode"
    BASELINE_EVALUATION = "baseline_evaluation"
    CHUNK_RETRY = "chunk_retry"
    LANGUAGE_RETRY = "language_retry"
    SLICE_REPAIR = "slice_repair"
    ACCEPT = "accept"
    CONFIRM_SILENCE = "confirm_silence"
    REVIEW = "review"
    SKIP = "skip"


class RepairReason(StrEnum):
    NONE = "none"
    LOW_CONFIDENCE = "low_confidence"
    HIGH_NO_SPEECH_PROBABILITY = "high_no_speech_probability"
    REPETITION = "repetition"
    HALLUCINATION_PATTERN = "hallucination_pattern"
    LANGUAGE_UNCERTAINTY = "language_uncertainty"
    EMPTY_WITH_EXPECTED_SPEECH = "empty_with_expected_speech"
    TIMESTAMP_ANOMALY = "timestamp_anomaly"
    LOCALIZED_DEFECT = "localized_defect"
    BOUNDARY_DEFECT = "boundary_defect"
    CONFIRMED_SILENCE = "confirmed_silence"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"
    EXECUTION_FAILED = "execution_failed"
    NATURAL_REPETITION = "natural_repetition"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    EXPECTED_UTILITY_TOO_LOW = "expected_utility_too_low"
    EQUIVALENT_CANDIDATE = "equivalent_candidate"


class RepairEvidenceCategory(StrEnum):
    DECODER_LOOP = "decoder_loop"
    ACOUSTIC_UNCERTAINTY = "acoustic_uncertainty"
    POSSIBLE_DELETION = "possible_deletion"
    BOUNDARY_DAMAGE = "boundary_damage"
    LANGUAGE_INSTABILITY = "language_instability"
    CONFIRMED_SILENCE = "confirmed_silence"
    NATURAL_REPETITION = "natural_repetition"
    PUNCTUATION_ONLY = "punctuation_only"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    HALLUCINATION_RISK = "hallucination_risk"


class RepairDisposition(StrEnum):
    ACCEPT_PRIMARY = "accept_primary"
    REVIEW_ONLY = "review_only"
    RETRY_CHUNK = "retry_chunk"
    RETRY_SLICE = "retry_slice"
    RETRY_LANGUAGE = "retry_language"
    CONFIRM_SILENCE = "confirm_silence"


class TranscriptQualityState(StrEnum):
    COMPLETED = "completed"
    NO_SPEECH_CONFIRMED = "no_speech_confirmed"
    PARTIAL = "partial"
    REVIEW_REQUIRED = "review_required"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class RepairEvidence:
    speech_expected: bool
    text_present: bool
    avg_logprob: float | None
    no_speech_probability: float | None
    compression_ratio: float | None
    repetition_ratio: float
    language_probability: float | None
    token_count: int
    duration_seconds: float
    quality_score: int
    expected_language: str | None = None
    detected_language: str | None = None
    hallucination_flags: tuple[str, ...] = ()
    timestamp_flags: tuple[str, ...] = ()
    boundary_flags: tuple[str, ...] = ()
    quality_flags: tuple[str, ...] = ()
    evidence_version: str = "repair-evidence-v2"
    categories: tuple[str, ...] = ()
    decoder_loop_score: float = 0.0
    natural_repetition_score: float = 0.0
    unigram_repetition_ratio: float = 0.0
    repeated_ngram_ratio: float = 0.0
    repeated_span_ratio: float = 0.0
    context_progression_ratio: float = 0.0
    lexical_diversity: float = 0.0
    max_cycle_repetitions: int = 0
    cycle_token_count: int = 0
    repeated_cycle: tuple[str, ...] = ()
    independent_signal_count: int = 0
    supporting_signals: tuple[str, ...] = ()
    opposing_signals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RepairEvidence:
        return cls(
            speech_expected=bool(payload.get("speech_expected", False)),
            text_present=bool(payload.get("text_present", False)),
            avg_logprob=_optional_float(payload.get("avg_logprob")),
            no_speech_probability=_optional_float(payload.get("no_speech_probability")),
            compression_ratio=_optional_float(payload.get("compression_ratio")),
            repetition_ratio=float(payload.get("repetition_ratio", 0.0) or 0.0),
            language_probability=_optional_float(payload.get("language_probability")),
            token_count=max(0, int(payload.get("token_count", 0) or 0)),
            duration_seconds=max(0.0, float(payload.get("duration_seconds", 0.0) or 0.0)),
            quality_score=max(0, min(100, int(payload.get("quality_score", 0) or 0))),
            expected_language=_optional_str(payload.get("expected_language")),
            detected_language=_optional_str(payload.get("detected_language")),
            hallucination_flags=tuple(str(item) for item in payload.get("hallucination_flags", ())),
            timestamp_flags=tuple(str(item) for item in payload.get("timestamp_flags", ())),
            boundary_flags=tuple(str(item) for item in payload.get("boundary_flags", ())),
            quality_flags=tuple(str(item) for item in payload.get("quality_flags", ())),
            evidence_version=str(payload.get("evidence_version", "repair-evidence-v1")),
            categories=tuple(str(item) for item in payload.get("categories", ())),
            decoder_loop_score=float(payload.get("decoder_loop_score", 0.0) or 0.0),
            natural_repetition_score=float(
                payload.get("natural_repetition_score", 0.0) or 0.0
            ),
            unigram_repetition_ratio=float(
                payload.get("unigram_repetition_ratio", payload.get("repetition_ratio", 0.0))
                or 0.0
            ),
            repeated_ngram_ratio=float(payload.get("repeated_ngram_ratio", 0.0) or 0.0),
            repeated_span_ratio=float(payload.get("repeated_span_ratio", 0.0) or 0.0),
            context_progression_ratio=float(
                payload.get("context_progression_ratio", 0.0) or 0.0
            ),
            lexical_diversity=float(payload.get("lexical_diversity", 0.0) or 0.0),
            max_cycle_repetitions=max(
                0, int(payload.get("max_cycle_repetitions", 0) or 0)
            ),
            cycle_token_count=max(0, int(payload.get("cycle_token_count", 0) or 0)),
            repeated_cycle=tuple(str(item) for item in payload.get("repeated_cycle", ())),
            independent_signal_count=max(
                0, int(payload.get("independent_signal_count", 0) or 0)
            ),
            supporting_signals=tuple(
                str(item) for item in payload.get("supporting_signals", ())
            ),
            opposing_signals=tuple(
                str(item) for item in payload.get("opposing_signals", ())
            ),
        )


@dataclass(frozen=True, slots=True)
class RepairCandidate:
    candidate_id: str
    parent_candidate_id: str | None
    chunk_id: str
    action: RepairAction
    reason: RepairReason
    outcome: RepairOutcome
    audio_start: float
    audio_end: float
    model_identity: str
    decode_options_hash: str
    language: str | None
    language_probability: float | None
    segments: tuple[TranscriptSegment, ...]
    evidence: RepairEvidence
    processing_seconds: float
    extra_audio_seconds: float
    attempt_index: int
    strategy_name: str

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.audio_end - self.audio_start)

    def to_dict(self, *, include_segments: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "parent_candidate_id": self.parent_candidate_id,
            "chunk_id": self.chunk_id,
            "action": self.action.value,
            "reason": self.reason.value,
            "outcome": self.outcome.value,
            "audio_start": round(self.audio_start, 4),
            "audio_end": round(self.audio_end, 4),
            "duration_seconds": round(self.duration_seconds, 4),
            "model_identity": self.model_identity,
            "decode_options_hash": self.decode_options_hash,
            "language": self.language,
            "language_probability": self.language_probability,
            "evidence": self.evidence.to_dict(),
            "processing_seconds": round(self.processing_seconds, 4),
            "extra_audio_seconds": round(self.extra_audio_seconds, 4),
            "attempt_index": self.attempt_index,
            "strategy_name": self.strategy_name,
            "segment_count": len(self.segments),
            "text_preview": " ".join(segment.text.strip() for segment in self.segments)[:240],
        }
        if include_segments:
            payload["segments"] = [segment.to_dict() for segment in self.segments]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RepairCandidate:
        return cls(
            candidate_id=str(payload["candidate_id"]),
            parent_candidate_id=_optional_str(payload.get("parent_candidate_id")),
            chunk_id=str(payload["chunk_id"]),
            action=RepairAction(str(payload["action"])),
            reason=RepairReason(str(payload["reason"])),
            outcome=RepairOutcome(str(payload["outcome"])),
            audio_start=float(payload.get("audio_start", 0.0) or 0.0),
            audio_end=float(payload.get("audio_end", 0.0) or 0.0),
            model_identity=str(payload.get("model_identity", "")),
            decode_options_hash=str(payload.get("decode_options_hash", "")),
            language=_optional_str(payload.get("language")),
            language_probability=_optional_float(payload.get("language_probability")),
            segments=tuple(_segment_from_dict(item) for item in payload.get("segments", ())),
            evidence=RepairEvidence.from_dict(dict(payload.get("evidence", {}))),
            processing_seconds=max(0.0, float(payload.get("processing_seconds", 0.0) or 0.0)),
            extra_audio_seconds=max(0.0, float(payload.get("extra_audio_seconds", 0.0) or 0.0)),
            attempt_index=max(1, int(payload.get("attempt_index", 1) or 1)),
            strategy_name=str(payload.get("strategy_name", "restored_repair_candidate")),
        )


@dataclass(frozen=True, slots=True)
class RepairInstruction:
    chunk_id: str
    action: RepairAction
    reason: RepairReason
    strategy_name: str
    parent_candidate_id: str
    audio_start: float
    audio_end: float
    temperature: float | None = None
    beam_size: int | None = None
    best_of: int | None = None
    patience: float | None = None
    condition_on_previous_text: bool | None = None
    initial_prompt: str | None = None
    vad_filter: bool | None = None
    language: str | None = None
    expected_utility: float | None = None
    policy_decision_id: str | None = None
    authorization_explanation: str | None = None

    @property
    def audio_seconds(self) -> float:
        return max(0.0, self.audio_end - self.audio_start)

    @property
    def instruction_id(self) -> str:
        """Stable identity used to make repair execution idempotent on resume."""

        payload = {
            "chunk_id": self.chunk_id,
            "action": self.action.value,
            "reason": self.reason.value,
            "strategy_name": self.strategy_name,
            "audio_start": round(self.audio_start, 6),
            "audio_end": round(self.audio_end, 6),
            "decode_options": self.to_decode_options().to_dict(),
            "policy_decision_id": self.policy_decision_id,
            "expected_utility": (
                None if self.expected_utility is None else round(self.expected_utility, 6)
            ),
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_decode_options(self) -> ASRDecodeOptions:
        return ASRDecodeOptions(
            strategy_name=self.strategy_name,
            temperature=self.temperature,
            beam_size=self.beam_size,
            best_of=self.best_of,
            patience=self.patience,
            condition_on_previous_text=self.condition_on_previous_text,
            initial_prompt=self.initial_prompt,
            vad_filter=self.vad_filter,
            language=self.language,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["action"] = self.action.value
        payload["reason"] = self.reason.value
        payload["audio_seconds"] = round(self.audio_seconds, 4)
        return payload


@dataclass(frozen=True, slots=True)
class RepairPolicyDecision:
    decision_id: str
    policy_version: str
    detector_version: str
    chunk_id: str
    candidate_id: str
    effective_disposition: RepairDisposition
    legacy_disposition: RepairDisposition
    reason: RepairReason
    categories: tuple[str, ...]
    supporting_signals: tuple[str, ...]
    opposing_signals: tuple[str, ...]
    independent_signal_count: int
    expected_quality_gain: float
    expected_decode_cost: float
    harmful_change_risk: float
    opportunity_cost: float
    expected_utility: float
    authorized: bool
    shadow_disagreement: bool
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["effective_disposition"] = self.effective_disposition.value
        payload["legacy_disposition"] = self.legacy_disposition.value
        payload["reason"] = self.reason.value
        return payload


@dataclass(frozen=True, slots=True)
class RepairBudgetLimits:
    max_chunk_repairs: int
    max_slice_repairs: int
    max_language_retries: int
    max_attempts_per_chunk: int
    max_attempts_per_job: int
    max_extra_audio_seconds: float
    max_wall_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RepairBudgetSnapshot:
    attempts_used: int
    chunk_repairs_used: int
    slice_repairs_used: int
    language_retries_used: int
    extra_audio_seconds_used: float
    wall_seconds_used: float
    reservations_active: int
    attempts_per_chunk: tuple[tuple[str, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts_used": self.attempts_used,
            "chunk_repairs_used": self.chunk_repairs_used,
            "slice_repairs_used": self.slice_repairs_used,
            "language_retries_used": self.language_retries_used,
            "extra_audio_seconds_used": round(self.extra_audio_seconds_used, 4),
            "wall_seconds_used": round(self.wall_seconds_used, 4),
            "reservations_active": self.reservations_active,
            "attempts_per_chunk": dict(self.attempts_per_chunk),
        }


@dataclass(frozen=True, slots=True)
class RepairReservation:
    reservation_id: str
    chunk_id: str
    action: RepairAction
    reason: RepairReason
    audio_seconds: float
    budget_before: RepairBudgetSnapshot


@dataclass(frozen=True, slots=True)
class RepairAuthorization:
    allowed: bool
    reservation: RepairReservation | None = None
    blocked_reason: str | None = None
    existing_candidate_id: str | None = None


@dataclass(frozen=True, slots=True)
class RepairLedgerEntry:
    sequence: int
    chunk_id: str
    action: RepairAction
    reason: RepairReason
    candidate_id: str | None
    parent_candidate_id: str | None
    budget_before: RepairBudgetSnapshot
    budget_after: RepairBudgetSnapshot
    accepted: bool
    outcome: RepairOutcome
    explanation: str
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "chunk_id": self.chunk_id,
            "action": self.action.value,
            "reason": self.reason.value,
            "candidate_id": self.candidate_id,
            "parent_candidate_id": self.parent_candidate_id,
            "budget_before": self.budget_before.to_dict(),
            "budget_after": self.budget_after.to_dict(),
            "accepted": self.accepted,
            "outcome": self.outcome.value,
            "explanation": self.explanation,
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True, slots=True)
class RepairSelection:
    selected: RepairCandidate
    candidates: tuple[RepairCandidate, ...]
    final_outcome: RepairOutcome
    explanation: str
    candidate_equivalence: str = "exactly_equivalent"
    material_improvement: bool = False
    improvement_signals: tuple[str, ...] = ()


@dataclass(slots=True)
class RepairReport:
    policy_version: str
    primary_candidates: int = 0
    extra_decode_attempts: int = 0
    chunk_repairs: int = 0
    slice_repairs: int = 0
    language_retries: int = 0
    confirmed_silence: int = 0
    review_required: int = 0
    budget_exhausted: int = 0
    accepted_repairs: int = 0
    rejected_repairs: int = 0
    harmful_repairs: int = 0
    budget: dict[str, Any] = field(default_factory=dict)
    ledger_hash: str = ""
    completed_candidate_ids: list[str] = field(default_factory=list)
    accepted_candidates: dict[str, str] = field(default_factory=dict)
    final_outcomes: dict[str, str] = field(default_factory=dict)
    candidate_summaries: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    evidence_version: str = "repair-evidence-v2"
    detector_version: str = "repair-repetition-detector-v2"
    comparator_version: str = "repair-candidate-comparator-v3"
    event_schema_version: int = 1
    policy_decisions: list[dict[str, Any]] = field(default_factory=list)
    repair_events: list[dict[str, Any]] = field(default_factory=list)
    policy_triggered_repairs: int = 0
    policy_suppressed_repairs: int = 0
    natural_repetition_suppressed: int = 0
    shadow_disagreements: int = 0
    equivalent_retry_candidates: int = 0
    no_op_retry_attempts: int = 0
    material_retry_candidates: int = 0
    expected_utility_blocks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _segment_from_dict(payload: dict[str, Any]) -> TranscriptSegment:
    words = [
        TranscriptWord(
            start=float(item.get("start", 0.0) or 0.0),
            end=float(item.get("end", 0.0) or 0.0),
            word=str(item.get("word", "")),
            probability=_optional_float(item.get("probability")),
        )
        for item in payload.get("words", ())
    ]
    return TranscriptSegment(
        id=int(payload.get("id", 0) or 0),
        start=float(payload.get("start", 0.0) or 0.0),
        end=float(payload.get("end", 0.0) or 0.0),
        text=str(payload.get("text", "")),
        speaker=_optional_str(payload.get("speaker")),
        avg_logprob=_optional_float(payload.get("avg_logprob")),
        no_speech_prob=_optional_float(payload.get("no_speech_prob")),
        compression_ratio=_optional_float(payload.get("compression_ratio")),
        words=words,
        quality_flags=[str(item) for item in payload.get("quality_flags", ())],
    )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)
