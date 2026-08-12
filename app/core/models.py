from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, cast


@dataclass(slots=True)
class TranscriptWord:
    start: float
    end: float
    word: str
    probability: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TranscriptSegment:
    id: int
    start: float
    end: float
    text: str
    speaker: str | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    words: list[TranscriptWord] = field(default_factory=list)
    quality_flags: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["words"] = [word.to_dict() for word in self.words]
        return data


@dataclass(slots=True)
class ChunkSpec:
    index: int
    start: float
    duration: float
    drop_overlap_before: float = 0.0
    source: str = "time"
    speech_window_index: int | None = None

    @property
    def end(self) -> float:
        return self.start + self.duration

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SpeechSilenceGap:
    """Internal silence interval that can be used as a safe split point."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SpeechWindow:
    """Padded external-VAD interval with its unpadded speech core."""

    start: float
    end: float
    speech_duration_seconds: float
    internal_silences: list[SpeechSilenceGap] = field(default_factory=list)
    source: str = "vad"
    window_id: str = ""
    source_window_ids: tuple[str, ...] = ()
    content_start: float | None = None
    content_end: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def effective_content_start(self) -> float:
        return self.start if self.content_start is None else self.content_start

    @property
    def effective_content_end(self) -> float:
        return self.end if self.content_end is None else self.content_end

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.window_id,
            "source_window_ids": list(self.source_window_ids),
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "content_start": self.effective_content_start,
            "content_end": self.effective_content_end,
            "left_padding": max(0.0, self.effective_content_start - self.start),
            "right_padding": max(0.0, self.end - self.effective_content_end),
            "speech_duration_seconds": self.speech_duration_seconds,
            "internal_silences": [gap.to_dict() for gap in self.internal_silences],
            "source": self.source,
        }


@dataclass(slots=True)
class SpeechWindowPlan:
    """Pre-transcription VAD analysis used by smart chunking."""

    enabled: bool
    sample_rate: int
    total_duration_seconds: float
    windows: list[SpeechWindow] = field(default_factory=list)
    raw_window_count: int = 0
    speech_duration_seconds: float = 0.0
    algorithm: str = "faster_whisper_vad"
    error: str | None = None

    @property
    def count(self) -> int:
        return len(self.windows)

    @property
    def speech_ratio(self) -> float | None:
        if self.total_duration_seconds <= 0:
            return None
        return round(self.speech_duration_seconds / self.total_duration_seconds, 4)

    @property
    def silence_ratio(self) -> float | None:
        ratio = self.speech_ratio
        return None if ratio is None else round(max(0.0, 1.0 - ratio), 4)

    def overlap_stats(self, start: float, end: float) -> tuple[int, float]:
        count = 0
        duration = 0.0
        for window in self.windows:
            overlap = max(0.0, min(end, window.end) - max(start, window.start))
            if overlap > 0:
                count += 1
                duration += overlap
        return count, round(duration, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "sample_rate": self.sample_rate,
            "total_duration_seconds": self.total_duration_seconds,
            "window_count": self.count,
            "raw_window_count": self.raw_window_count,
            "speech_duration_seconds": round(self.speech_duration_seconds, 3),
            "speech_ratio": self.speech_ratio,
            "silence_ratio": self.silence_ratio,
            "algorithm": self.algorithm,
            "error": self.error,
            "windows": [window.to_dict() for window in self.windows],
        }


@dataclass(slots=True)
class AudioQualityReport:
    duration_seconds: float
    speech_seconds: float | None = None
    silence_seconds: float | None = None
    mean_volume_db: float | None = None
    peak_volume_db: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    codec_name: str | None = None
    format_name: str | None = None
    bit_rate: int | None = None
    estimated_snr_db: float | None = None
    speech_ratio: float | None = None
    silence_ratio: float | None = None
    clipping_risk: bool = False
    low_volume_risk: bool = False
    risk_level: str = "unknown"
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AudioPreparationReport:
    enabled: bool
    source_path: str
    prepared_audio_path: str | None = None
    browser_media_path: str | None = None
    used_for_transcription: bool = False
    sample_rate: int | None = None
    channels: int | None = None
    filters: list[str] = field(default_factory=list)
    preview_format: str | None = None
    source_duration_seconds: float | None = None
    prepared_duration_seconds: float | None = None
    source_risk_level: str | None = None
    source_speech_ratio: float | None = None
    source_silence_ratio: float | None = None
    source_estimated_snr_db: float | None = None
    forensics_backend_used: str | None = None
    forensics_decision_reason: str | None = None
    forensics_processing_seconds: float | None = None
    pre_snr: float | None = None
    post_snr: float | None = None
    forensics_fallback_used: bool = False
    forensics_error: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RuntimeSettings:
    profile_name: str
    profile_description: str
    engine: str
    model_size: str
    language: str
    device: str
    compute_type: str
    batch_size: int
    beam_size: int
    best_of: int
    patience: float
    temperature: float
    vad_filter: bool
    vad_min_silence_duration_ms: int
    vad_threshold: float
    vad_min_speech_duration_ms: int
    vad_max_speech_duration_s: float
    vad_speech_pad_ms: int
    chunk_length_seconds: int
    chunk_overlap_seconds: int
    word_timestamps: bool
    condition_on_previous_text: bool
    initial_prompt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class QualityDecisionStatus(StrEnum):
    """Chunk-level ASR gate status used by the production ASR orchestrator."""

    PASS = "PASS"
    REVIEW_ONLY = "REVIEW_ONLY"
    NEEDS_RETRY = "NEEDS_RETRY"
    SILENCE_DROP = "SILENCE_DROP"
    MICRO_RESCUE_CANDIDATE = "MICRO_RESCUE_CANDIDATE"


class QualityGateSeverity(StrEnum):
    """Realtime quality-gate severity used for retry governance.

    PASS and REVIEW_ONLY are non-blocking. NEEDS_RETRY is a danger-level
    signal that may spend retry budget. SILENCE_DROP is reserved for probable
    hallucination on silence and does not trigger another expensive decode.
    """

    PASS = "PASS"
    REVIEW_ONLY = "REVIEW_ONLY"
    NEEDS_RETRY = "DANGER_RETRY"
    SILENCE_DROP = "SILENCE_DROP"
    MICRO_RESCUE_CANDIDATE = "MICRO_RESCUE_CANDIDATE"


class QualityIssueSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    DANGER = "danger"


@dataclass(slots=True)
class QualityIssue:
    """Single explainable signal produced by the anti-hallucination gate."""

    code: str
    severity: QualityIssueSeverity | str
    message: str
    score_delta: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = str(self.severity)
        return data


@dataclass(slots=True)
class ChunkQualityAudioFeatures:
    """Audio and context features available when scoring one ASR chunk."""

    chunk_index: int
    total_chunks: int
    chunk_start: float
    chunk_duration: float
    speech_window_count: int = 0
    speech_duration: float = 0.0
    expected_language: str | None = None
    previous_language: str | None = None
    expected_scripts: tuple[str, ...] = ()
    language_policy_source: str | None = None
    detected_language: str | None = None
    language_probability: float | None = None
    source: str = "unknown"

    @property
    def speech_ratio(self) -> float:
        if self.chunk_duration <= 0:
            return 0.0
        return max(0.0, min(1.0, self.speech_duration / self.chunk_duration))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["speech_ratio"] = round(self.speech_ratio, 4)
        return data


@dataclass(slots=True)
class QualityDecision:
    """Aggregated chunk-level decision returned by evaluate_chunk_quality()."""

    status: QualityDecisionStatus | str
    score: int
    severity: QualityGateSeverity | str = QualityGateSeverity.PASS
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    issues: list[QualityIssue] = field(default_factory=list)
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    detected_language: str | None = None
    language_probability: float | None = None
    word_count: int = 0
    words_per_second: float = 0.0
    chars_per_second: float = 0.0
    repetition_score: float = 0.0
    ngram_repetition_score: float = 0.0
    retry_recommended: bool = False
    silence_drop: bool = False
    danger_retry: bool = False
    review_only: bool = False
    retry_blocked_reason: str | None = None

    @property
    def is_clean(self) -> bool:
        return str(self.status) == QualityDecisionStatus.PASS.value and not any(
            issue.severity == QualityIssueSeverity.DANGER for issue in self.issues
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": str(self.status),
            "score": self.score,
            "severity": str(self.severity),
            "reasons": list(self.reasons),
            "flags": list(self.flags),
            "issues": [issue.to_dict() for issue in self.issues],
            "avg_logprob": self.avg_logprob,
            "no_speech_prob": self.no_speech_prob,
            "compression_ratio": self.compression_ratio,
            "detected_language": self.detected_language,
            "language_probability": self.language_probability,
            "word_count": self.word_count,
            "words_per_second": round(self.words_per_second, 4),
            "chars_per_second": round(self.chars_per_second, 4),
            "repetition_score": round(self.repetition_score, 4),
            "ngram_repetition_score": round(self.ngram_repetition_score, 4),
            "retry_recommended": self.retry_recommended,
            "silence_drop": self.silence_drop,
            "danger_retry": self.danger_retry,
            "review_only": self.review_only,
            "retry_blocked_reason": self.retry_blocked_reason,
        }


@dataclass(slots=True)
class RetryBudget:
    """Hard budget for realtime ASR escalation.

    The orchestrator owns this object for one job. It prevents a short file from
    exploding into many beam-search retries when primary decoding is already
    slower than target RTF.
    """

    max_chunk_retries: int
    max_job_retries: int
    used_job_retries: int = 0
    retry_only_danger: bool = True

    @property
    def exhausted(self) -> bool:
        return self.used_job_retries >= self.max_job_retries

    @property
    def remaining_job_retries(self) -> int:
        return max(0, self.max_job_retries - self.used_job_retries)

    def allow_retry(self, *, danger: bool, governor_active: bool) -> bool:
        if self.max_chunk_retries <= 0 or self.max_job_retries <= 0:
            return False
        if self.exhausted:
            return False
        if governor_active:
            return False
        return not (self.retry_only_danger and not danger)

    def consume(self, count: int = 1) -> None:
        self.used_job_retries = min(self.max_job_retries, self.used_job_retries + max(0, int(count)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {
            "remaining_job_retries": self.remaining_job_retries,
            "exhausted": self.exhausted,
        }


@dataclass(slots=True)
class RuntimeSpeedState:
    """Online RTF governor state for one transcription job."""

    target_rtf: float
    processed_audio_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    current_rtf: float = 0.0
    governor_active: bool = False
    activation_reason: str | None = None

    def update(
        self, *, processed_audio_seconds: float, elapsed_seconds: float, multiplier: float = 1.0
    ) -> None:
        self.processed_audio_seconds = max(0.0, float(processed_audio_seconds))
        self.elapsed_seconds = max(0.0, float(elapsed_seconds))
        self.current_rtf = (
            0.0 if self.processed_audio_seconds <= 0 else self.elapsed_seconds / self.processed_audio_seconds
        )
        threshold = max(0.01, self.target_rtf * max(0.1, float(multiplier)))
        if self.current_rtf > threshold:
            self.governor_active = True
            self.activation_reason = f"current_rtf={self.current_rtf:.3f} exceeded threshold={threshold:.3f}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_rtf": round(self.target_rtf, 6),
            "processed_audio_seconds": round(self.processed_audio_seconds, 4),
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "current_rtf": round(self.current_rtf, 6),
            "governor_active": self.governor_active,
            "activation_reason": self.activation_reason,
        }


@dataclass(slots=True)
class PipelineStageTimings:
    """Fine-grained timing telemetry for ML/backend bottleneck diagnosis."""

    probe_seconds: float = 0.0
    audio_prep_seconds: float = 0.0
    vad_seconds: float = 0.0
    chunking_seconds: float = 0.0
    audio_decode_seconds: float = 0.0
    language_probe_seconds: float = 0.0
    asr_primary_seconds: float = 0.0
    asr_retry_seconds: float = 0.0
    confidence_retry_seconds: float = 0.0
    postprocess_seconds: float = 0.0
    diarization_seconds: float = 0.0
    alignment_seconds: float = 0.0
    summary_seconds: float = 0.0
    export_seconds: float = 0.0
    micro_rescue_seconds: float = 0.0

    def add_from_chunk_stats(self, stats: dict[str, Any]) -> None:
        orchestrator = stats.get("orchestrator", {}) if isinstance(stats.get("orchestrator"), dict) else {}
        self.asr_primary_seconds += float(orchestrator.get("primary_inference_seconds", 0.0) or 0.0)
        self.asr_retry_seconds += float(orchestrator.get("retry_inference_seconds", 0.0) or 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {key: round(float(value), 4) for key, value in asdict(self).items()}


@dataclass(slots=True)
class ASRDecodeOptions:
    """Per-attempt decoding overrides passed to the ASR engine.

    The runtime settings remain the source of truth. These options only override
    a single chunk attempt, which keeps retries isolated and prevents state leaks
    between chunks.
    """

    strategy_name: str = "primary"
    temperature: float | None = None
    beam_size: int | None = None
    best_of: int | None = None
    patience: float | None = None
    condition_on_previous_text: bool | None = None
    initial_prompt: str | None = None
    vad_filter: bool | None = None
    language: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ASRAttemptResult:
    attempt_index: int
    strategy_name: str
    segments: list[TranscriptSegment]
    decision: QualityDecision
    detected_language: str | None
    language_probability: float | None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_index": self.attempt_index,
            "strategy_name": self.strategy_name,
            "segments": [segment.to_dict() for segment in self.segments],
            "decision": self.decision.to_dict(),
            "detected_language": self.detected_language,
            "language_probability": self.language_probability,
            "stats": self.stats,
        }


@dataclass(slots=True)
class ASRChunkResult:
    """Final selected output for one chunk after gate/retry arbitration."""

    segments: list[TranscriptSegment]
    detected_language: str | None
    language_probability: float | None
    stats: dict[str, Any]
    decision: QualityDecision
    attempts: list[ASRAttemptResult] = field(default_factory=list)
    dropped_as_silence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "segments": [segment.to_dict() for segment in self.segments],
            "detected_language": self.detected_language,
            "language_probability": self.language_probability,
            "stats": self.stats,
            "decision": self.decision.to_dict(),
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "dropped_as_silence": self.dropped_as_silence,
        }


@dataclass(slots=True)
class TargetLanguagePolicy:
    """File-level language policy used by realtime micro-rescue.

    It is intentionally soft: language drift is not deleted by default. The
    policy only helps identify short, low-confidence foreign-script fragments
    that are likely Whisper hallucinations inside a mostly single-language file.
    """

    file_language: str | None
    language_probability: float | None = None
    expected_scripts: tuple[str, ...] = ()
    min_language_probability: float = 0.68
    strict: bool = False

    @property
    def enabled(self) -> bool:
        return bool(self.file_language and self.file_language != "auto" and self.expected_scripts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"enabled": self.enabled}


@dataclass(slots=True)
class MicroRescueBudget:
    """Hard resource budget for surgical segment-level rescue.

    The budget is separate from the ASR chunk retry budget. It prevents the
    realtime profile from regressing into the old retry storm while still
    allowing one or two targeted fixes for short language-drift hallucinations.

    v4 adds a wall-clock budget because CPU Faster-Whisper can spend tens of
    seconds on a two-second rescue window. Audio-duration limits alone are not
    sufficient for realtime governance.
    """

    max_rescues_per_job: int
    max_total_audio_seconds: float
    max_segment_seconds: float
    max_wall_seconds: float = 15.0
    used_rescues: int = 0
    used_audio_seconds: float = 0.0
    used_wall_seconds: float = 0.0

    @property
    def remaining_rescues(self) -> int:
        return max(0, self.max_rescues_per_job - self.used_rescues)

    @property
    def wall_exhausted(self) -> bool:
        return self.used_wall_seconds >= self.max_wall_seconds

    @property
    def exhausted(self) -> bool:
        return (
            self.remaining_rescues <= 0
            or self.used_audio_seconds >= self.max_total_audio_seconds
            or self.wall_exhausted
        )

    def check_wall_time(self, elapsed: float = 0.0) -> bool:
        """Return True when another rescue is allowed under wall-clock budget."""

        if self.max_wall_seconds <= 0:
            return False
        projected = self.used_wall_seconds + max(0.0, float(elapsed))
        return projected < self.max_wall_seconds

    def allow(self, duration_seconds: float, *, expected_wall_seconds: float = 0.0) -> bool:
        duration = max(0.0, float(duration_seconds))
        if self.exhausted:
            return False
        if duration <= 0 or duration > self.max_segment_seconds:
            return False
        if self.used_audio_seconds + duration > self.max_total_audio_seconds:
            return False
        return self.check_wall_time(expected_wall_seconds)

    def consume(self, duration_seconds: float, *, wall_seconds: float = 0.0) -> None:
        self.used_rescues = min(self.max_rescues_per_job, self.used_rescues + 1)
        self.used_audio_seconds = min(
            self.max_total_audio_seconds,
            self.used_audio_seconds + max(0.0, float(duration_seconds)),
        )
        self.used_wall_seconds = min(
            self.max_wall_seconds,
            self.used_wall_seconds + max(0.0, float(wall_seconds)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_rescues_per_job": self.max_rescues_per_job,
            "max_total_audio_seconds": round(self.max_total_audio_seconds, 4),
            "max_segment_seconds": round(self.max_segment_seconds, 4),
            "max_wall_seconds": round(self.max_wall_seconds, 4),
            "used_rescues": self.used_rescues,
            "used_audio_seconds": round(self.used_audio_seconds, 4),
            "used_wall_seconds": round(self.used_wall_seconds, 4),
            "remaining_rescues": self.remaining_rescues,
            "wall_exhausted": self.wall_exhausted,
            "exhausted": self.exhausted,
        }


@dataclass(slots=True)
class MicroRescueCandidate:
    """One suspicious segment selected for in-memory micro-rescue."""

    segment_id: int
    start: float
    end: float
    text: str
    reasons: list[str] = field(default_factory=list)
    risk_score: int = 0
    dominant_script: str | None = None
    detected_language: str | None = None
    language_probability: float | None = None
    kind: str = "language_drift"
    vad_overlap_seconds: float | None = None
    vad_overlap_ratio: float | None = None
    chunk_tail_distance_seconds: float | None = None
    known_pattern: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "text_preview": self.text.strip()[:120],
            "reasons": list(self.reasons),
            "risk_score": self.risk_score,
            "dominant_script": self.dominant_script,
            "detected_language": self.detected_language,
            "language_probability": self.language_probability,
            "kind": self.kind,
            "vad_overlap_seconds": self.vad_overlap_seconds,
            "vad_overlap_ratio": self.vad_overlap_ratio,
            "chunk_tail_distance_seconds": self.chunk_tail_distance_seconds,
            "known_pattern": self.known_pattern,
        }


@dataclass(slots=True)
class MicroRescueDecision:
    """Result of one micro-rescue attempt."""

    segment_id: int
    status: str
    original_text: str
    rescue_text: str | None = None
    reason: str = "not_attempted"
    original_avg_logprob: float | None = None
    rescue_avg_logprob: float | None = None
    original_no_speech_prob: float | None = None
    rescue_no_speech_prob: float | None = None
    rescue_language: str | None = None
    rescue_language_probability: float | None = None
    inference_seconds: float = 0.0
    candidate: MicroRescueCandidate | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "status": self.status,
            "original_text_preview": self.original_text.strip()[:160],
            "rescue_text_preview": None if self.rescue_text is None else self.rescue_text.strip()[:160],
            "reason": self.reason,
            "original_avg_logprob": self.original_avg_logprob,
            "rescue_avg_logprob": self.rescue_avg_logprob,
            "original_no_speech_prob": self.original_no_speech_prob,
            "rescue_no_speech_prob": self.rescue_no_speech_prob,
            "rescue_language": self.rescue_language,
            "rescue_language_probability": self.rescue_language_probability,
            "inference_seconds": round(self.inference_seconds, 4),
            "candidate": None if self.candidate is None else self.candidate.to_dict(),
        }


@dataclass(slots=True)
class MicroRescueReport:
    """Aggregate telemetry for Realtime Quality Cascade v3."""

    enabled: bool
    candidates: int = 0
    attempted: int = 0
    replaced: int = 0
    dropped: int = 0
    rejected: int = 0
    skipped: int = 0
    skipped_due_to_budget: int = 0
    seconds_total: float = 0.0
    inference_seconds: float = 0.0
    budget: dict[str, Any] = field(default_factory=dict)
    target_language_policy: dict[str, Any] = field(default_factory=dict)
    items: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "candidates": self.candidates,
            "attempted": self.attempted,
            "replaced": self.replaced,
            "dropped": self.dropped,
            "rejected": self.rejected,
            "skipped": self.skipped,
            "skipped_due_to_budget": self.skipped_due_to_budget,
            "seconds_total": round(self.seconds_total, 4),
            "inference_seconds": round(self.inference_seconds, 4),
            "budget": self.budget,
            "target_language_policy": self.target_language_policy,
            "items": list(self.items),
        }


@dataclass(slots=True)
class HardwareResources:
    """Runtime hardware snapshot used by adaptive profile selection."""

    cuda_available: bool
    cuda_device_count: int
    cpu_count: int
    available_ram_bytes: int | None = None
    supported_compute_types: dict[str, list[str]] = field(default_factory=dict)
    cuda_name: str | None = None
    cuda_vram_total_mb: int | None = None
    cuda_vram_free_mb: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PipelineTelemetry:
    """Runtime telemetry collected by the production pipeline.

    This object is lightweight and does not require a ground-truth reference.
    It is safe to collect for normal transcription jobs because it only stores
    timestamps and aggregate counters.
    """

    processing_seconds: float
    audio_duration_seconds: float
    transcription_duration_seconds: float
    asr_inference_seconds_total: float
    rtf: float
    chunk_count: int
    model_size: str
    device: str
    compute_type: str
    engine: str
    stage_timings: dict[str, Any] = field(default_factory=dict)
    retry_budget: dict[str, Any] = field(default_factory=dict)
    speed_state: dict[str, Any] = field(default_factory=dict)
    micro_rescue: dict[str, Any] = field(default_factory=dict)
    repair: dict[str, Any] = field(default_factory=dict)
    alignment: dict[str, Any] = field(default_factory=dict)
    cpu_fast_path: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BenchmarkCaseResult:
    """Evaluation result for one benchmark case."""

    name: str
    profile: str
    smart_audio_prep: bool
    confidence_retry: bool
    model_size: str
    device: str
    compute_type: str
    wer: float | None
    cer: float | None
    rtf: float
    processing_seconds: float
    inference_seconds: float | None
    audio_duration_seconds: float
    quality_score: int | None
    retry_improvement: int | float | None
    output_files: dict[str, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BenchmarkReport:
    """Complete benchmark report for one input file."""

    input_file: str
    reference_file: str | None
    created_at_utc: str
    cases: list[BenchmarkCaseResult]
    cpu_fast_path_gate: dict[str, Any] = field(default_factory=dict)

    def best_by_wer(self) -> BenchmarkCaseResult | None:
        scored = [case for case in self.cases if case.wer is not None]
        return min(scored, key=lambda case: cast(float, case.wer)) if scored else None

    def best_by_rtf(self) -> BenchmarkCaseResult | None:
        completed = [
            case
            for case in self.cases
            if case.audio_duration_seconds > 0 and case.details.get("error") is None
        ]
        return min(completed, key=lambda case: case.rtf) if completed else None

    def to_dict(self) -> dict[str, Any]:
        best_wer = self.best_by_wer()
        best_rtf = self.best_by_rtf()

        return {
            "input_file": self.input_file,
            "reference_file": self.reference_file,
            "created_at_utc": self.created_at_utc,
            "best_by_wer": None if best_wer is None else best_wer.name,
            "best_by_rtf": None if best_rtf is None else best_rtf.name,
            "cases": [case.to_dict() for case in self.cases],
            "cpu_fast_path_gate": dict(self.cpu_fast_path_gate),
        }


@dataclass(slots=True)
class TranscriptResult:
    input_file: str
    source_stem: str
    total_duration: float
    detected_language: str
    language_probability: float | None
    profile_name: str
    model_size: str
    device: str
    compute_type: str
    segments: list[TranscriptSegment]
    settings: dict[str, Any]
    created_at_utc: str
    audio_quality: AudioQualityReport | None = None
    audio_preparation: AudioPreparationReport | None = None
    prepared_audio_path: str | None = None
    browser_media_path: str | None = None
    summary: dict[str, Any] | None = None
    pipeline_telemetry: PipelineTelemetry | None = None
    alignment_report: dict[str, Any] | None = None
    adaptive_strategy: dict[str, Any] | None = None

    def full_text(self, include_speakers: bool = False) -> str:
        lines: list[str] = []
        for seg in self.segments:
            text = seg.text.strip()
            if not text:
                continue
            if include_speakers and seg.speaker:
                lines.append(f"{seg.speaker}: {text}")
            else:
                lines.append(text)
        return "\n".join(lines).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_file": self.input_file,
            "source_stem": self.source_stem,
            "total_duration": self.total_duration,
            "detected_language": self.detected_language,
            "language_probability": self.language_probability,
            "profile_name": self.profile_name,
            "model_size": self.model_size,
            "device": self.device,
            "compute_type": self.compute_type,
            "settings": self.settings,
            "created_at_utc": self.created_at_utc,
            "audio_quality": None if self.audio_quality is None else self.audio_quality.to_dict(),
            "audio_preparation": None if self.audio_preparation is None else self.audio_preparation.to_dict(),
            "prepared_audio_path": self.prepared_audio_path,
            "browser_media_path": self.browser_media_path,
            "summary": self.summary,
            "pipeline_telemetry": None
            if self.pipeline_telemetry is None
            else self.pipeline_telemetry.to_dict(),
            "alignment_report": self.alignment_report,
            "adaptive_strategy": self.adaptive_strategy,
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass(slots=True)
class OutputPaths:
    base_dir: Path
    txt_path: Path
    txt_timestamps_path: Path
    srt_path: Path
    vtt_path: Path
    ass_path: Path
    csv_path: Path
    json_path: Path
    markdown_path: Path
    html_path: Path
    lrc_path: Path
    docx_path: Path
    partial_txt_path: Path
    partial_txt_timestamps_path: Path
    checkpoints_dir: Path
    manifest_path: Path

    def final_files(self) -> dict[str, Path]:
        return {
            "txt": self.txt_path,
            "txt_timestamps": self.txt_timestamps_path,
            "srt": self.srt_path,
            "vtt": self.vtt_path,
            "ass": self.ass_path,
            "csv": self.csv_path,
            "json": self.json_path,
            "markdown": self.markdown_path,
            "html": self.html_path,
            "lrc": self.lrc_path,
            "docx": self.docx_path,
        }
