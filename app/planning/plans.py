from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from app.core.resource_contract import ExecutionResourceContract
from app.planning.facts import AudioFacts, HardwareFacts
from app.planning.intent import TranscriptionIntent
from app.segmentation.contracts import SegmentationOwner

PLAN_VERSION = "7"
PLANNER_VERSION = "execution-planner-v7"


@dataclass(frozen=True, slots=True)
class ModelPlan:
    requested_profile: str
    selected_profile: str
    model_name: str
    device: str
    compute_type: str
    engine: str
    batch_size: int
    cpu_threads: int
    num_workers: int

    @property
    def identity(self) -> str:
        """Stable model/runtime identity used by resume validation."""

        return ":".join(
            (
                self.model_name,
                self.device,
                self.compute_type,
                self.engine,
            )
        )


@dataclass(frozen=True, slots=True)
class ResourceAdmissionPlan:
    policy_version: str
    status: str
    requested_model_name: str
    requested_device: str
    requested_compute_type: str
    requested_engine: str
    requested_batch_size: int
    effective_model_name: str
    effective_device: str
    effective_compute_type: str
    effective_engine: str
    effective_batch_size: int
    total_vram_mb: int | None
    free_vram_mb: int | None
    estimated_required_vram_mb: int | None
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CpuFastPathPlan:
    """Immutable admission and tuning decisions for CPU Adaptive Fast Path v1.1."""

    requested: bool
    enabled: bool
    disabled_reason: str | None
    primary_beam_size: int
    retry_beam_size: int
    retry_best_of: int
    superchunk_target_seconds: float
    superchunk_max_seconds: float
    superchunk_max_gap_seconds: float
    language_probe_enabled: bool
    language_probe_seconds: float
    language_probe_min_probability: float
    language_pinning_enabled: bool
    max_in_memory_mb: int
    min_free_ram_mb: int
    hallucination_rescue_enabled: bool


@dataclass(frozen=True, slots=True)
class PreparationPlan:
    decode_required: bool
    smart_audio_prep: bool
    normalize_audio: bool
    noise_reduction: bool
    neural_noise_reduction: bool
    remove_silence: bool
    target_sample_rate: int
    target_channels: int
    forensics_backend: str
    create_browser_preview: bool


@dataclass(frozen=True, slots=True)
class SegmentationPlan:
    owner: SegmentationOwner
    fallback_owner: SegmentationOwner
    external_vad_enabled: bool
    internal_asr_vad_enabled: bool
    target_chunk_seconds: int
    max_chunk_seconds: float
    overlap_seconds: int
    speech_padding_seconds: float
    vad_threshold: float
    min_speech_duration_ms: int
    min_silence_duration_ms: int
    compact_chunking_enabled: bool
    compact_merge_gap_seconds: float
    compact_max_chunk_seconds: float
    compact_min_chunk_seconds: float
    in_memory_chunks_enabled: bool


@dataclass(frozen=True, slots=True)
class DecodingPlan:
    language: str
    beam_size: int
    best_of: int
    patience: float
    temperature: float
    condition_on_previous_text: bool
    word_timestamps: bool
    initial_prompt_policy: str
    initial_prompt: str | None
    dynamic_language_policy: bool
    language_window_size: int
    language_window_min_probability: float


@dataclass(frozen=True, slots=True)
class RepairPlan:
    repair_policy_version: str
    confidence_retry_enabled: bool
    confidence_retry_max_segments: int
    confidence_retry_padding_seconds: float
    confidence_retry_min_improvement: int
    confidence_retry_beam_size: int | None
    realtime_confidence_retry_budget: int
    quality_cascade_enabled: bool
    target_rtf: float
    throttle_after_chunks: int
    rtf_governor_multiplier: float
    primary_beam_size: int
    primary_best_of: int
    escalation_beam_size: int
    escalation_best_of: int
    max_chunk_retries_per_chunk: int
    max_chunk_retries_per_job: int
    max_language_retries: int
    max_total_repair_attempts: int
    retry_only_danger: bool
    micro_rescue_enabled: bool
    max_slice_repairs: int
    max_extra_decode_seconds: float
    micro_rescue_max_segment_seconds: float
    max_repair_wall_seconds: float
    micro_rescue_padding_before_seconds: float
    micro_rescue_padding_after_seconds: float
    micro_rescue_beam_size: int
    micro_rescue_best_of: int
    micro_rescue_temperature: float
    micro_rescue_min_score_improvement: int


@dataclass(frozen=True, slots=True)
class EnrichmentPlan:
    whisperx_alignment: bool
    diarization: bool
    speaker_assignment: bool
    min_speakers: int | None
    max_speakers: int | None
    summary: bool
    chapters: bool
    action_items: bool
    keywords: bool


@dataclass(frozen=True, slots=True)
class PersistencePlan:
    resume_enabled: bool
    checkpoint_interval_chunks: int
    export_formats: tuple[str, ...]
    save_plan_artifact: bool
    save_metrics: bool


@dataclass(frozen=True, slots=True)
class ExecutionDeviation:
    stage: str
    reason: str
    original_value: str
    effective_value: str


@dataclass(frozen=True, slots=True)
class ResolvedExecutionPlan:
    """Complete immutable execution decision for one durable job run."""

    plan_version: str
    planner_version: str
    input_fingerprint: str
    audio_facts: AudioFacts
    hardware_facts: HardwareFacts
    intent: TranscriptionIntent
    model: ModelPlan
    preparation: PreparationPlan
    segmentation: SegmentationPlan
    decoding: DecodingPlan
    repair: RepairPlan
    enrichment: EnrichmentPlan
    persistence: PersistencePlan
    decision_reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    cpu_fast_path: CpuFastPathPlan | None = None
    resource_admission: ResourceAdmissionPlan | None = None
    resource_contract: ExecutionResourceContract | None = None
    plan_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # Older plans did not contain this field. Preserve their exact hash
        # projection when reading them; never silently rewrite old checkpoints.
        if self.resource_contract is None:
            payload.pop("resource_contract")
        else:
            payload["resource_contract"] = self.resource_contract.to_dict()
        return payload

    def without_hash(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload.pop("plan_hash", None)
        return payload

    def with_hash(self, plan_hash: str) -> ResolvedExecutionPlan:
        return replace(self, plan_hash=plan_hash)
