from __future__ import annotations

import argparse
import math
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

PROFILE_NAMES = ("auto", "max_quality", "balanced", "realtime_quality", "balanced_batch", "long_cpu", "draft")
ENGINE_NAMES = ("standard", "batched")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value is not None else default


def _env_optional_str(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _env_optional_int(name: str) -> int | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def _env_optional_float(name: str) -> float | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return float(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized == "":
        return default
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {value}")


def _env_tuple(name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _env_optional_bool(name: str) -> bool | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return _env_bool(name, False)


@dataclass(frozen=True, slots=True)
class ProfileDefinition:
    name: str
    description: str
    default_device: str
    cpu_model_size: str
    cuda_model_size: str
    cpu_compute_priority: tuple[str, ...]
    cuda_compute_priority: tuple[str, ...]
    engine: str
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

    def model_for_device(self, device: str) -> str:
        return self.cuda_model_size if device == "cuda" else self.cpu_model_size

    def compute_priority_for_device(self, device: str) -> tuple[str, ...]:
        return self.cuda_compute_priority if device == "cuda" else self.cpu_compute_priority


PROFILE_DEFINITIONS: dict[str, ProfileDefinition] = {
    "auto": ProfileDefinition(
        name="auto",
        description="Adaptive mode. Numen Script selects the best profile from audio quality, duration, and hardware.",
        default_device="auto",
        cpu_model_size="medium",
        cuda_model_size="large-v3",
        cpu_compute_priority=("int8", "float32", "auto"),
        cuda_compute_priority=("float16", "int8_float16", "int8", "auto"),
        engine="standard",
        batch_size=1,
        beam_size=5,
        best_of=5,
        patience=1.0,
        temperature=0.0,
        vad_filter=True,
        vad_min_silence_duration_ms=500,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=250,
        vad_max_speech_duration_s=45.0,
        vad_speech_pad_ms=400,
        chunk_length_seconds=900,
        chunk_overlap_seconds=2,
        word_timestamps=False,
        condition_on_previous_text=False,
    ),
    "max_quality": ProfileDefinition(
        name="max_quality",
        description="Максимальное качество. GPU: large-v3/float16, CPU: large-v3/int8 fallback.",
        default_device="auto",
        cpu_model_size="large-v3",
        cuda_model_size="large-v3",
        cpu_compute_priority=("int8", "float32", "auto"),
        cuda_compute_priority=("float16", "int8_float16", "int8", "auto"),
        engine="standard",
        batch_size=1,
        beam_size=5,
        best_of=5,
        patience=1.0,
        temperature=0.0,
        vad_filter=True,
        vad_min_silence_duration_ms=500,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=250,
        vad_max_speech_duration_s=45.0,
        vad_speech_pad_ms=400,
        chunk_length_seconds=900,
        chunk_overlap_seconds=2,
        word_timestamps=False,
        condition_on_previous_text=False,
    ),
    "balanced": ProfileDefinition(
        name="balanced",
        description="Сбалансированный режим. GPU: large-v3/float16, CPU: medium/int8.",
        default_device="auto",
        cpu_model_size="medium",
        cuda_model_size="large-v3",
        cpu_compute_priority=("int8", "float32", "auto"),
        cuda_compute_priority=("float16", "int8_float16", "int8", "auto"),
        engine="standard",
        batch_size=1,
        beam_size=5,
        best_of=5,
        patience=1.0,
        temperature=0.0,
        vad_filter=True,
        vad_min_silence_duration_ms=500,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=250,
        vad_max_speech_duration_s=45.0,
        vad_speech_pad_ms=400,
        chunk_length_seconds=900,
        chunk_overlap_seconds=2,
        word_timestamps=False,
        condition_on_previous_text=False,
    ),
    "realtime_quality": ProfileDefinition(
        name="realtime_quality",
        description=(
            "Realtime Quality Cascade v2. Cheap primary pass with strict retry "
            "budget, severity-aware gate, and RTF governor."
        ),
        default_device="auto",
        cpu_model_size="medium",
        cuda_model_size="medium",
        cpu_compute_priority=("int8", "float32", "auto"),
        cuda_compute_priority=("float16", "int8_float16", "int8", "auto"),
        engine="standard",
        batch_size=1,
        beam_size=1,
        best_of=1,
        patience=1.0,
        temperature=0.0,
        vad_filter=True,
        vad_min_silence_duration_ms=450,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=220,
        vad_max_speech_duration_s=30.0,
        vad_speech_pad_ms=350,
        chunk_length_seconds=900,
        chunk_overlap_seconds=2,
        word_timestamps=False,
        condition_on_previous_text=False,
    ),
    "balanced_batch": ProfileDefinition(
        name="balanced_batch",
        description="Экспериментальный ускоренный режим с BatchedInferencePipeline, если он доступен.",
        default_device="auto",
        cpu_model_size="medium",
        cuda_model_size="large-v3",
        cpu_compute_priority=("int8", "float32", "auto"),
        cuda_compute_priority=("float16", "int8_float16", "int8", "auto"),
        engine="batched",
        batch_size=8,
        beam_size=5,
        best_of=5,
        patience=1.0,
        temperature=0.0,
        vad_filter=True,
        vad_min_silence_duration_ms=500,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=250,
        vad_max_speech_duration_s=45.0,
        vad_speech_pad_ms=400,
        chunk_length_seconds=900,
        chunk_overlap_seconds=2,
        word_timestamps=False,
        condition_on_previous_text=False,
    ),
    "long_cpu": ProfileDefinition(
        name="long_cpu",
        description="Длинные записи на CPU. medium/int8, длинные внешние чанки.",
        default_device="cpu",
        cpu_model_size="medium",
        cuda_model_size="medium",
        cpu_compute_priority=("int8", "float32", "auto"),
        cuda_compute_priority=("float16", "int8_float16", "int8", "auto"),
        engine="standard",
        batch_size=1,
        beam_size=4,
        best_of=4,
        patience=1.0,
        temperature=0.0,
        vad_filter=True,
        vad_min_silence_duration_ms=500,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=250,
        vad_max_speech_duration_s=60.0,
        vad_speech_pad_ms=350,
        chunk_length_seconds=1200,
        chunk_overlap_seconds=2,
        word_timestamps=False,
        condition_on_previous_text=False,
    ),
    "draft": ProfileDefinition(
        name="draft",
        description="Быстрый черновик. CPU: small/int8, GPU: medium/float16, beam_size=1.",
        default_device="auto",
        cpu_model_size="small",
        cuda_model_size="medium",
        cpu_compute_priority=("int8", "float32", "auto"),
        cuda_compute_priority=("float16", "int8_float16", "int8", "auto"),
        engine="standard",
        batch_size=1,
        beam_size=1,
        best_of=1,
        patience=1.0,
        temperature=0.0,
        vad_filter=True,
        vad_min_silence_duration_ms=400,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=200,
        vad_max_speech_duration_s=30.0,
        vad_speech_pad_ms=250,
        chunk_length_seconds=900,
        chunk_overlap_seconds=2,
        word_timestamps=False,
        condition_on_previous_text=False,
    ),
}


def get_profile_definition(profile_name: str) -> ProfileDefinition:
    try:
        return PROFILE_DEFINITIONS[profile_name]
    except KeyError as exc:
        raise ValueError(
            f"Неизвестный профиль '{profile_name}'. Доступно: {', '.join(PROFILE_NAMES)}"
        ) from exc


def iter_profile_descriptions() -> Iterable[ProfileDefinition]:
    for name in PROFILE_NAMES:
        yield PROFILE_DEFINITIONS[name]


@dataclass(frozen=True, slots=True)
class TranscriptionStrategy:
    """Adaptive routing decision returned by AdaptiveProfileSelector.

    The selector produces a selected profile plus conservative configuration
    updates. Applying the strategy must respect explicit user overrides: fields
    listed in ``explicit_overrides`` are never overwritten.
    """

    requested_profile: str
    selected_profile: str
    reason: str
    reasons: tuple[str, ...]
    updates: dict[str, Any]
    explicit_overrides: tuple[str, ...] = ()
    selected_by: str = "AdaptiveProfileSelector"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def effective_updates(self) -> dict[str, Any]:
        """Return only updates that are allowed by explicit override rules."""

        explicit = set(self.explicit_overrides)
        return {key: value for key, value in self.updates.items() if key not in explicit}

    def apply_to(self, config: AppConfig) -> AppConfig:
        """Return a new AppConfig with this strategy applied."""

        updates: dict[str, Any] = {
            "profile": self.selected_profile,
            "adaptive_strategy": self,
        }
        updates.update(self.effective_updates())
        return replace(config, **updates)


@dataclass(slots=True)
class AppConfig:
    output_dir: Path
    log_dir: Path
    temp_dir: Path
    profile: str
    resume: bool
    language: str
    model_size: str | None
    device: str | None
    compute_type: str | None
    engine: str | None
    batch_size: int | None
    beam_size: int | None
    best_of: int | None
    patience: float | None
    temperature: float | None
    vad_filter: bool | None
    vad_min_silence_duration_ms: int | None
    vad_threshold: float | None
    vad_min_speech_duration_ms: int | None
    vad_max_speech_duration_s: float | None
    vad_speech_pad_ms: int | None
    chunk_length_seconds: int | None
    chunk_overlap_seconds: int | None
    word_timestamps: bool | None
    condition_on_previous_text: bool | None
    initial_prompt: str | None
    cpu_threads: int
    num_workers: int
    model_cache_max_items: int
    asr_preflight_enabled: bool
    asr_preflight_strict: bool
    asr_model_preload: bool
    asr_model_preload_timeout_seconds: float
    resource_aware_runtime: bool
    resource_fallback_max_attempts: int
    resource_vram_headroom_ratio: float
    resource_vram_headroom_mb: int
    resource_unknown_vram_conservative: bool
    gpu_slot_lock_enabled: bool
    gpu_slot_lock_timeout_seconds: float
    sample_rate: int
    export_txt: bool
    export_txt_timestamps: bool
    export_srt: bool
    export_vtt: bool
    export_ass: bool
    export_csv: bool
    export_json: bool
    export_markdown: bool
    export_html: bool
    export_lrc: bool
    export_docx: bool
    audio_enhance: bool
    normalize_audio: bool
    remove_silence: bool
    neural_audio_enhance: bool
    audio_forensics_backend: str
    privacy_mode: bool
    vocabulary_files: tuple[Path, ...]
    correction_dict: Path | None
    diarize: bool
    min_speakers: int | None
    max_speakers: int | None
    align_words: bool
    summary: bool
    chapters: bool
    action_items: bool
    keywords: bool
    hf_token: str | None
    smart_audio_prep: bool
    create_browser_preview: bool
    confidence_retry: bool
    confidence_retry_max_segments: int
    confidence_retry_padding_seconds: float
    confidence_retry_min_improvement: int
    confidence_retry_beam_size: int | None
    realtime_quality_cascade: bool
    realtime_target_rtf: float
    realtime_in_memory_chunks: bool
    realtime_throttle_after_chunks: int
    realtime_primary_beam_size: int
    realtime_primary_best_of: int
    realtime_escalation_beam_size: int
    realtime_escalation_best_of: int
    realtime_max_orchestrator_retries_per_chunk: int
    realtime_max_orchestrator_retries_per_job: int
    realtime_retry_only_danger: bool
    realtime_rtf_governor_multiplier: float
    realtime_confidence_retry_budget: int
    realtime_compact_chunking: bool
    realtime_compact_merge_gap_seconds: float
    realtime_compact_max_chunk_seconds: float
    realtime_compact_min_chunk_seconds: float
    realtime_micro_rescue: bool
    realtime_max_micro_rescues_per_job: int
    realtime_max_micro_rescue_seconds_total: float
    realtime_max_micro_rescue_segment_seconds: float
    realtime_micro_rescue_max_wall_seconds: float
    realtime_micro_rescue_padding_before_seconds: float
    realtime_micro_rescue_padding_after_seconds: float
    realtime_micro_rescue_beam_size: int
    realtime_micro_rescue_best_of: int
    realtime_micro_rescue_temperature: float
    realtime_micro_rescue_min_score_improvement: int
    dynamic_language_policy: bool
    language_window_size: int
    language_window_min_probability: float
    job_gc_enabled: bool
    job_gc_interval_seconds: float
    job_gc_pending_min_age_seconds: float
    worker_auto_recovery: bool
    worker_max_recovery_attempts: int
    worker_process_isolation: bool
    worker_process_poll_interval_seconds: float
    worker_cancel_grace_seconds: float
    worker_terminate_timeout_seconds: float
    worker_shutdown_timeout_seconds: float
    adaptive_strategy: TranscriptionStrategy | None
    explicit_overrides: tuple[str, ...]
    benchmark_enabled: bool
    benchmark_reference_path: Path | None
    benchmark_output_path: Path | None
    benchmark_profiles: tuple[str, ...]
    benchmark_compare_prepared_audio: bool
    benchmark_compare_retry: bool
    benchmark_runs_per_case: int
    job_db_path: Path
    max_upload_bytes: int
    max_media_duration_seconds: int
    api_transcription_wait_timeout_seconds: float
    api_transcription_poll_interval_seconds: float
    # CPU Adaptive Fast Path is deliberately opt-in. Keeping defaults here also
    # preserves compatibility with tests and integrations that construct
    # AppConfig directly instead of going through ``from_env``.
    cpu_adaptive_fast_path: bool = False
    cpu_fast_primary_beam_size: int = 1
    cpu_fast_retry_beam_size: int = 5
    cpu_fast_retry_best_of: int = 1
    cpu_superchunk_target_seconds: float = 75.0
    cpu_superchunk_max_seconds: float = 90.0
    cpu_superchunk_max_gap_seconds: float = 3.0
    cpu_language_probe_enabled: bool = True
    cpu_language_probe_seconds: float = 30.0
    cpu_language_probe_min_probability: float = 0.65
    cpu_language_pinning_enabled: bool = True
    cpu_fast_max_in_memory_mb: int = 256
    cpu_fast_min_free_ram_mb: int = 1536
    cpu_fast_hallucination_rescue_enabled: bool = True
    # Shadow admission records evidence without changing decoding/quality.
    execution_resource_mode: str = "shadow"
    execution_ram_reserve_mb: int = 1536
    execution_disk_reserve_mb: int = 512
    execution_audio_max_slice_seconds: float = 600.0
    execution_stage_deadline_seconds: float = 86400.0

    @classmethod
    def from_env(cls) -> AppConfig:
        return cls(
            output_dir=Path(_env_str("OUTPUT_DIR", "output")),
            log_dir=Path(_env_str("LOG_DIR", "logs")),
            temp_dir=Path(_env_str("TEMP_DIR", ".temp")),
            profile=_env_str("PROFILE", "auto").lower(),
            resume=_env_bool("RESUME", False),
            language=_env_str("LANGUAGE", "auto").lower(),
            model_size=_env_optional_str("MODEL_SIZE"),
            device=(_env_optional_str("DEVICE") or "auto").lower(),
            compute_type=(_env_optional_str("COMPUTE_TYPE") or "").lower() or None,
            engine=(_env_optional_str("ENGINE") or "").lower() or None,
            batch_size=_env_optional_int("BATCH_SIZE"),
            beam_size=_env_optional_int("BEAM_SIZE"),
            best_of=_env_optional_int("BEST_OF"),
            patience=_env_optional_float("PATIENCE"),
            temperature=_env_optional_float("TEMPERATURE"),
            vad_filter=_env_optional_bool("VAD_FILTER"),
            vad_min_silence_duration_ms=_env_optional_int("VAD_MIN_SILENCE_DURATION_MS"),
            vad_threshold=_env_optional_float("VAD_THRESHOLD"),
            vad_min_speech_duration_ms=_env_optional_int("VAD_MIN_SPEECH_DURATION_MS"),
            vad_max_speech_duration_s=_env_optional_float("VAD_MAX_SPEECH_DURATION_S"),
            vad_speech_pad_ms=_env_optional_int("VAD_SPEECH_PAD_MS"),
            chunk_length_seconds=_env_optional_int("CHUNK_LENGTH_SECONDS"),
            chunk_overlap_seconds=_env_optional_int("CHUNK_OVERLAP_SECONDS"),
            word_timestamps=_env_optional_bool("WORD_TIMESTAMPS"),
            condition_on_previous_text=_env_optional_bool("CONDITION_ON_PREVIOUS_TEXT"),
            initial_prompt=_env_optional_str("INITIAL_PROMPT"),
            cpu_threads=_env_int("CPU_THREADS", 0),
            num_workers=_env_int("NUM_WORKERS", 1),
            model_cache_max_items=_env_int("MODEL_CACHE_MAX_ITEMS", 2),
            asr_preflight_enabled=_env_bool("ASR_PREFLIGHT_ENABLED", True),
            asr_preflight_strict=_env_bool("ASR_PREFLIGHT_STRICT", False),
            asr_model_preload=_env_bool("ASR_MODEL_PRELOAD", False),
            asr_model_preload_timeout_seconds=_env_float(
                "ASR_MODEL_PRELOAD_TIMEOUT_SECONDS",
                600.0,
            ),
            resource_aware_runtime=_env_bool("RESOURCE_AWARE_RUNTIME", True),
            resource_fallback_max_attempts=_env_int("RESOURCE_FALLBACK_MAX_ATTEMPTS", 2),
            resource_vram_headroom_ratio=_env_float("RESOURCE_VRAM_HEADROOM_RATIO", 0.15),
            resource_vram_headroom_mb=_env_int("RESOURCE_VRAM_HEADROOM_MB", 512),
            resource_unknown_vram_conservative=_env_bool(
                "RESOURCE_UNKNOWN_VRAM_CONSERVATIVE",
                True,
            ),
            gpu_slot_lock_enabled=_env_bool("GPU_SLOT_LOCK_ENABLED", True),
            gpu_slot_lock_timeout_seconds=_env_float(
                "GPU_SLOT_LOCK_TIMEOUT_SECONDS",
                600.0,
            ),
            sample_rate=_env_int("SAMPLE_RATE", 16000),
            export_txt=_env_bool("EXPORT_TXT", True),
            export_txt_timestamps=_env_bool("EXPORT_TXT_TIMESTAMPS", True),
            export_srt=_env_bool("EXPORT_SRT", True),
            export_vtt=_env_bool("EXPORT_VTT", True),
            export_ass=_env_bool("EXPORT_ASS", False),
            export_csv=_env_bool("EXPORT_CSV", True),
            export_json=_env_bool("EXPORT_JSON", True),
            export_markdown=_env_bool("EXPORT_MARKDOWN", True),
            export_html=_env_bool("EXPORT_HTML", True),
            export_lrc=_env_bool("EXPORT_LRC", False),
            export_docx=_env_bool("EXPORT_DOCX", False),
            audio_enhance=False,
            normalize_audio=False,
            remove_silence=False,
            neural_audio_enhance=_env_bool("NEURAL_AUDIO_ENHANCE", False),
            audio_forensics_backend=_env_str("AUDIO_FORENSICS_BACKEND", "auto").lower(),
            privacy_mode=_env_bool("PRIVACY_MODE", False),
            vocabulary_files=(),
            correction_dict=None,
            diarize=False,
            min_speakers=None,
            max_speakers=None,
            align_words=_env_bool("ALIGN_WORDS", False),
            summary=False,
            chapters=False,
            action_items=False,
            keywords=False,
            hf_token=_env_optional_str("HF_TOKEN"),
            smart_audio_prep=_env_bool("SMART_AUDIO_PREP", True),
            create_browser_preview=_env_bool("CREATE_BROWSER_PREVIEW", True),
            confidence_retry=_env_bool("CONFIDENCE_RETRY", False),
            confidence_retry_max_segments=_env_int("CONFIDENCE_RETRY_MAX_SEGMENTS", 8),
            confidence_retry_padding_seconds=_env_float("CONFIDENCE_RETRY_PADDING_SECONDS", 1.2),
            confidence_retry_min_improvement=_env_int("CONFIDENCE_RETRY_MIN_IMPROVEMENT", 2),
            confidence_retry_beam_size=_env_optional_int("CONFIDENCE_RETRY_BEAM_SIZE"),
            realtime_quality_cascade=_env_bool("REALTIME_QUALITY_CASCADE", True),
            realtime_target_rtf=_env_float("REALTIME_TARGET_RTF", 0.85),
            realtime_in_memory_chunks=_env_bool("REALTIME_IN_MEMORY_CHUNKS", True),
            realtime_throttle_after_chunks=_env_int("REALTIME_THROTTLE_AFTER_CHUNKS", 2),
            realtime_primary_beam_size=_env_int("REALTIME_PRIMARY_BEAM_SIZE", 1),
            realtime_primary_best_of=_env_int("REALTIME_PRIMARY_BEST_OF", 1),
            realtime_escalation_beam_size=_env_int("REALTIME_ESCALATION_BEAM_SIZE", 4),
            realtime_escalation_best_of=_env_int("REALTIME_ESCALATION_BEST_OF", 1),
            realtime_max_orchestrator_retries_per_chunk=_env_int(
                "REALTIME_MAX_ORCHESTRATOR_RETRIES_PER_CHUNK", 1
            ),
            realtime_max_orchestrator_retries_per_job=_env_int(
                "REALTIME_MAX_ORCHESTRATOR_RETRIES_PER_JOB", 2
            ),
            realtime_retry_only_danger=_env_bool("REALTIME_RETRY_ONLY_DANGER", True),
            realtime_rtf_governor_multiplier=_env_float("REALTIME_RTF_GOVERNOR_MULTIPLIER", 1.75),
            realtime_confidence_retry_budget=_env_int("REALTIME_CONFIDENCE_RETRY_BUDGET", 0),
            realtime_compact_chunking=_env_bool("REALTIME_COMPACT_CHUNKING", True),
            realtime_compact_merge_gap_seconds=_env_float("REALTIME_COMPACT_MERGE_GAP_SECONDS", 2.4),
            realtime_compact_max_chunk_seconds=_env_float("REALTIME_COMPACT_MAX_CHUNK_SECONDS", 18.0),
            realtime_compact_min_chunk_seconds=_env_float("REALTIME_COMPACT_MIN_CHUNK_SECONDS", 1.0),
            realtime_micro_rescue=_env_bool("REALTIME_MICRO_RESCUE", True),
            realtime_max_micro_rescues_per_job=_env_int("REALTIME_MAX_MICRO_RESCUES_PER_JOB", 2),
            realtime_max_micro_rescue_seconds_total=_env_float(
                "REALTIME_MAX_MICRO_RESCUE_SECONDS_TOTAL", 8.0
            ),
            realtime_max_micro_rescue_segment_seconds=_env_float(
                "REALTIME_MAX_MICRO_RESCUE_SEGMENT_SECONDS", 4.5
            ),
            realtime_micro_rescue_max_wall_seconds=_env_float("REALTIME_MICRO_RESCUE_MAX_WALL_SECONDS", 15.0),
            realtime_micro_rescue_padding_before_seconds=_env_float(
                "REALTIME_MICRO_RESCUE_PADDING_BEFORE_SECONDS", 0.25
            ),
            realtime_micro_rescue_padding_after_seconds=_env_float(
                "REALTIME_MICRO_RESCUE_PADDING_AFTER_SECONDS", 0.35
            ),
            realtime_micro_rescue_beam_size=_env_int("REALTIME_MICRO_RESCUE_BEAM_SIZE", 2),
            realtime_micro_rescue_best_of=_env_int("REALTIME_MICRO_RESCUE_BEST_OF", 1),
            realtime_micro_rescue_temperature=_env_float("REALTIME_MICRO_RESCUE_TEMPERATURE", 0.0),
            realtime_micro_rescue_min_score_improvement=_env_int(
                "REALTIME_MICRO_RESCUE_MIN_SCORE_IMPROVEMENT", 8
            ),
            dynamic_language_policy=_env_bool("DYNAMIC_LANGUAGE_POLICY", True),
            language_window_size=_env_int("LANGUAGE_WINDOW_SIZE", 5),
            language_window_min_probability=_env_float("LANGUAGE_WINDOW_MIN_PROBABILITY", 0.72),
            job_gc_enabled=_env_bool("JOB_GC_ENABLED", True),
            job_gc_interval_seconds=_env_float("JOB_GC_INTERVAL_SECONDS", 60.0),
            job_gc_pending_min_age_seconds=_env_float("JOB_GC_PENDING_MIN_AGE_SECONDS", 300.0),
            worker_auto_recovery=_env_bool("WORKER_AUTO_RECOVERY", True),
            worker_max_recovery_attempts=_env_int("WORKER_MAX_RECOVERY_ATTEMPTS", 2),
            worker_process_isolation=_env_bool("WORKER_PROCESS_ISOLATION", True),
            worker_process_poll_interval_seconds=_env_float(
                "WORKER_PROCESS_POLL_INTERVAL_SECONDS",
                0.25,
            ),
            worker_cancel_grace_seconds=_env_float("WORKER_CANCEL_GRACE_SECONDS", 5.0),
            worker_terminate_timeout_seconds=_env_float(
                "WORKER_TERMINATE_TIMEOUT_SECONDS",
                5.0,
            ),
            worker_shutdown_timeout_seconds=_env_float(
                "WORKER_SHUTDOWN_TIMEOUT_SECONDS",
                20.0,
            ),
            adaptive_strategy=None,
            explicit_overrides=(),
            benchmark_enabled=_env_bool("BENCHMARK_ENABLED", False),
            benchmark_reference_path=None
            if _env_optional_str("BENCHMARK_REFERENCE_PATH") is None
            else Path(str(_env_optional_str("BENCHMARK_REFERENCE_PATH"))),
            benchmark_output_path=None
            if _env_optional_str("BENCHMARK_OUTPUT_PATH") is None
            else Path(str(_env_optional_str("BENCHMARK_OUTPUT_PATH"))),
            benchmark_profiles=_env_tuple("BENCHMARK_PROFILES", ()),
            benchmark_compare_prepared_audio=_env_bool("BENCHMARK_COMPARE_PREPARED_AUDIO", True),
            benchmark_compare_retry=_env_bool("BENCHMARK_COMPARE_RETRY", True),
            benchmark_runs_per_case=_env_int("BENCHMARK_RUNS_PER_CASE", 1),
            job_db_path=Path(_env_str("JOB_DB_PATH", ".temp/web_jobs/jobs.sqlite3")),
            max_upload_bytes=_env_int("MAX_UPLOAD_BYTES", 2 * 1024 * 1024 * 1024),
            max_media_duration_seconds=_env_int("MAX_MEDIA_DURATION_SECONDS", 4 * 60 * 60),
            api_transcription_wait_timeout_seconds=_env_float(
                "API_TRANSCRIPTION_WAIT_TIMEOUT_SECONDS",
                15 * 60,
            ),
            api_transcription_poll_interval_seconds=_env_float(
                "API_TRANSCRIPTION_POLL_INTERVAL_SECONDS",
                0.25,
            ),
            cpu_adaptive_fast_path=_env_bool("CPU_ADAPTIVE_FAST_PATH", False),
            cpu_fast_primary_beam_size=_env_int("CPU_FAST_PRIMARY_BEAM_SIZE", 1),
            cpu_fast_retry_beam_size=_env_int("CPU_FAST_RETRY_BEAM_SIZE", 5),
            cpu_fast_retry_best_of=_env_int("CPU_FAST_RETRY_BEST_OF", 1),
            cpu_superchunk_target_seconds=_env_float(
                "CPU_SUPERCHUNK_TARGET_SECONDS",
                75.0,
            ),
            cpu_superchunk_max_seconds=_env_float(
                "CPU_SUPERCHUNK_MAX_SECONDS",
                90.0,
            ),
            cpu_superchunk_max_gap_seconds=_env_float(
                "CPU_SUPERCHUNK_MAX_GAP_SECONDS",
                3.0,
            ),
            cpu_language_probe_enabled=_env_bool("CPU_LANGUAGE_PROBE_ENABLED", True),
            cpu_language_probe_seconds=_env_float("CPU_LANGUAGE_PROBE_SECONDS", 30.0),
            cpu_language_probe_min_probability=_env_float(
                "CPU_LANGUAGE_PROBE_MIN_PROBABILITY",
                0.65,
            ),
            cpu_language_pinning_enabled=_env_bool(
                "CPU_LANGUAGE_PINNING_ENABLED",
                True,
            ),
            cpu_fast_max_in_memory_mb=_env_int("CPU_FAST_MAX_IN_MEMORY_MB", 256),
            cpu_fast_min_free_ram_mb=_env_int("CPU_FAST_MIN_FREE_RAM_MB", 1536),
            cpu_fast_hallucination_rescue_enabled=_env_bool(
                "CPU_FAST_HALLUCINATION_RESCUE_ENABLED",
                True,
            ),
            execution_resource_mode=_env_str("EXECUTION_RESOURCE_MODE", "shadow").lower(),
            execution_ram_reserve_mb=_env_int("EXECUTION_RAM_RESERVE_MB", 1536),
            execution_disk_reserve_mb=_env_int("EXECUTION_DISK_RESERVE_MB", 512),
            execution_audio_max_slice_seconds=_env_float("EXECUTION_AUDIO_MAX_SLICE_SECONDS", 600.0),
            execution_stage_deadline_seconds=_env_float("EXECUTION_STAGE_DEADLINE_SECONDS", 86400.0),
        )

    def merged_with_namespace(self, args: argparse.Namespace) -> AppConfig:
        updates: dict[str, object] = {}
        explicit_override_fields = {
            "model_size",
            "device",
            "compute_type",
            "engine",
            "batch_size",
            "beam_size",
            "best_of",
            "patience",
            "temperature",
            "vad_filter",
            "vad_min_silence_duration_ms",
            "vad_threshold",
            "vad_min_speech_duration_ms",
            "vad_max_speech_duration_s",
            "vad_speech_pad_ms",
            "chunk_length_seconds",
            "chunk_overlap_seconds",
            "word_timestamps",
            "condition_on_previous_text",
            "smart_audio_prep",
            "audio_enhance",
            "normalize_audio",
            "remove_silence",
            "neural_audio_enhance",
            "audio_forensics_backend",
            "confidence_retry",
            "confidence_retry_max_segments",
            "confidence_retry_padding_seconds",
            "confidence_retry_min_improvement",
            "confidence_retry_beam_size",
            "realtime_quality_cascade",
            "realtime_target_rtf",
            "realtime_in_memory_chunks",
            "realtime_throttle_after_chunks",
            "realtime_primary_beam_size",
            "realtime_primary_best_of",
            "realtime_escalation_beam_size",
            "realtime_escalation_best_of",
            "realtime_max_orchestrator_retries_per_chunk",
            "realtime_max_orchestrator_retries_per_job",
            "realtime_retry_only_danger",
            "realtime_rtf_governor_multiplier",
            "realtime_confidence_retry_budget",
            "realtime_compact_chunking",
            "realtime_compact_merge_gap_seconds",
            "realtime_compact_max_chunk_seconds",
            "realtime_compact_min_chunk_seconds",
            "realtime_micro_rescue",
            "realtime_max_micro_rescues_per_job",
            "realtime_max_micro_rescue_seconds_total",
            "realtime_max_micro_rescue_segment_seconds",
            "realtime_micro_rescue_padding_before_seconds",
            "realtime_micro_rescue_padding_after_seconds",
            "realtime_micro_rescue_beam_size",
            "realtime_micro_rescue_best_of",
            "realtime_micro_rescue_temperature",
            "realtime_micro_rescue_min_score_improvement",
            "dynamic_language_policy",
            "language_window_size",
            "language_window_min_probability",
            "model_cache_max_items",
            "asr_preflight_enabled",
            "asr_preflight_strict",
            "asr_model_preload",
            "asr_model_preload_timeout_seconds",
            "resource_aware_runtime",
            "resource_fallback_max_attempts",
            "resource_vram_headroom_ratio",
            "resource_vram_headroom_mb",
            "resource_unknown_vram_conservative",
            "gpu_slot_lock_enabled",
            "gpu_slot_lock_timeout_seconds",
            "cpu_adaptive_fast_path",
            "cpu_fast_primary_beam_size",
            "cpu_fast_retry_beam_size",
            "cpu_fast_retry_best_of",
            "cpu_superchunk_target_seconds",
            "cpu_superchunk_max_seconds",
            "cpu_superchunk_max_gap_seconds",
            "cpu_language_probe_enabled",
            "cpu_language_probe_seconds",
            "cpu_language_probe_min_probability",
            "cpu_language_pinning_enabled",
            "cpu_fast_max_in_memory_mb",
            "cpu_fast_min_free_ram_mb",
            "cpu_fast_hallucination_rescue_enabled",
            "job_gc_enabled",
            "job_gc_interval_seconds",
            "job_gc_pending_min_age_seconds",
            "align_words",
        }
        explicit = set(self.explicit_overrides)

        for field_name in self.__dataclass_fields__:  # type: ignore[attr-defined]
            if field_name in {"adaptive_strategy", "explicit_overrides"}:
                continue
            if hasattr(args, field_name):
                value = getattr(args, field_name)
                if value is not None:
                    updates[field_name] = value
                    if field_name in explicit_override_fields:
                        explicit.add(field_name)

        if "vocabulary_files" in updates:
            raw = updates["vocabulary_files"]
            updates["vocabulary_files"] = tuple(Path(p) for p in raw) if raw else ()
        if "correction_dict" in updates and updates["correction_dict"]:
            updates["correction_dict"] = Path(str(updates["correction_dict"]))
        if "benchmark_reference_path" in updates and updates["benchmark_reference_path"]:
            updates["benchmark_reference_path"] = Path(str(updates["benchmark_reference_path"]))
        if "benchmark_output_path" in updates and updates["benchmark_output_path"]:
            updates["benchmark_output_path"] = Path(str(updates["benchmark_output_path"]))
        if "benchmark_profiles" in updates:
            raw_profiles = updates["benchmark_profiles"]
            if isinstance(raw_profiles, str):
                updates["benchmark_profiles"] = tuple(
                    item.strip() for item in raw_profiles.split(",") if item.strip()
                )
            elif raw_profiles:
                updates["benchmark_profiles"] = tuple(
                    str(item).strip() for item in raw_profiles if str(item).strip()
                )
            else:
                updates["benchmark_profiles"] = ()
        if "output_dir" in updates and updates["output_dir"]:
            updates["output_dir"] = Path(str(updates["output_dir"]))
        if "log_dir" in updates and updates["log_dir"]:
            updates["log_dir"] = Path(str(updates["log_dir"]))
        if "temp_dir" in updates and updates["temp_dir"]:
            updates["temp_dir"] = Path(str(updates["temp_dir"]))
        if "job_db_path" in updates and updates["job_db_path"]:
            updates["job_db_path"] = Path(str(updates["job_db_path"]))

        updates["explicit_overrides"] = tuple(sorted(explicit))
        return replace(self, **updates)

    def validate(self) -> None:
        get_profile_definition(self.profile)
        if self.device is not None and self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("DEVICE must be one of: auto, cpu, cuda.")
        if self.engine is not None and self.engine not in ENGINE_NAMES:
            raise ValueError("ENGINE must be one of: standard, batched.")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("BATCH_SIZE must be >= 1.")
        if self.beam_size is not None and self.beam_size < 1:
            raise ValueError("BEAM_SIZE must be >= 1.")
        if self.best_of is not None and self.best_of < 1:
            raise ValueError("BEST_OF must be >= 1.")
        if self.patience is not None and self.patience <= 0:
            raise ValueError("PATIENCE must be > 0.")
        if self.temperature is not None and self.temperature < 0:
            raise ValueError("TEMPERATURE must be >= 0.")
        if self.chunk_length_seconds is not None and self.chunk_length_seconds < 30:
            raise ValueError("CHUNK_LENGTH_SECONDS must be >= 30.")
        if self.chunk_overlap_seconds is not None and self.chunk_overlap_seconds < 0:
            raise ValueError("CHUNK_OVERLAP_SECONDS must be >= 0.")
        if (
            self.chunk_length_seconds is not None
            and self.chunk_overlap_seconds is not None
            and self.chunk_overlap_seconds >= self.chunk_length_seconds
        ):
            raise ValueError("CHUNK_OVERLAP_SECONDS must be smaller than CHUNK_LENGTH_SECONDS.")
        if self.sample_rate not in {8000, 16000, 22050, 44100, 48000}:
            raise ValueError("SAMPLE_RATE must be a common ffmpeg-compatible value.")
        if self.audio_forensics_backend not in {"auto", "ffmpeg", "deepfilter", "none"}:
            raise ValueError("AUDIO_FORENSICS_BACKEND must be one of: auto, ffmpeg, deepfilter, none.")
        if self.vad_threshold is not None and not (0.0 < self.vad_threshold < 1.0):
            raise ValueError("VAD_THRESHOLD must be in range (0, 1).")
        if not self.language:
            raise ValueError("LANGUAGE must not be empty. Use auto, ru, uk, en, etc.")
        if self.confidence_retry_max_segments < 0:
            raise ValueError("CONFIDENCE_RETRY_MAX_SEGMENTS must be >= 0.")
        if self.confidence_retry_padding_seconds < 0:
            raise ValueError("CONFIDENCE_RETRY_PADDING_SECONDS must be >= 0.")
        if self.confidence_retry_min_improvement < 0:
            raise ValueError("CONFIDENCE_RETRY_MIN_IMPROVEMENT must be >= 0.")
        if self.confidence_retry_beam_size is not None and self.confidence_retry_beam_size < 1:
            raise ValueError("CONFIDENCE_RETRY_BEAM_SIZE must be >= 1.")
        if self.realtime_target_rtf <= 0:
            raise ValueError("REALTIME_TARGET_RTF must be > 0.")
        if self.realtime_throttle_after_chunks < 1:
            raise ValueError("REALTIME_THROTTLE_AFTER_CHUNKS must be >= 1.")
        if self.realtime_primary_beam_size < 1:
            raise ValueError("REALTIME_PRIMARY_BEAM_SIZE must be >= 1.")
        if self.realtime_primary_best_of < 1:
            raise ValueError("REALTIME_PRIMARY_BEST_OF must be >= 1.")
        if self.realtime_escalation_beam_size < 1:
            raise ValueError("REALTIME_ESCALATION_BEAM_SIZE must be >= 1.")
        if self.realtime_escalation_best_of < 1:
            raise ValueError("REALTIME_ESCALATION_BEST_OF must be >= 1.")
        if self.realtime_max_orchestrator_retries_per_chunk < 0:
            raise ValueError("REALTIME_MAX_ORCHESTRATOR_RETRIES_PER_CHUNK must be >= 0.")
        if self.realtime_max_orchestrator_retries_per_job < 0:
            raise ValueError("REALTIME_MAX_ORCHESTRATOR_RETRIES_PER_JOB must be >= 0.")
        if self.realtime_rtf_governor_multiplier <= 0:
            raise ValueError("REALTIME_RTF_GOVERNOR_MULTIPLIER must be > 0.")
        if self.realtime_confidence_retry_budget < 0:
            raise ValueError("REALTIME_CONFIDENCE_RETRY_BUDGET must be >= 0.")
        if self.realtime_compact_merge_gap_seconds < 0:
            raise ValueError("REALTIME_COMPACT_MERGE_GAP_SECONDS must be >= 0.")
        if self.realtime_compact_max_chunk_seconds < 3:
            raise ValueError("REALTIME_COMPACT_MAX_CHUNK_SECONDS must be >= 3.")
        if self.realtime_compact_min_chunk_seconds < 0.25:
            raise ValueError("REALTIME_COMPACT_MIN_CHUNK_SECONDS must be >= 0.25.")
        if self.realtime_max_micro_rescues_per_job < 0:
            raise ValueError("REALTIME_MAX_MICRO_RESCUES_PER_JOB must be >= 0.")
        if self.realtime_max_micro_rescue_seconds_total < 0:
            raise ValueError("REALTIME_MAX_MICRO_RESCUE_SECONDS_TOTAL must be >= 0.")
        if self.realtime_max_micro_rescue_segment_seconds < 0.25:
            raise ValueError("REALTIME_MAX_MICRO_RESCUE_SEGMENT_SECONDS must be >= 0.25.")
        if self.realtime_micro_rescue_padding_before_seconds < 0:
            raise ValueError("REALTIME_MICRO_RESCUE_PADDING_BEFORE_SECONDS must be >= 0.")
        if self.realtime_micro_rescue_padding_after_seconds < 0:
            raise ValueError("REALTIME_MICRO_RESCUE_PADDING_AFTER_SECONDS must be >= 0.")
        if self.realtime_micro_rescue_beam_size < 1:
            raise ValueError("REALTIME_MICRO_RESCUE_BEAM_SIZE must be >= 1.")
        if self.realtime_micro_rescue_best_of < 1:
            raise ValueError("REALTIME_MICRO_RESCUE_BEST_OF must be >= 1.")
        if self.realtime_micro_rescue_temperature < 0:
            raise ValueError("REALTIME_MICRO_RESCUE_TEMPERATURE must be >= 0.")
        if self.realtime_micro_rescue_min_score_improvement < 0:
            raise ValueError("REALTIME_MICRO_RESCUE_MIN_SCORE_IMPROVEMENT must be >= 0.")
        if self.model_cache_max_items < 1:
            raise ValueError("MODEL_CACHE_MAX_ITEMS must be >= 1.")
        if not 1.0 <= self.asr_model_preload_timeout_seconds <= 7_200.0:
            raise ValueError(
                "ASR_MODEL_PRELOAD_TIMEOUT_SECONDS must be in range [1, 7200]."
            )
        if self.asr_preflight_strict and not self.asr_preflight_enabled:
            raise ValueError(
                "ASR_PREFLIGHT_STRICT requires ASR_PREFLIGHT_ENABLED=true."
            )
        if not 0 <= self.resource_fallback_max_attempts <= 5:
            raise ValueError("RESOURCE_FALLBACK_MAX_ATTEMPTS must be in range [0, 5].")
        if not 0.0 <= self.resource_vram_headroom_ratio <= 0.5:
            raise ValueError("RESOURCE_VRAM_HEADROOM_RATIO must be in range [0, 0.5].")
        if self.resource_vram_headroom_mb < 0:
            raise ValueError("RESOURCE_VRAM_HEADROOM_MB must be >= 0.")
        if not 0.1 <= self.gpu_slot_lock_timeout_seconds <= 7_200.0:
            raise ValueError(
                "GPU_SLOT_LOCK_TIMEOUT_SECONDS must be in range [0.1, 7200]."
            )
        if self.language_window_size < 1:
            raise ValueError("LANGUAGE_WINDOW_SIZE must be >= 1.")
        if not (0.0 <= self.language_window_min_probability <= 1.0):
            raise ValueError("LANGUAGE_WINDOW_MIN_PROBABILITY must be in range [0, 1].")
        if self.cpu_fast_primary_beam_size < 1:
            raise ValueError("CPU_FAST_PRIMARY_BEAM_SIZE must be >= 1.")
        if self.cpu_fast_retry_beam_size < 1:
            raise ValueError("CPU_FAST_RETRY_BEAM_SIZE must be >= 1.")
        if self.cpu_fast_retry_best_of < 1:
            raise ValueError("CPU_FAST_RETRY_BEST_OF must be >= 1.")
        if not 15.0 <= self.cpu_superchunk_target_seconds <= 300.0:
            raise ValueError("CPU_SUPERCHUNK_TARGET_SECONDS must be in range [15, 300].")
        if not self.cpu_superchunk_target_seconds <= self.cpu_superchunk_max_seconds <= 300.0:
            raise ValueError(
                "CPU_SUPERCHUNK_MAX_SECONDS must be >= CPU_SUPERCHUNK_TARGET_SECONDS "
                "and <= 300."
            )
        if not 0.0 <= self.cpu_superchunk_max_gap_seconds <= 30.0:
            raise ValueError("CPU_SUPERCHUNK_MAX_GAP_SECONDS must be in range [0, 30].")
        if not 5.0 <= self.cpu_language_probe_seconds <= 30.0:
            raise ValueError("CPU_LANGUAGE_PROBE_SECONDS must be in range [5, 30].")
        if not 0.0 <= self.cpu_language_probe_min_probability <= 1.0:
            raise ValueError("CPU_LANGUAGE_PROBE_MIN_PROBABILITY must be in range [0, 1].")
        if self.cpu_fast_max_in_memory_mb < 16:
            raise ValueError("CPU_FAST_MAX_IN_MEMORY_MB must be >= 16.")
        if self.cpu_fast_min_free_ram_mb < 256:
            raise ValueError("CPU_FAST_MIN_FREE_RAM_MB must be >= 256.")
        if self.execution_resource_mode not in {"off", "shadow", "enforce"}:
            raise ValueError("EXECUTION_RESOURCE_MODE must be off, shadow or enforce.")
        for name in ("execution_ram_reserve_mb", "execution_disk_reserve_mb"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name.upper()} must be a non-negative integer.")
        for name, maximum in (
            ("execution_audio_max_slice_seconds", 3600.0),
            ("execution_stage_deadline_seconds", 604800.0),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or not 1.0 <= value <= maximum
            ):
                raise ValueError(f"{name.upper()} must be finite and in range [1, {maximum}].")
        if self.job_gc_interval_seconds < 1:
            raise ValueError("JOB_GC_INTERVAL_SECONDS must be >= 1.")
        if self.job_gc_pending_min_age_seconds < 0:
            raise ValueError("JOB_GC_PENDING_MIN_AGE_SECONDS must be >= 0.")
        if not 0 <= self.worker_max_recovery_attempts <= 10:
            raise ValueError("WORKER_MAX_RECOVERY_ATTEMPTS must be in range [0, 10].")
        if not 0.05 <= self.worker_process_poll_interval_seconds <= 5.0:
            raise ValueError(
                "WORKER_PROCESS_POLL_INTERVAL_SECONDS must be in range [0.05, 5]."
            )
        if not 0.0 <= self.worker_cancel_grace_seconds <= 300.0:
            raise ValueError("WORKER_CANCEL_GRACE_SECONDS must be in range [0, 300].")
        if not 0.1 <= self.worker_terminate_timeout_seconds <= 60.0:
            raise ValueError(
                "WORKER_TERMINATE_TIMEOUT_SECONDS must be in range [0.1, 60]."
            )
        minimum_shutdown_timeout = (
            self.worker_process_poll_interval_seconds
            + self.worker_cancel_grace_seconds
            + 2 * self.worker_terminate_timeout_seconds
        )
        if not 1.0 <= self.worker_shutdown_timeout_seconds <= 600.0:
            raise ValueError("WORKER_SHUTDOWN_TIMEOUT_SECONDS must be in range [1, 600].")
        if self.worker_process_isolation and (
            self.worker_shutdown_timeout_seconds < minimum_shutdown_timeout
        ):
            raise ValueError(
                "WORKER_SHUTDOWN_TIMEOUT_SECONDS must cover cancellation grace and both "
                "terminate/kill waits, including the process poll interval."
            )
        if self.benchmark_runs_per_case < 1:
            raise ValueError("BENCHMARK_RUNS_PER_CASE must be >= 1.")
        if self.max_upload_bytes < 1024 * 1024:
            raise ValueError("MAX_UPLOAD_BYTES must be at least 1 MB.")
        if self.max_media_duration_seconds < 1:
            raise ValueError("MAX_MEDIA_DURATION_SECONDS must be >= 1.")
        if not 1.0 <= self.api_transcription_wait_timeout_seconds <= 86_400.0:
            raise ValueError(
                "API_TRANSCRIPTION_WAIT_TIMEOUT_SECONDS must be in range [1, 86400]."
            )
        if not 0.05 <= self.api_transcription_poll_interval_seconds <= 5.0:
            raise ValueError(
                "API_TRANSCRIPTION_POLL_INTERVAL_SECONDS must be in range [0.05, 5]."
            )
        if (
            self.api_transcription_poll_interval_seconds
            >= self.api_transcription_wait_timeout_seconds
        ):
            raise ValueError(
                "API_TRANSCRIPTION_POLL_INTERVAL_SECONDS must be smaller than "
                "API_TRANSCRIPTION_WAIT_TIMEOUT_SECONDS."
            )
        for profile_name in self.benchmark_profiles:
            get_profile_definition(profile_name)
