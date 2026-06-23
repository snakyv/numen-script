from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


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

    @property
    def end(self) -> float:
        return self.start + self.duration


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



@dataclass(slots=True)
class HardwareResources:
    """Runtime hardware snapshot used by adaptive profile selection."""

    cuda_available: bool
    cuda_device_count: int
    cpu_count: int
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

    def best_by_wer(self) -> BenchmarkCaseResult | None:
        scored = [case for case in self.cases if case.wer is not None]
        return min(scored, key=lambda case: case.wer) if scored else None

    def best_by_rtf(self) -> BenchmarkCaseResult | None:
        return min(self.cases, key=lambda case: case.rtf) if self.cases else None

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
            "pipeline_telemetry": None if self.pipeline_telemetry is None else self.pipeline_telemetry.to_dict(),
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
