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
