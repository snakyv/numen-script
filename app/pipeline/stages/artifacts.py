from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.models import TranscriptSegment


@dataclass(frozen=True, slots=True)
class ProbeArtifact:
    media_kind: str
    duration_seconds: float
    audio_quality: dict[str, Any]
    output_directory: str


@dataclass(frozen=True, slots=True)
class PlanningArtifact:
    plan_payload: dict[str, Any]
    plan_hash: str
    plan_version: str
    planner_version: str
    selected_profile: str


@dataclass(frozen=True, slots=True)
class PreparedAudioArtifact:
    source_path: str
    path: str
    sha256: str
    duration_seconds: float
    sample_rate: int
    channels: int | None
    report: dict[str, Any] | None

    @property
    def resolved_path(self) -> Path:
        return Path(self.path)


@dataclass(frozen=True, slots=True)
class SegmentationArtifact:
    planned_owner: str
    effective_owner: str
    speech_window_plan_hash: str
    chunk_plan_hash: str
    speech_window_plan: dict[str, Any]
    chunks: tuple[dict[str, Any], ...]
    report: dict[str, Any]
    timings: dict[str, float]
    fallback_used: bool
    fallback_reason: str | None
    warnings: tuple[str, ...] = ()

    @property
    def speech_window_count(self) -> int:
        return int(self.speech_window_plan.get("window_count", 0) or 0)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


@dataclass(frozen=True, slots=True)
class TranscriptionRepairArtifact:
    raw_segments: list[TranscriptSegment]
    reconciled_segments: list[TranscriptSegment]
    repaired_segments: list[TranscriptSegment]
    first_language: str | None
    first_language_probability: float | None
    speech_windows_total: int
    speech_duration_total: float
    asr_inference_seconds_total: float
    chunk_telemetry: list[dict[str, Any]]
    stage_timing_deltas: dict[str, float]
    retry_report: dict[str, Any]
    repair_report: dict[str, Any]
    repair_state: dict[str, Any]
    micro_rescue_report: dict[str, Any] | None
    speed_state: dict[str, Any]
    segmentation_report: dict[str, Any]
    cpu_fast_path_report: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DiarizationArtifact:
    segments: list[TranscriptSegment]
    report: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AlignmentArtifact:
    segments: list[TranscriptSegment]
    report: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AssemblyArtifact:
    raw_segments: list[TranscriptSegment]
    assembled_segments: list[TranscriptSegment]
    merge_count: int
    removed_boundary_punctuation: int
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PostprocessingArtifact:
    segments: list[TranscriptSegment]
    source_token_count: int
    output_token_count: int
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ExportArtifact:
    files: dict[str, str]
    file_hashes: dict[str, str]
