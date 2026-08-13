from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.transcript.contracts import (
    MAX_QUALITY_FLAGS,
    MAX_SEGMENT_ID_CHARS,
    MAX_SEGMENT_TEXT_CHARS,
    MAX_SPEAKER_NAME_CHARS,
    MAX_TRANSCRIPT_SEGMENTS,
)

_SHA256_PATTERN = r"^[0-9a-f]{64}$"
_MUTATION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{15,127}$"


class StrictWorkspaceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TranscriptSegmentPayload(StrictWorkspaceModel):
    id: str = Field(min_length=1, max_length=MAX_SEGMENT_ID_CHARS)
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    text: str = Field(max_length=MAX_SEGMENT_TEXT_CHARS)
    speaker: str | None = Field(default=None, max_length=MAX_SPEAKER_NAME_CHARS)
    source_speaker: str | None = Field(default=None, max_length=MAX_SPEAKER_NAME_CHARS)
    quality: Literal["normal", "warning", "danger"] = "normal"
    review_priority: Literal["normal", "warning", "danger"] = "normal"
    retry_state: str = Field(default="", max_length=64)
    quality_flags: list[str] = Field(
        default_factory=list,
        max_length=MAX_QUALITY_FLAGS,
    )
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None


class TranscriptDocumentResponse(StrictWorkspaceModel):
    job_id: str
    revision: int = Field(ge=1)
    sha256: str = Field(pattern=_SHA256_PATTERN)
    source_result_sha256: str = Field(pattern=_SHA256_PATTERN)
    created_at: str
    updated_at: str
    schema_version: int = Field(ge=1)
    duration_seconds: float = Field(ge=0.0)
    detected_language: str
    speakers: list[str]
    segments: list[TranscriptSegmentPayload]


class TranscriptSaveRequest(StrictWorkspaceModel):
    job_id: str
    base_revision: int = Field(ge=1)
    base_sha256: str = Field(pattern=_SHA256_PATTERN)
    mutation_id: str = Field(pattern=_MUTATION_PATTERN)
    segments: list[TranscriptSegmentPayload] = Field(max_length=MAX_TRANSCRIPT_SEGMENTS)


class TranscriptRestoreRequest(StrictWorkspaceModel):
    job_id: str
    base_revision: int = Field(ge=1)
    base_sha256: str = Field(pattern=_SHA256_PATTERN)
    mutation_id: str = Field(pattern=_MUTATION_PATTERN)


class TranscriptSaveResponse(StrictWorkspaceModel):
    document: TranscriptDocumentResponse
    applied_revision: int = Field(ge=1)
    idempotent_replay: bool


class TranscriptRevisionResponse(StrictWorkspaceModel):
    job_id: str
    revision: int = Field(ge=1)
    sha256: str = Field(pattern=_SHA256_PATTERN)
    parent_revision: int | None = Field(default=None, ge=1)
    mutation_id: str | None = None
    reason: Literal["initial_import", "autosave", "restore"]
    restored_from_revision: int | None = Field(default=None, ge=1)
    created_at: str


class TranscriptRevisionListResponse(StrictWorkspaceModel):
    job_id: str
    current_revision: int = Field(ge=1)
    revisions: list[TranscriptRevisionResponse]
