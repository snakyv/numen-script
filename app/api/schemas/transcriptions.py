from __future__ import annotations

from typing import Literal

from pydantic import Field

from app.api.schemas.jobs import StrictResponseModel


class ApiErrorDetail(StrictResponseModel):
    """Stable public error payload shared by upload and transcription routes."""

    code: str
    message: str
    type: str
    param: str | None = None


class ApiErrorResponse(StrictResponseModel):
    """Error envelope with optional durable-job recovery information."""

    error: ApiErrorDetail
    job_id: str | None = None
    status_url: str | None = None


class TranscriptionAcceptedResponse(StrictResponseModel):
    """Durable asynchronous submission contract."""

    job_id: str
    status: Literal["queued"]
    status_url: str
    result_url: str
    events_url: str
    job_url: str
    media_url: str


class TranscriptionTextResponse(StrictResponseModel):
    """OpenAI Whisper-compatible JSON transcription subset."""

    text: str


class VerboseTranscriptionSegment(StrictResponseModel):
    """Segment fields available from Numen's persisted transcript result."""

    id: int
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    avg_logprob: float | None = None
    compression_ratio: float | None = None
    no_speech_prob: float | None = None


class VerboseTranscriptionResponse(StrictResponseModel):
    """OpenAI Whisper-compatible verbose JSON subset."""

    task: Literal["transcribe"] = "transcribe"
    language: str
    duration: float = Field(ge=0.0)
    text: str
    segments: list[VerboseTranscriptionSegment]
