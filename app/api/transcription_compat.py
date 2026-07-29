from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

from fastapi.responses import JSONResponse, PlainTextResponse, Response

from app.api.errors import ApiContractError
from app.api.schemas.transcriptions import (
    TranscriptionTextResponse,
    VerboseTranscriptionResponse,
    VerboseTranscriptionSegment,
)
from app.core.config import AppConfig
from app.core.models import TranscriptResult, TranscriptSegment, TranscriptWord
from app.export.exporters import render_srt, render_vtt
from app.storage.artifact_store import ArtifactStore, ArtifactStoreError
from app.storage.repository import JobRepository, WebJob

CompatibilityFormat = Literal["json", "text", "verbose_json", "srt", "vtt"]

SUPPORTED_COMPATIBILITY_MODELS = frozenset({"whisper-1", "numen-script"})
SUPPORTED_RESPONSE_FORMATS = frozenset({"json", "text", "verbose_json", "srt", "vtt"})
TERMINAL_FAILURE_STATUSES = frozenset({"failed", "cancelled", "pending_deletion"})
COMPLETED_STATUSES = frozenset({"completed", "done"})
_LANGUAGE_PATTERN = re.compile(r"^[a-z]{2}$")
_MAX_PROMPT_CHARACTERS = 4096


@dataclass(frozen=True, slots=True)
class CompatibilityOptions:
    model: str
    response_format: CompatibilityFormat
    language: str | None
    prompt: str | None
    temperature: float | None


@dataclass(frozen=True, slots=True)
class CompletedTranscription:
    job: WebJob
    result: dict[str, Any]


def parse_compatibility_options(
    *,
    model: str | None,
    response_format: str | None,
    language: str | None,
    prompt: str | None,
    temperature: str | float | None,
) -> CompatibilityOptions:
    normalized_model = str(model or "").strip()
    if not normalized_model:
        raise ApiContractError.invalid_request(
            code="model_required",
            message="The model field is required.",
            param="model",
        )
    if normalized_model not in SUPPORTED_COMPATIBILITY_MODELS:
        raise ApiContractError.invalid_request(
            code="model_not_supported",
            message="Supported models are whisper-1 and numen-script.",
            param="model",
        )

    normalized_format = str(response_format or "json").strip().lower()
    if normalized_format not in SUPPORTED_RESPONSE_FORMATS:
        raise ApiContractError.invalid_request(
            code="response_format_not_supported",
            message="Supported response formats are json, text, verbose_json, srt, and vtt.",
            param="response_format",
        )

    normalized_language = str(language or "").strip().lower() or None
    if normalized_language is not None and not _LANGUAGE_PATTERN.fullmatch(normalized_language):
        raise ApiContractError.invalid_request(
            code="invalid_language",
            message="The language must be a two-letter ISO-639-1 code.",
            param="language",
        )

    normalized_prompt = None if prompt is None else str(prompt).strip() or None
    if normalized_prompt is not None and len(normalized_prompt) > _MAX_PROMPT_CHARACTERS:
        raise ApiContractError.invalid_request(
            code="prompt_too_long",
            message=f"The prompt must not exceed {_MAX_PROMPT_CHARACTERS} characters.",
            param="prompt",
        )

    normalized_temperature: float | None = None
    if temperature is not None and str(temperature).strip():
        try:
            normalized_temperature = float(temperature)
        except (TypeError, ValueError) as exc:
            raise ApiContractError.invalid_request(
                code="invalid_temperature",
                message="The temperature must be a number between 0 and 1.",
                param="temperature",
            ) from exc
        if not 0.0 <= normalized_temperature <= 1.0:
            raise ApiContractError.invalid_request(
                code="invalid_temperature",
                message="The temperature must be a number between 0 and 1.",
                param="temperature",
            )

    return CompatibilityOptions(
        model=normalized_model,
        response_format=cast(CompatibilityFormat, normalized_format),
        language=normalized_language,
        prompt=normalized_prompt,
        temperature=normalized_temperature,
    )


def compatibility_job_config(
    base_config: AppConfig,
    options: CompatibilityOptions,
) -> AppConfig:
    explicit = set(base_config.explicit_overrides)
    updates: dict[str, Any] = {
        "export_json": True,
        "export_txt": True,
        "export_srt": True,
        "export_vtt": True,
    }

    if options.language is not None:
        updates["language"] = options.language
        explicit.add("language")
    if options.prompt is not None:
        updates["initial_prompt"] = options.prompt
        explicit.add("initial_prompt")
    if options.temperature is not None:
        updates["temperature"] = options.temperature
        explicit.add("temperature")

    updates["explicit_overrides"] = tuple(sorted(explicit))
    config = replace(base_config, **updates)
    try:
        config.validate()
    except ValueError as exc:
        raise ApiContractError.invalid_request(
            code="invalid_transcription_options",
            message=str(exc),
        ) from exc
    return config


def ensure_sync_worker_available(runtime: dict[str, Any]) -> None:
    """Fail early only when the in-process worker is authoritatively unavailable."""

    if str(runtime.get("mode") or "").lower() != "embedded":
        return
    if bool(runtime.get("alive")) and str(runtime.get("state") or "") in {"ready", "busy"}:
        return
    raise ApiContractError.service_unavailable(
        code="worker_unavailable",
        message="The embedded transcription worker is unavailable.",
    )


async def wait_for_completed_transcription(
    *,
    repository: JobRepository,
    artifact_store: ArtifactStore,
    job_id: str,
    timeout_seconds: float,
    poll_interval_seconds: float,
) -> CompletedTranscription:
    """Wait without blocking the event loop while preserving the durable job."""

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    status_url = f"/api/jobs/{job_id}"

    while True:
        try:
            job = await asyncio.to_thread(repository.get, job_id)
        except Exception as exc:
            raise ApiContractError(
                status_code=500,
                code="transcription_status_unavailable",
                message="The transcription job status could not be read.",
                error_type="server_error",
                job_id=job_id,
                status_url=status_url,
            ) from exc
        if job is None:
            raise ApiContractError(
                status_code=409,
                code="transcription_unavailable",
                message="The durable transcription job is no longer available.",
                error_type="conflict_error",
                job_id=job_id,
                status_url=status_url,
            )

        if job.status in COMPLETED_STATUSES:
            try:
                result = await asyncio.to_thread(_load_result, artifact_store, job)
            except ArtifactStoreError as exc:
                raise ApiContractError(
                    status_code=500,
                    code="result_unavailable",
                    message="The completed transcription result could not be read.",
                    error_type="server_error",
                    job_id=job_id,
                    status_url=status_url,
                ) from exc
            return CompletedTranscription(job=job, result=result)

        if job.status in TERMINAL_FAILURE_STATUSES:
            if job.status == "failed":
                raise ApiContractError(
                    status_code=500,
                    code="transcription_failed",
                    message="The transcription job failed.",
                    error_type="server_error",
                    job_id=job_id,
                    status_url=status_url,
                )
            raise ApiContractError(
                status_code=409,
                code="transcription_cancelled",
                message="The transcription job was cancelled.",
                error_type="conflict_error",
                job_id=job_id,
                status_url=status_url,
            )

        remaining = deadline - loop.time()
        if remaining <= 0:
            raise ApiContractError(
                status_code=504,
                code="transcription_timeout",
                message=(
                    "The synchronous wait timed out. "
                    "The durable job is still available through status_url."
                ),
                error_type="timeout_error",
                job_id=job_id,
                status_url=status_url,
            )

        await asyncio.sleep(min(poll_interval_seconds, remaining))


def compatibility_response(
    completed: CompletedTranscription,
    *,
    response_format: CompatibilityFormat,
) -> Response:
    try:
        payload = completed.result
        text = _transcript_text(payload)
        headers = {
            "X-Numen-Compatibility-Mode": "whisper-1-subset",
            "X-Numen-Job-ID": completed.job.id,
            "Location": f"/api/jobs/{completed.job.id}",
        }

        if response_format == "json":
            response = TranscriptionTextResponse(text=text)
            return JSONResponse(response.model_dump(), headers=headers)

        if response_format == "verbose_json":
            response = _verbose_response(payload, text=text)
            return JSONResponse(response.model_dump(exclude_none=True), headers=headers)

        if response_format == "text":
            return PlainTextResponse(text, headers=headers)

        transcript_result = _transcript_result(payload)
        if response_format == "srt":
            return Response(
                render_srt(transcript_result),
                media_type="application/x-subrip",
                headers=headers,
            )
        return Response(
            render_vtt(transcript_result),
            media_type="text/vtt",
            headers=headers,
        )
    except ApiContractError:
        raise
    except Exception as exc:
        raise ApiContractError(
            status_code=500,
            code="response_format_failed",
            message="The completed transcription could not be formatted.",
            error_type="server_error",
            job_id=completed.job.id,
            status_url=f"/api/jobs/{completed.job.id}",
        ) from exc


def _load_result(artifact_store: ArtifactStore, job: WebJob) -> dict[str, Any]:
    if not job.result:
        raise ArtifactStoreError("Completed job has no result metadata")
    if artifact_store.is_reference(job.result):
        return artifact_store.load_json(job.id, job.result)
    return dict(job.result)


def _segments(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list):
        return []
    return [dict(item) for item in raw_segments if isinstance(item, dict)]


def _transcript_text(payload: dict[str, Any]) -> str:
    segments = _segments(payload)
    if segments:
        return " ".join(str(item.get("text") or "").strip() for item in segments).strip()
    return str(payload.get("text") or "").strip()


def _verbose_response(
    payload: dict[str, Any],
    *,
    text: str,
) -> VerboseTranscriptionResponse:
    verbose_segments: list[VerboseTranscriptionSegment] = []
    for index, segment in enumerate(_segments(payload)):
        start = max(0.0, _float_or(segment.get("start"), 0.0))
        end = max(start, _float_or(segment.get("end"), start))
        verbose_segments.append(
            VerboseTranscriptionSegment(
                id=_int_or(segment.get("id"), index),
                start=start,
                end=end,
                text=str(segment.get("text") or ""),
                avg_logprob=_optional_float(segment.get("avg_logprob")),
                compression_ratio=_optional_float(segment.get("compression_ratio")),
                no_speech_prob=_optional_float(segment.get("no_speech_prob")),
            )
        )

    duration = max(
        0.0,
        _float_or(payload.get("total_duration"), 0.0),
        max((segment.end for segment in verbose_segments), default=0.0),
    )
    return VerboseTranscriptionResponse(
        language=str(payload.get("detected_language") or "unknown"),
        duration=duration,
        text=text,
        segments=verbose_segments,
    )


def _transcript_result(payload: dict[str, Any]) -> TranscriptResult:
    segments: list[TranscriptSegment] = []
    for index, raw in enumerate(_segments(payload)):
        start = max(0.0, _float_or(raw.get("start"), 0.0))
        end = max(start, _float_or(raw.get("end"), start))
        words: list[TranscriptWord] = []
        raw_words = raw.get("words")
        raw_quality_flags = raw.get("quality_flags")
        quality_flags = (
            [str(item) for item in raw_quality_flags]
            if isinstance(raw_quality_flags, list)
            else []
        )
        if isinstance(raw_words, list):
            for word in raw_words:
                if not isinstance(word, dict):
                    continue
                word_start = max(start, _float_or(word.get("start"), start))
                word_end = max(word_start, _float_or(word.get("end"), word_start))
                words.append(
                    TranscriptWord(
                        start=word_start,
                        end=word_end,
                        word=str(word.get("word") or ""),
                        probability=_optional_float(word.get("probability")),
                    )
                )
        segments.append(
            TranscriptSegment(
                id=_int_or(raw.get("id"), index),
                start=start,
                end=end,
                text=str(raw.get("text") or ""),
                speaker=str(raw["speaker"]) if raw.get("speaker") else None,
                avg_logprob=_optional_float(raw.get("avg_logprob")),
                no_speech_prob=_optional_float(raw.get("no_speech_prob")),
                compression_ratio=_optional_float(raw.get("compression_ratio")),
                words=words,
                quality_flags=quality_flags,
            )
        )

    duration = max(
        0.0,
        _float_or(payload.get("total_duration"), 0.0),
        max((segment.end for segment in segments), default=0.0),
    )
    settings = payload.get("settings")
    return TranscriptResult(
        input_file=str(payload.get("input_file") or ""),
        source_stem=str(payload.get("source_stem") or "transcription"),
        total_duration=duration,
        detected_language=str(payload.get("detected_language") or "unknown"),
        language_probability=_optional_float(payload.get("language_probability")),
        profile_name=str(payload.get("profile_name") or "auto"),
        model_size=str(payload.get("model_size") or "unknown"),
        device=str(payload.get("device") or "unknown"),
        compute_type=str(payload.get("compute_type") or "unknown"),
        segments=segments,
        settings=dict(settings) if isinstance(settings, dict) else {},
        created_at_utc=str(payload.get("created_at_utc") or ""),
    )


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _float_or(value: object, default: float) -> float:
    parsed = _optional_float(value)
    return default if parsed is None else parsed


def _int_or(value: object, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
