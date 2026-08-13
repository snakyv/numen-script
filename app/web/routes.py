from __future__ import annotations

import logging
import mimetypes
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.errors import ApiContractError, api_error_response
from app.api.schemas.jobs import (
    ArtifactSummaryResponse,
    JobActionResponse,
    JobDeletionResponse,
    JobDetailResponse,
    JobEventResponse,
    JobEventsResponse,
    JobListResponse,
    JobRetryResponse,
    JobRunResponse,
    JobRunsResponse,
    JobSummaryResponse,
)
from app.api.schemas.transcript_workspace import (
    TranscriptDocumentResponse,
    TranscriptRestoreRequest,
    TranscriptRevisionListResponse,
    TranscriptRevisionResponse,
    TranscriptSaveRequest,
    TranscriptSaveResponse,
)
from app.api.schemas.transcriptions import TranscriptionAcceptedResponse
from app.api.submission import SubmissionService
from app.api.transcription_compat import (
    compatibility_job_config,
    compatibility_response,
    ensure_sync_worker_available,
    parse_compatibility_options,
    wait_for_completed_transcription,
)
from app.core.config import ENGINE_NAMES, PROFILE_NAMES, AppConfig
from app.storage.artifact_store import (
    ArtifactNotFoundError,
    ArtifactSecurityError,
    ArtifactStore,
    ArtifactStoreError,
)
from app.storage.repository import JobRepository, WebJob
from app.transcript.contracts import TranscriptValidationError
from app.transcript.repository import (
    TranscriptConflictError,
    TranscriptDocument,
    TranscriptMutationError,
    TranscriptNotFoundError,
    TranscriptRevisionNotFoundError,
)
from app.transcript.service import TranscriptWorkspaceService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"
COMPLETED_STATUSES = {"done", "completed"}
ACTIVE_STATUSES = {"queued", "running", "cancelling"}
WORKER_RUNTIME_STATES = {"stopped", "starting", "ready", "busy", "draining", "failed"}
WORKER_RUNTIME_MODES = {"embedded", "external"}
WorkerStatusProvider = Callable[[], Mapping[str, Any]]
RuntimeStatusProvider = Callable[[], Mapping[str, Any]]
logger = logging.getLogger(__name__)


def _bool_form(value: str | None) -> bool:
    return str(value or "").lower() in {"1", "true", "yes", "on"}


def _none_if_blank(value: str | None) -> str | None:
    value = (value or "").strip()
    return value or None


def _int_or_none(value: str | None) -> int | None:
    value = (value or "").strip()
    return int(value) if value else None


def _explicit_web_overrides(
    *,
    device: str,
    engine: str,
    model_size: str,
    compute_type: str,
    beam_size: str,
    batch_size: str,
    audio_enhance: str | None,
    normalize_audio: str | None,
    remove_silence: str | None,
) -> tuple[str, ...]:
    overrides: set[str] = set()

    if device and device != "auto":
        overrides.add("device")
    if engine and engine != "profile":
        overrides.add("engine")
    if _none_if_blank(model_size):
        overrides.add("model_size")
    if _none_if_blank(compute_type):
        overrides.add("compute_type")
    if _none_if_blank(beam_size):
        overrides.add("beam_size")
    if _none_if_blank(batch_size):
        overrides.add("batch_size")
    if _bool_form(audio_enhance):
        overrides.add("audio_enhance")
    if _bool_form(normalize_audio):
        overrides.add("normalize_audio")
    if _bool_form(remove_silence):
        overrides.add("remove_silence")

    return tuple(sorted(overrides))


def _safe_header_filename(filename: str) -> str:
    return (
        Path(filename)
        .name.replace("\\", "_")
        .replace("/", "_")
        .replace('"', "_")
        .replace("\r", "_")
        .replace("\n", "_")
    )


def _guess_media_type(path: Path) -> str:
    media_type, _encoding = mimetypes.guess_type(path.name)
    return media_type or "application/octet-stream"


def _is_inside_directory(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


_RESULT_NOT_LOADED = object()
_PRIVATE_RESULT_METADATA_KEYS = frozenset(
    {
        "directory",
        "directories",
        "file",
        "files",
        "path",
        "paths",
    }
)
_PRIVATE_RESULT_METADATA_SUFFIXES = (
    "_dir",
    "_directory",
    "_file",
    "_files",
    "_path",
    "_paths",
    "_root",
)


def _load_job_result(job: WebJob, artifact_store: ArtifactStore) -> dict[str, Any] | None:
    """Load a new filesystem-backed result or return a legacy inline result."""

    if not job.result:
        return None
    if artifact_store.is_reference(job.result):
        return artifact_store.load_json(job.id, job.result)
    return dict(job.result)


def _public_transcription_result(job: WebJob, result: Mapping[str, Any]) -> dict[str, Any]:
    """Project persisted pipeline output onto a filesystem-safe API payload.

    Persisted results intentionally keep local paths for recovery and artifact
    management. Those paths are implementation details and must never cross
    the public HTTP boundary. Path-bearing metadata is recursively replaced
    with schema-preserving empty values, while the top-level input name is
    restored from the already-sanitized durable job metadata.
    """

    projected = _redact_result_path_metadata(result)
    if not isinstance(projected, dict):  # Defensive guard for future refactors.
        projected = {}
    projected["input_file"] = _safe_header_filename(job.original_filename)
    projected["media_url"] = f"/api/jobs/{job.id}/media"
    return projected


def _redact_result_path_metadata(value: Any, *, key: str | None = None) -> Any:
    normalized_key = str(key or "").strip().lower()
    if normalized_key and _is_private_result_metadata_key(normalized_key):
        if isinstance(value, Mapping):
            return {}
        if isinstance(value, list | tuple):
            return []
        return None

    if isinstance(value, Mapping):
        return {
            str(item_key): _redact_result_path_metadata(item_value, key=str(item_key))
            for item_key, item_value in value.items()
        }
    if isinstance(value, list | tuple):
        return [_redact_result_path_metadata(item) for item in value]
    return value


def _is_private_result_metadata_key(key: str) -> bool:
    return key in _PRIVATE_RESULT_METADATA_KEYS or key.endswith(
        _PRIVATE_RESULT_METADATA_SUFFIXES
    )


def _download_urls(job: WebJob) -> dict[str, str]:
    return {kind: f"/api/jobs/{job.id}/download/{kind}" for kind in sorted((job.files or {}).keys())}


def _job_public_payload(
    job: WebJob,
    *,
    result: dict[str, Any] | None | object = _RESULT_NOT_LOADED,
) -> dict[str, Any]:
    """Build an explicit web payload without leaking ORM or filesystem paths."""

    result_payload = None if result is _RESULT_NOT_LOADED else result
    count_source = job.result if result is _RESULT_NOT_LOADED else result_payload
    return {
        "id": job.id,
        "status": job.status,
        "original_filename": job.original_filename,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "profile": job.profile,
        "language": job.language,
        "device": job.device,
        "engine": job.engine,
        "progress_message": job.progress_message,
        "error": job.error,
        "active_run_id": job.active_run_id,
        "attempt_number": job.attempt_number,
        "result": result_payload,
        "files": _download_urls(job),
        "segment_count": ArtifactStore.segment_count(
            count_source if isinstance(count_source, dict) else None
        ),
        "media_url": f"/media/{job.id}",
        "is_completed": job.status in COMPLETED_STATUSES,
        "is_active": job.status in ACTIVE_STATUSES,
    }


def _job_summary_response(job: WebJob) -> JobSummaryResponse:
    payload = _job_public_payload(job)
    return JobSummaryResponse(
        id=payload["id"],
        status=payload["status"],
        original_filename=payload["original_filename"],
        created_at=payload["created_at"],
        updated_at=payload["updated_at"],
        profile=payload["profile"],
        language=payload["language"],
        device=payload["device"],
        engine=payload["engine"],
        progress_message=payload["progress_message"],
        error=payload["error"],
        segment_count=payload["segment_count"],
        active_run_id=payload["active_run_id"],
        attempt_number=payload["attempt_number"],
        is_completed=payload["is_completed"],
        is_active=payload["is_active"],
        media_url=payload["media_url"],
        status_url=f"/api/jobs/{job.id}",
        result_url=f"/api/jobs/{job.id}/result" if job.result else None,
    )


def _job_run_response(run: Any) -> JobRunResponse:
    return JobRunResponse(
        id=run.id,
        attempt_number=run.attempt_number,
        status=run.status,
        worker_id=run.worker_id,
        created_at=run.created_at,
        claimed_at=run.claimed_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
        heartbeat_at=run.heartbeat_at,
        lease_expires_at=run.lease_expires_at,
        progress_stage=run.progress_stage,
        progress_percent=run.progress_percent,
        progress_message=run.progress_message,
        error_code=run.error_code,
        error_message=run.error_message,
        plan_version=run.plan_version,
        planner_version=run.planner_version,
        plan_hash=run.plan_hash,
        input_fingerprint=run.input_fingerprint,
        execution_plan_artifact_id=run.execution_plan_artifact_id,
        resume_from_run_id=run.resume_from_run_id,
        recovery_reason=run.recovery_reason,
        reused_chunks=run.reused_chunks,
        reused_audio_seconds=run.reused_audio_seconds,
        resumed_from_chunk=run.resumed_from_chunk,
        fresh_start_reason=run.fresh_start_reason,
        fallback_from_run_id=run.fallback_from_run_id,
        fallback_reason=run.fallback_reason,
        fallback_step=run.fallback_step,
        runtime_overrides=run.runtime_overrides,
        resource_evidence=run.resource_evidence,
    )


def _artifact_summary_response(job: WebJob, artifact: Any) -> ArtifactSummaryResponse:
    return ArtifactSummaryResponse(
        id=artifact.id,
        kind=artifact.kind,
        media_type=artifact.media_type,
        size_bytes=artifact.size_bytes,
        sha256=artifact.sha256 or None,
        schema_version=artifact.schema_version,
        created_at=artifact.created_at,
        download_url=f"/api/jobs/{job.id}/artifacts/{artifact.id}",
    )


def _job_detail_response(job: WebJob) -> JobDetailResponse:
    summary = _job_summary_response(job)
    return JobDetailResponse(
        **summary.model_dump(),
        events_url=f"/api/jobs/{job.id}/events",
        runs_url=f"/api/jobs/{job.id}/runs",
        files=_download_urls(job),
        active_run=_job_run_response(job.active_run) if job.active_run else None,
        artifacts=[_artifact_summary_response(job, item) for item in job.artifacts],
    )


def _legacy_job_roots(
    job: WebJob,
    *,
    result: dict[str, Any] | None,
    base_config: AppConfig,
    upload_dir: Path,
) -> list[Path]:
    """Return exact legacy directories that are demonstrably owned by a job."""

    roots = [upload_dir / job.id]
    uploaded_parent = Path(job.uploaded_path).expanduser().resolve(strict=False).parent
    if _is_inside_directory(uploaded_parent, upload_dir):
        roots.append(uploaded_parent)

    settings_sources: list[dict[str, Any]] = []
    if isinstance(job.settings, dict):
        settings_sources.append(job.settings)
    if isinstance(result, dict) and isinstance(result.get("settings"), dict):
        settings_sources.append(result["settings"])

    for settings in settings_sources:
        manifest_path = settings.get("manifest_path")
        if not manifest_path:
            continue
        manifest_parent = Path(str(manifest_path)).expanduser().resolve(strict=False).parent
        if any(
            _is_inside_directory(manifest_parent, allowed_root)
            for allowed_root in (base_config.output_dir, base_config.temp_dir)
        ):
            roots.append(manifest_parent)

    unique: dict[str, Path] = {}
    for root in roots:
        try:
            resolved = root.resolve(strict=False)
        except OSError:
            continue
        unique[str(resolved)] = resolved
    return list(unique.values())


def _resolve_download_path(
    job: WebJob,
    kind: str,
    *,
    store: JobRepository,
    artifact_store: ArtifactStore,
    base_config: AppConfig,
    upload_dir: Path,
) -> Path:
    """Resolve a download safely and lazily migrate trusted legacy exports."""

    stored_reference = (job.files or {}).get(kind)
    if not stored_reference:
        raise ArtifactNotFoundError(f"Unknown artifact kind: {kind}")

    try:
        return artifact_store.resolve(job.id, stored_reference)
    except ArtifactNotFoundError:
        raise
    except ArtifactSecurityError:
        pass

    try:
        legacy_path = Path(stored_reference).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ArtifactNotFoundError(f"Legacy artifact does not exist: {kind}") from exc

    result = _load_job_result(job, artifact_store)
    allowed_roots = _legacy_job_roots(
        job,
        result=result,
        base_config=base_config,
        upload_dir=upload_dir,
    )
    if not any(_is_inside_directory(legacy_path, root) for root in allowed_roots):
        raise ArtifactSecurityError("Legacy artifact is outside this job's allowed directories.")

    record = artifact_store.import_file(job.id, kind=kind, source=legacy_path, run_id=job.active_run_id)
    store.register_artifact(job.id, record=record)
    return artifact_store.resolve(job.id, record.relative_path)


def _event_label(stage: str) -> str:
    labels = {
        "created": "Queued",
        "queued": "Queued",
        "processing": "Claimed by worker",
        "claimed": "Claimed by worker",
        "worker": "Worker started",
        "preparing": "Preparing runtime",
        "validating": "Validating media",
        "probe": "Inspecting media",
        "planning": "Planning execution",
        "preparation": "Preparing audio",
        "segmentation": "Segmenting speech",
        "runtime": "Resolving runtime",
        "resource_exhausted": "GPU memory exhausted",
        "resource_fallback": "Resource fallback queued",
        "model": "Loading model",
        "audio": "Preparing audio",
        "vad": "Detecting speech",
        "chunking": "Splitting audio",
        "chunk_extract": "Extracting chunk",
        "transcribing": "Transcribing audio",
        "progress": "Transcription progress",
        "chunk_done": "Chunk completed",
        "postprocess": "Post-processing",
        "retry": "Quality retry",
        "repair": "Repairing uncertain regions",
        "reconciliation": "Reconciling boundaries",
        "assembly": "Building readable transcript",
        "postprocessing": "Post-processing transcript",
        "export": "Publishing artifacts",
        "speed_governor": "Speed governor",
        "silence_drop": "Silence guard",
        "context_guard": "Context Guard",
        "diarization": "Running diarization",
        "alignment": "Aligning words",
        "summary": "Building summary",
        "exporting": "Saving exports",
        "finalizing": "Finalizing result",
        "completed": "Completed",
        "done": "Completed",
        "cancelled": "Cancelled",
        "pending_deletion": "Pending deletion",
        "deleted": "Deleted",
        "failed": "Failed",
        "traceback": "Traceback",
        "metadata": "Metadata updated",
        "update": "Updated",
        "upsert": "Updated",
    }
    normalized = str(stage or "event").strip().lower()
    return labels.get(normalized, normalized.replace("_", " ").replace("-", " ").title())


def _event_state(stage: str) -> str:
    normalized = str(stage or "event").strip().lower()

    if normalized in {"failed", "traceback", "error", "resource_exhausted"}:
        return "danger"

    if normalized in {"cancelled", "pending_deletion", "deleted"}:
        return "neutral"

    if normalized in {"completed", "done"}:
        return "success"

    if normalized in {
        "processing",
        "claimed",
        "worker",
        "preparing",
        "validating",
        "probe",
        "planning",
        "preparation",
        "segmentation",
        "runtime",
        "resource_fallback",
        "model",
        "audio",
        "vad",
        "chunking",
        "chunk_extract",
        "transcribing",
        "progress",
        "chunk_done",
        "postprocess",
        "retry",
        "repair",
        "reconciliation",
        "assembly",
        "postprocessing",
        "export",
        "diarization",
        "alignment",
        "summary",
        "exporting",
        "finalizing",
    }:
        return "active"

    return "neutral"


def _timestamp_display(timestamp: str) -> str:
    value = str(timestamp or "").strip()

    if not value:
        return "—"

    # Keep this client-friendly and timezone-safe without introducing a new dependency.
    # Example: 2026-06-27T01:54:17+00:00 -> 2026-06-27 01:54:17 UTC
    return value.replace("T", " ").replace("+00:00", " UTC")


def _event_public_payload(event: Any) -> dict[str, Any]:
    stage = str(getattr(event, "stage", "event") or "event")
    message = str(getattr(event, "message", "") or "")
    timestamp = str(getattr(event, "timestamp", "") or "")

    return {
        "id": getattr(event, "id", None),
        "job_id": getattr(event, "job_id", ""),
        "run_id": getattr(event, "run_id", None),
        "stage": stage,
        "stage_label": _event_label(stage),
        "state": _event_state(stage),
        "message": message,
        "timestamp": timestamp,
        "timestamp_display": _timestamp_display(timestamp),
        "is_traceback": stage.lower() == "traceback",
    }


def _job_events_payload(store: JobRepository, job_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
    safe_limit = min(500, max(1, int(limit)))
    events = [_event_public_payload(event) for event in store.list_events(job_id, limit=safe_limit)]

    return sorted(
        events,
        key=lambda item: (
            str(item.get("timestamp") or ""),
            int(item.get("id") or 0),
        ),
    )


def _create_web_config_from_form(
    base_config: AppConfig,
    *,
    profile: str,
    language: str,
    device: str,
    engine: str,
    model_size: str,
    compute_type: str,
    beam_size: str,
    batch_size: str,
    audio_enhance: str | None,
    normalize_audio: str | None,
    remove_silence: str | None,
    word_timestamps: str | None,
    summary: str | None,
    chapters: str | None,
    action_items: str | None,
    keywords: str | None,
    diarize: str | None,
    min_speakers: str,
    max_speakers: str,
    export_docx: str | None,
) -> AppConfig:
    config = replace(
        base_config,
        profile=profile,
        language=language.lower(),
        device=device,
        engine=None if engine == "profile" else engine,
        model_size=_none_if_blank(model_size),
        compute_type=_none_if_blank(compute_type),
        beam_size=_int_or_none(beam_size),
        batch_size=_int_or_none(batch_size),
        audio_enhance=_bool_form(audio_enhance),
        normalize_audio=_bool_form(normalize_audio),
        remove_silence=_bool_form(remove_silence),
        explicit_overrides=_explicit_web_overrides(
            device=device,
            engine=engine,
            model_size=model_size,
            compute_type=compute_type,
            beam_size=beam_size,
            batch_size=batch_size,
            audio_enhance=audio_enhance,
            normalize_audio=normalize_audio,
            remove_silence=remove_silence,
        ),
        word_timestamps=True if _bool_form(word_timestamps) else base_config.word_timestamps,
        summary=_bool_form(summary),
        chapters=_bool_form(chapters),
        action_items=_bool_form(action_items),
        keywords=_bool_form(keywords),
        diarize=_bool_form(diarize),
        min_speakers=_int_or_none(min_speakers),
        max_speakers=_int_or_none(max_speakers),
        export_docx=_bool_form(export_docx),
        export_html=True,
        export_json=True,
        export_txt=True,
        export_txt_timestamps=True,
        export_srt=True,
        export_vtt=True,
        export_csv=True,
    )
    config.validate()
    return config


def _worker_runtime_payload(provider: WorkerStatusProvider | None) -> dict[str, Any]:
    """Normalize runtime status before exposing it to templates or polling."""

    fallback = {
        "mode": "external",
        "state": "stopped",
        "worker_id": None,
        "current_job_id": None,
        "alive": False,
        "ready": False,
        "accepting_jobs": False,
        "last_error": None,
    }
    if provider is None:
        return fallback

    try:
        raw = dict(provider())
    except Exception as exc:
        return {
            **fallback,
            "mode": "embedded",
            "state": "failed",
            "last_error": f"{type(exc).__name__}: {exc}",
        }

    mode = str(raw.get("mode") or "").strip().lower()
    state = str(raw.get("state") or "").strip().lower()
    if mode not in WORKER_RUNTIME_MODES:
        mode = "external"
    if state not in WORKER_RUNTIME_STATES:
        state = "failed"

    return {
        "mode": mode,
        "state": state,
        "worker_id": str(raw["worker_id"]) if raw.get("worker_id") else None,
        "current_job_id": str(raw["current_job_id"]) if raw.get("current_job_id") else None,
        "alive": bool(raw.get("alive")),
        "ready": bool(raw.get("ready")),
        "accepting_jobs": bool(raw.get("accepting_jobs")),
        "last_error": str(raw["last_error"]) if raw.get("last_error") else None,
    }


def _worker_hint(runtime: Mapping[str, Any]) -> dict[str, str]:
    """Build one consistent queued-job message for server rendering and polling."""

    mode = str(runtime.get("mode") or "external")
    state = str(runtime.get("state") or "stopped")

    if mode == "external":
        return {
            "state": state,
            "title": "Queued and waiting for an external worker.",
            "message": "Run python main.py worker --profile auto in a second terminal.",
        }
    if state in {"ready", "busy"}:
        return {
            "state": state,
            "title": "Queued — local worker is ready.",
            "message": "Processing will start automatically; no second terminal is required.",
        }
    if state == "starting":
        return {
            "state": state,
            "title": "Queued — local worker is starting.",
            "message": "Processing will begin as soon as the embedded worker is ready.",
        }
    if state == "draining":
        return {
            "state": state,
            "title": "Queued — server is shutting down.",
            "message": "This job remains durable and will be processed after the next server start.",
        }
    if state == "failed":
        return {
            "state": state,
            "title": "Queued — local worker is unavailable.",
            "message": "Restart the server and check /health/ready before submitting more work.",
        }
    return {
        "state": state,
        "title": "Queued — local worker is stopped.",
        "message": "Restart the server to resume durable queued jobs.",
    }


def _runtime_hint(runtime: Mapping[str, Any]) -> dict[str, str]:
    """Summarize the filesystem-safe ASR capability payload for the UI."""

    status = str(runtime.get("status") or "unknown")
    model = runtime.get("model")
    model_state = str(model.get("state") or "empty") if isinstance(model, Mapping) else "empty"

    if status == "preparing" or model_state == "loading":
        return {
            "state": "preparing",
            "title": "Preparing transcription model",
            "message": "The server remains responsive while model preparation runs.",
        }
    if status == "unavailable":
        if bool(runtime.get("strict")) and model_state == "empty":
            return {
                "state": "unavailable",
                "title": "Strict runtime is waiting for a model",
                "message": (
                    "Restart the server with --preload-model and a deterministic profile or model."
                ),
            }
        checks = runtime.get("checks")
        if isinstance(checks, list):
            for check in checks:
                if isinstance(check, Mapping) and check.get("status") == "failed":
                    message = str(check.get("message") or "ASR runtime is unavailable.")
                    return {
                        "state": "unavailable",
                        "title": "Transcription runtime unavailable",
                        "message": message,
                    }
        error = model.get("last_error_message") if isinstance(model, Mapping) else None
        return {
            "state": "unavailable",
            "title": "Transcription runtime unavailable",
            "message": str(error or "Run python main.py doctor for diagnostics."),
        }
    if model_state == "ready":
        return {
            "state": "ready",
            "title": "Transcription runtime ready",
            "message": "The ASR model is loaded in the process cache.",
        }
    if status == "disabled":
        return {
            "state": "disabled",
            "title": "Runtime preflight disabled",
            "message": "Model capability will be verified only when a job starts.",
        }
    if status in {"available", "degraded"}:
        return {
            "state": status,
            "title": "Transcription dependencies ready",
            "message": "The model will be loaded when the first matching job starts.",
        }
    return {
        "state": "unknown",
        "title": "Checking transcription runtime",
        "message": "Runtime capability information is not available yet.",
    }


def _accepted_payload(job: WebJob) -> JSONResponse:
    payload = TranscriptionAcceptedResponse(
        job_id=job.id,
        status="queued",
        status_url=f"/api/jobs/{job.id}",
        result_url=f"/api/jobs/{job.id}/result",
        events_url=f"/api/jobs/{job.id}/events",
        job_url=f"/jobs/{job.id}",
        media_url=f"/media/{job.id}",
    )
    return JSONResponse(
        payload.model_dump(),
        status_code=202,
        headers={
            "Location": payload.status_url,
            "Retry-After": "1",
        },
    )


async def _close_upload(upload: UploadFile | None) -> None:
    if upload is None:
        return
    with suppress(Exception):
        await upload.close()


def _log_internal_contract_error(error: ApiContractError, *, route: str) -> None:
    if error.error_type == "server_error":
        logger.error(
            "Transcription API failure: route=%s code=%s",
            route,
            error.code,
            exc_info=error.__cause__,
        )


def register_web_routes(
    app: FastAPI,
    base_config: AppConfig,
    *,
    store: JobRepository,
    artifact_store: ArtifactStore,
    transcript_workspace: TranscriptWorkspaceService,
    worker_status_provider: WorkerStatusProvider | None = None,
    runtime_status_provider: RuntimeStatusProvider | None = None,
) -> None:
    upload_dir = base_config.temp_dir / "web_uploads"
    submission_service = SubmissionService(
        upload_root=upload_dir,
        repository=store,
        max_upload_bytes=base_config.max_upload_bytes,
        max_media_duration_seconds=base_config.max_media_duration_seconds,
    )
    app.state.submission_service = submission_service

    def transcript_document_response(
        document: TranscriptDocument,
    ) -> TranscriptDocumentResponse:
        return TranscriptDocumentResponse.model_validate(document.to_dict())

    def transcript_etag(document: TranscriptDocument) -> str:
        return f'"r{document.revision}-{document.sha256}"'

    def ensure_transcript_document(job_id: str) -> tuple[WebJob, TranscriptDocument]:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job.status not in COMPLETED_STATUSES or not job.result:
            raise HTTPException(status_code=409, detail="job is not completed")
        existing = transcript_workspace.repository.get(job_id)
        if existing is not None:
            return job, existing
        try:
            result = _load_job_result(job, artifact_store)
        except ArtifactNotFoundError as exc:
            raise HTTPException(status_code=404, detail="result artifact not found") from exc
        except (ArtifactSecurityError, ArtifactStoreError) as exc:
            logger.exception("Transcript source artifact could not be loaded: job_id=%s", job_id)
            raise HTTPException(status_code=500, detail="result artifact could not be loaded") from exc
        if result is None:
            raise HTTPException(status_code=409, detail="job has no transcription result")
        try:
            document = transcript_workspace.ensure_document(job_id, result)
        except TranscriptValidationError as exc:
            logger.exception("Transcript workspace initialization failed: job_id=%s", job_id)
            raise HTTPException(status_code=500, detail="transcript workspace could not be initialized") from exc
        return job, document

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    if not STATIC_DIR.exists():
        STATIC_DIR.mkdir(parents=True, exist_ok=True)

    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static",
    )

    def current_worker_runtime() -> dict[str, Any]:
        return _worker_runtime_payload(worker_status_provider)

    def current_runtime_health() -> dict[str, Any]:
        if runtime_status_provider is None:
            return {
                "status": "unknown",
                "ready": False,
                "model": {"state": "empty"},
            }
        try:
            return dict(runtime_status_provider())
        except Exception:
            logger.exception("Runtime status provider failed")
            return {
                "status": "unavailable",
                "ready": False,
                "model": {"state": "failed"},
            }

    def render(
        request: Request,
        template: str,
        context: dict[str, Any] | None = None,
        *,
        status_code: int = 200,
    ):
        worker_runtime = current_worker_runtime()
        runtime_health = current_runtime_health()
        data: dict[str, Any] = {
            "request": request,
            "app_name": "Numen Script",
            "profiles": PROFILE_NAMES,
            "engines": ENGINE_NAMES,
            "default_config": base_config,
            "worker_runtime": worker_runtime,
            "worker_hint": _worker_hint(worker_runtime),
            "runtime_health": runtime_health,
            "runtime_hint": _runtime_hint(runtime_health),
        }

        if context:
            data.update(context)

        return templates.TemplateResponse(
            request=request,
            name=template,
            context=data,
            status_code=status_code,
        )

    @app.get("/", response_class=HTMLResponse, response_model=None)
    def dashboard(request: Request):
        jobs = [_job_public_payload(job) for job in store.list(limit=50)]

        stats = {
            "total": len(jobs),
            "done": sum(1 for job in jobs if job["status"] in COMPLETED_STATUSES),
            "running": sum(1 for job in jobs if job["status"] in {"running", "processing"}),
            "queued": sum(1 for job in jobs if job["status"] == "queued"),
            "failed": sum(1 for job in jobs if job["status"] == "failed"),
        }

        return render(
            request,
            "dashboard.html",
            {
                "jobs": jobs,
                "stats": stats,
            },
        )

    @app.get("/upload", response_class=HTMLResponse, response_model=None)
    def upload_page(request: Request):
        return render(request, "upload.html")

    @app.post("/upload", response_model=None)
    async def upload_file(
        request: Request,
        file: UploadFile | None = File(None),  # noqa: B008
        profile: str = Form("auto"),
        language: str = Form("auto"),
        device: str = Form("auto"),
        engine: str = Form("profile"),
        model_size: str = Form(""),
        compute_type: str = Form(""),
        beam_size: str = Form(""),
        batch_size: str = Form(""),
        audio_enhance: str | None = Form(None),
        normalize_audio: str | None = Form(None),
        remove_silence: str | None = Form(None),
        word_timestamps: str | None = Form(None),
        summary: str | None = Form(None),
        chapters: str | None = Form(None),
        action_items: str | None = Form(None),
        keywords: str | None = Form(None),
        diarize: str | None = Form(None),
        min_speakers: str = Form(""),
        max_speakers: str = Form(""),
        export_docx: str | None = Form(None),
    ):
        try:
            try:
                config = _create_web_config_from_form(
                    base_config,
                    profile=profile,
                    language=language,
                    device=device,
                    engine=engine,
                    model_size=model_size,
                    compute_type=compute_type,
                    beam_size=beam_size,
                    batch_size=batch_size,
                    audio_enhance=audio_enhance,
                    normalize_audio=normalize_audio,
                    remove_silence=remove_silence,
                    word_timestamps=word_timestamps,
                    summary=summary,
                    chapters=chapters,
                    action_items=action_items,
                    keywords=keywords,
                    diarize=diarize,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    export_docx=export_docx,
                )
            except (TypeError, ValueError) as exc:
                raise ApiContractError.invalid_request(
                    code="invalid_transcription_options",
                    message=str(exc),
                ) from exc

            submitted = await submission_service.submit(file, config=config)
            job = submitted.job

            if "application/json" in request.headers.get("accept", "").lower():
                return _accepted_payload(job)

            return RedirectResponse(url=f"/jobs/{job.id}", status_code=303)

        except ApiContractError as exc:
            await _close_upload(file)
            _log_internal_contract_error(exc, route="/upload")
            if request.headers.get("accept", "").lower().find("application/json") >= 0:
                return api_error_response(exc)
            return render(
                request,
                "upload.html",
                {"error": exc.message},
                status_code=exc.status_code,
            )

    @app.get("/jobs/{job_id}", response_class=HTMLResponse, response_model=None)
    def job_detail(request: Request, job_id: str):
        job = store.get(job_id)

        if job is None:
            return render(
                request,
                "error.html",
                {
                    "title": "Job not found",
                    "message": f"Job {job_id} does not exist.",
                },
            )

        try:
            result = _load_job_result(job, artifact_store)
        except ArtifactStoreError as exc:
            return render(
                request,
                "error.html",
                {
                    "title": "Result artifact error",
                    "message": str(exc),
                },
            )

        return render(
            request,
            "job_detail.html",
            {
                "job": _job_public_payload(job, result=result),
                "job_events": _job_events_payload(store, job_id, limit=100),
            },
        )

    @app.get("/jobs/{job_id}/poll", response_model=None)
    def job_poll(job_id: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        worker_runtime = current_worker_runtime()
        return {
            **_job_public_payload(job),
            "worker_runtime": worker_runtime,
            "worker_hint": _worker_hint(worker_runtime),
        }

    @app.post("/jobs/{job_id}/delete", response_model=None)
    def delete_job(job_id: str):
        store.delete(job_id)
        return RedirectResponse(url="/", status_code=303)

    @app.get("/editor/{job_id}", response_class=HTMLResponse, response_model=None)
    def editor(request: Request, job_id: str):
        job = store.get(job_id)

        if job is None:
            return render(
                request,
                "error.html",
                {
                    "title": "Job not found",
                    "message": f"Job {job_id} does not exist.",
                },
            )

        if job.status not in COMPLETED_STATUSES or not job.result:
            return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)

        try:
            result = _load_job_result(job, artifact_store)
        except ArtifactStoreError as exc:
            return render(
                request,
                "error.html",
                {
                    "title": "Result artifact error",
                    "message": str(exc),
                },
            )

        if result is None:
            return render(
                request,
                "error.html",
                {
                    "title": "Transcript unavailable",
                    "message": "The completed job has no readable transcript result.",
                },
            )

        try:
            transcript_document = transcript_workspace.ensure_document(job.id, result)
        except TranscriptValidationError:
            logger.exception("Transcript workspace initialization failed: job_id=%s", job.id)
            return render(
                request,
                "error.html",
                {
                    "title": "Transcript workspace error",
                    "message": "The transcript could not be opened safely.",
                },
                status_code=500,
            )

        return render(
            request,
            "editor.html",
            {
                "job": _job_public_payload(job, result=result),
                "result": result,
                "transcript_document": transcript_document.to_dict(),
            },
        )

    @app.get("/downloads/{job_id}/{kind}", response_model=None)
    def download_file(job_id: str, kind: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        try:
            path = _resolve_download_path(
                job,
                kind,
                store=store,
                artifact_store=artifact_store,
                base_config=base_config,
                upload_dir=upload_dir,
            )
        except ArtifactNotFoundError:
            return JSONResponse({"error": "file not found"}, status_code=404)
        except ArtifactSecurityError:
            return JSONResponse({"error": "artifact path is not allowed"}, status_code=403)
        except ArtifactStoreError:
            return JSONResponse({"error": "artifact could not be read"}, status_code=500)

        return FileResponse(path, filename=_safe_header_filename(path.name))

    @app.get("/media/{job_id}", response_model=None)
    def media_file(job_id: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        candidate_paths: list[Path] = []
        try:
            result = _load_job_result(job, artifact_store)
        except ArtifactStoreError:
            result = None

        if result:
            browser_media = result.get("browser_media_path")
            prepared_audio = result.get("prepared_audio_path")

            if browser_media:
                candidate_paths.append(Path(browser_media))
            if prepared_audio:
                candidate_paths.append(Path(prepared_audio))

        candidate_paths.append(Path(job.uploaded_path))

        path = next((item for item in candidate_paths if item.exists() and item.is_file()), None)

        if path is None:
            return JSONResponse({"error": "media file not found"}, status_code=404)

        allowed_roots = _legacy_job_roots(
            job,
            result=result,
            base_config=base_config,
            upload_dir=upload_dir,
        )
        allowed_roots.append(artifact_store.job_directory(job.id, create=False))
        if not any(_is_inside_directory(path, root) for root in allowed_roots):
            return JSONResponse({"error": "media file is outside allowed directories"}, status_code=403)

        media_type = _guess_media_type(path)
        safe_name = _safe_header_filename(path.name)

        return FileResponse(
            path,
            media_type=media_type,
            headers={
                "Content-Disposition": f'inline; filename="{safe_name}"',
                "Accept-Ranges": "bytes",
                "Cache-Control": "private, max-age=3600",
            },
        )

    @app.get("/api/jobs", response_model=JobListResponse)
    def api_jobs() -> JobListResponse:
        return JobListResponse(jobs=[_job_summary_response(job) for job in store.list(limit=100)])

    @app.get("/api/jobs/{job_id}", response_model=JobDetailResponse)
    def api_job(job_id: str) -> JobDetailResponse:
        job = store.get(job_id)

        if job is None:
            raise HTTPException(status_code=404, detail="job not found")

        return _job_detail_response(job)

    @app.get("/api/jobs/{job_id}/events", response_model=JobEventsResponse)
    def api_job_events(job_id: str, limit: int = 100):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        events = _job_events_payload(store, job_id, limit=limit)

        return JobEventsResponse(
            job_id=job.id,
            status=job.status,
            count=len(events),
            events=[JobEventResponse.model_validate(event) for event in events],
        )

    @app.get("/api/jobs/{job_id}/runs", response_model=JobRunsResponse)
    def api_job_runs(job_id: str) -> JobRunsResponse:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return JobRunsResponse(
            job_id=job.id,
            active_run_id=job.active_run_id,
            runs=[_job_run_response(run) for run in store.list_runs(job_id)],
        )

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobActionResponse)
    def api_cancel_job(job_id: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        if job.status in COMPLETED_STATUSES:
            return JSONResponse(
                {"error": "completed jobs cannot be cancelled", "status": job.status},
                status_code=409,
            )

        if job.status in {"failed", "cancelled"}:
            return JobActionResponse(
                job_id=job.id,
                status=job.status,
                job=_job_summary_response(job),
                events_url=f"/api/jobs/{job.id}/events",
            )

        canceler = getattr(store, "cancel_job", None)
        if not callable(canceler):
            return JSONResponse({"error": "job repository does not support cancellation"}, status_code=501)

        updated = canceler(job_id)

        if updated is None:
            return JSONResponse(
                {"error": "job could not be cancelled", "status": job.status},
                status_code=409,
            )

        return JobActionResponse(
            job_id=updated.id,
            status=updated.status,
            job=_job_summary_response(updated),
            events_url=f"/api/jobs/{updated.id}/events",
        )

    @app.post("/api/jobs/{job_id}/retry", response_model=JobRetryResponse)
    def api_retry_job(job_id: str):
        source = store.get(job_id)

        if source is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        if source.status not in {"failed", "cancelled"}:
            return JSONResponse(
                {"error": "only failed or cancelled jobs can be retried", "status": source.status},
                status_code=409,
            )

        if not Path(source.uploaded_path).exists():
            return JSONResponse(
                {"error": "original uploaded media file is missing", "status": source.status},
                status_code=409,
            )

        retryer = getattr(store, "retry_job", None)
        if not callable(retryer):
            return JSONResponse({"error": "job repository does not support retry"}, status_code=501)

        previous_run_id = source.active_run_id
        retried_job = retryer(job_id)

        if retried_job is None:
            return JSONResponse(
                {"error": "job could not be retried", "status": source.status},
                status_code=409,
            )

        if retried_job.active_run_id is None:
            raise HTTPException(status_code=500, detail="retry created no active run")

        return JobRetryResponse(
            job_id=retried_job.id,
            previous_run_id=previous_run_id,
            run_id=retried_job.active_run_id,
            attempt_number=retried_job.attempt_number,
            status=retried_job.status,
            job_url=f"/jobs/{retried_job.id}",
            status_url=f"/api/jobs/{retried_job.id}",
            events_url=f"/api/jobs/{retried_job.id}/events",
            runs_url=f"/api/jobs/{retried_job.id}/runs",
            job=_job_summary_response(retried_job),
        )

    @app.patch("/api/jobs/{job_id}", response_model=JobDetailResponse)
    async def api_update_job(job_id: str, request: Request):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        try:
            payload = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON payload"}, status_code=400)

        updates: dict[str, Any] = {}

        if "original_filename" in payload:
            next_name = str(payload.get("original_filename") or "").strip()

            if not next_name:
                return JSONResponse({"error": "original_filename cannot be empty"}, status_code=400)

            updates["original_filename"] = _safe_header_filename(next_name)

        if not updates:
            return JSONResponse({"error": "no supported fields to update"}, status_code=400)

        updated = store.update(job_id, **updates)

        if updated is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        store.add_event(job_id, "metadata", "Job metadata updated from web dashboard.")

        return _job_detail_response(updated)

    @app.delete("/api/jobs/{job_id}", response_model=JobDeletionResponse)
    def api_delete_job(job_id: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        deleted = store.delete(job_id)

        if not deleted:
            return JSONResponse(
                {"error": "active jobs must be cancelled before deletion", "status": job.status},
                status_code=409,
            )

        return JobDeletionResponse(
            job_id=job_id,
            status="pending_deletion",
        )

    @app.get("/api/jobs/{job_id}/result", response_model=None)
    def api_job_result(job_id: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        if job.status not in COMPLETED_STATUSES or job.result is None:
            return JSONResponse(
                {"error": "job is not completed", "status": job.status},
                status_code=409,
            )

        try:
            result = _load_job_result(job, artifact_store)
        except ArtifactNotFoundError:
            return JSONResponse({"error": "result artifact not found"}, status_code=404)
        except ArtifactSecurityError:
            return JSONResponse({"error": "result artifact path is not allowed"}, status_code=403)
        except ArtifactStoreError:
            return JSONResponse({"error": "result artifact could not be read"}, status_code=500)

        return _public_transcription_result(job, result)

    @app.get(
        "/api/jobs/{job_id}/transcript",
        response_model=TranscriptDocumentResponse,
    )
    def api_transcript_document(job_id: str, response: Response) -> TranscriptDocumentResponse:
        _job, document = ensure_transcript_document(job_id)
        response.headers["ETag"] = transcript_etag(document)
        response.headers["Cache-Control"] = "no-store"
        return transcript_document_response(document)

    @app.put(
        "/api/jobs/{job_id}/transcript",
        response_model=TranscriptSaveResponse,
    )
    def api_save_transcript(
        job_id: str,
        payload: TranscriptSaveRequest,
        response: Response,
    ):
        if payload.job_id != job_id:
            return JSONResponse(
                {
                    "error": {
                        "code": "transcript_job_mismatch",
                        "message": "Request job_id does not match the URL.",
                    }
                },
                status_code=400,
            )
        ensure_transcript_document(job_id)
        try:
            outcome = transcript_workspace.save_document(
                job_id,
                base_revision=payload.base_revision,
                base_sha256=payload.base_sha256,
                mutation_id=payload.mutation_id,
                segments=[item.model_dump() for item in payload.segments],
            )
        except TranscriptConflictError as exc:
            return JSONResponse(
                {
                    "error": {
                        "code": "transcript_revision_conflict",
                        "message": "A newer transcript revision already exists.",
                    },
                    "current": exc.current.to_dict(),
                },
                status_code=409,
                headers={"ETag": transcript_etag(exc.current), "Cache-Control": "no-store"},
            )
        except TranscriptMutationError as exc:
            return JSONResponse(
                {
                    "error": {
                        "code": "transcript_mutation_conflict",
                        "message": "The mutation id was already used for different content.",
                    },
                    "current": exc.current.to_dict(),
                },
                status_code=409,
                headers={"ETag": transcript_etag(exc.current), "Cache-Control": "no-store"},
            )
        except TranscriptValidationError as exc:
            return JSONResponse(
                {
                    "error": {
                        "code": "invalid_transcript_document",
                        "message": str(exc),
                    }
                },
                status_code=422,
            )
        except LookupError:
            return JSONResponse({"error": {"code": "transcript_not_found"}}, status_code=404)

        response.headers["ETag"] = transcript_etag(outcome.document)
        response.headers["Cache-Control"] = "no-store"
        return TranscriptSaveResponse(
            document=transcript_document_response(outcome.document),
            applied_revision=outcome.applied_revision,
            idempotent_replay=outcome.idempotent_replay,
        )

    @app.get(
        "/api/jobs/{job_id}/transcript/revisions",
        response_model=TranscriptRevisionListResponse,
    )
    def api_transcript_revisions(
        job_id: str,
        response: Response,
        limit: int = 100,
    ) -> TranscriptRevisionListResponse:
        _job, document = ensure_transcript_document(job_id)
        revisions = transcript_workspace.list_revisions(job_id, limit=limit)
        response.headers["Cache-Control"] = "no-store"
        return TranscriptRevisionListResponse(
            job_id=job_id,
            current_revision=document.revision,
            revisions=[
                TranscriptRevisionResponse.model_validate(item.to_dict()) for item in revisions
            ],
        )

    @app.post(
        "/api/jobs/{job_id}/transcript/revisions/{revision}/restore",
        response_model=TranscriptSaveResponse,
    )
    def api_restore_transcript_revision(
        job_id: str,
        revision: int,
        payload: TranscriptRestoreRequest,
        response: Response,
    ):
        if payload.job_id != job_id:
            return JSONResponse(
                {
                    "error": {
                        "code": "transcript_job_mismatch",
                        "message": "Request job_id does not match the URL.",
                    }
                },
                status_code=400,
            )
        ensure_transcript_document(job_id)
        try:
            outcome = transcript_workspace.restore_revision(
                job_id,
                revision,
                base_revision=payload.base_revision,
                base_sha256=payload.base_sha256,
                mutation_id=payload.mutation_id,
            )
        except TranscriptRevisionNotFoundError:
            return JSONResponse(
                {
                    "error": {
                        "code": "transcript_revision_not_found",
                        "message": "The requested transcript revision does not exist.",
                    }
                },
                status_code=404,
            )
        except (TranscriptConflictError, TranscriptMutationError) as exc:
            return JSONResponse(
                {
                    "error": {
                        "code": "transcript_revision_conflict",
                        "message": "A newer transcript revision already exists.",
                    },
                    "current": exc.current.to_dict(),
                },
                status_code=409,
                headers={"ETag": transcript_etag(exc.current), "Cache-Control": "no-store"},
            )
        except TranscriptNotFoundError:
            return JSONResponse({"error": {"code": "transcript_not_found"}}, status_code=404)

        response.headers["ETag"] = transcript_etag(outcome.document)
        response.headers["Cache-Control"] = "no-store"
        return TranscriptSaveResponse(
            document=transcript_document_response(outcome.document),
            applied_revision=outcome.applied_revision,
            idempotent_replay=outcome.idempotent_replay,
        )

    @app.get("/api/jobs/{job_id}/transcript/export/{format_name}", response_model=None)
    def api_export_transcript(
        job_id: str,
        format_name: str,
        include_timestamps: bool = True,
        include_speakers: bool = True,
        revision: int | None = None,
        sha256: str | None = None,
    ):
        job, document = ensure_transcript_document(job_id)
        if revision is not None:
            if revision < 1:
                return JSONResponse(
                    {"error": {"code": "invalid_transcript_revision"}},
                    status_code=400,
                )
            try:
                document = transcript_workspace.get_revision_document(job_id, revision)
            except TranscriptRevisionNotFoundError:
                return JSONResponse(
                    {"error": {"code": "transcript_revision_not_found"}},
                    status_code=404,
                )
        if sha256 is not None and sha256 != document.sha256:
            return JSONResponse(
                {
                    "error": {
                        "code": "transcript_export_revision_mismatch",
                        "message": "The requested revision checksum does not match.",
                    }
                },
                status_code=409,
                headers={"Cache-Control": "no-store"},
            )
        try:
            exported = transcript_workspace.export(
                document,
                format_name,
                include_timestamps=include_timestamps,
                include_speakers=include_speakers,
            )
        except ValueError:
            return JSONResponse(
                {
                    "error": {
                        "code": "unsupported_transcript_export",
                        "message": "Supported formats are txt, srt, vtt, and json.",
                    }
                },
                status_code=400,
            )

        filename = f"{Path(job.original_filename).stem or 'transcript'}.edited.{exported.extension}"
        safe_filename = _safe_header_filename(filename).encode("ascii", "ignore").decode() or (
            f"transcript-{job.id[:8]}.{exported.extension}"
        )
        return Response(
            content=exported.payload,
            media_type=exported.media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{safe_filename}"',
                "Cache-Control": "no-store",
                "ETag": transcript_etag(document),
                "X-Transcript-Revision": str(document.revision),
            },
        )

    @app.get("/api/jobs/{job_id}/artifacts/{artifact_id}", response_model=None)
    def api_artifact_download(job_id: str, artifact_id: str):
        job = store.get(job_id)
        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        artifact = store.get_artifact(job_id, artifact_id)
        if artifact is None:
            return JSONResponse({"error": "artifact not found"}, status_code=404)

        try:
            path = artifact_store.resolve(job_id, artifact.relative_path)
        except ArtifactNotFoundError:
            return JSONResponse({"error": "artifact file not found"}, status_code=404)
        except ArtifactSecurityError:
            return JSONResponse({"error": "artifact path is not allowed"}, status_code=403)
        except ArtifactStoreError:
            return JSONResponse({"error": "artifact could not be read"}, status_code=500)

        return FileResponse(
            path,
            media_type=artifact.media_type,
            filename=_safe_header_filename(path.name),
        )

    @app.get("/api/jobs/{job_id}/download/{kind}", response_model=None)
    def api_download(job_id: str, kind: str):
        return download_file(job_id, kind)

    @app.get("/api/jobs/{job_id}/media", response_model=None)
    def api_media(job_id: str):
        return media_file(job_id)

    @app.post(
        "/api/transcribe",
        response_model=TranscriptionAcceptedResponse,
        status_code=202,
    )
    async def api_transcribe(file: UploadFile | None = File(None)):  # noqa: B008
        try:
            submitted = await submission_service.submit(file, config=base_config)
            return _accepted_payload(submitted.job)
        except ApiContractError as exc:
            await _close_upload(file)
            _log_internal_contract_error(exc, route="/api/transcribe")
            return api_error_response(exc)

    @app.post("/v1/audio/transcriptions", response_model=None)
    async def openai_compatible(
        file: UploadFile | None = File(None),  # noqa: B008
        model: str | None = Form(None),
        language: str | None = Form(None),
        prompt: str | None = Form(None),
        temperature: str | None = Form(None),
        response_format: str = Form("json"),
    ):
        try:
            options = parse_compatibility_options(
                model=model,
                response_format=response_format,
                language=language,
                prompt=prompt,
                temperature=temperature,
            )
            ensure_sync_worker_available(current_worker_runtime())
            job_config = compatibility_job_config(base_config, options)
            submitted = await submission_service.submit(file, config=job_config)
            completed = await wait_for_completed_transcription(
                repository=store,
                artifact_store=artifact_store,
                job_id=submitted.job.id,
                timeout_seconds=base_config.api_transcription_wait_timeout_seconds,
                poll_interval_seconds=base_config.api_transcription_poll_interval_seconds,
            )
            return compatibility_response(
                completed,
                response_format=options.response_format,
            )
        except ApiContractError as exc:
            await _close_upload(file)
            _log_internal_contract_error(exc, route="/v1/audio/transcriptions")
            headers: dict[str, str] = {}
            if exc.job_id and exc.status_url:
                headers["X-Numen-Job-ID"] = exc.job_id
                headers["Location"] = exc.status_url
            if exc.status_code == 504:
                headers["Retry-After"] = "1"
            return api_error_response(exc, headers=headers)

    @app.get("/robots.txt", response_class=PlainTextResponse, response_model=None)
    def robots():
        return "User-agent: *\nDisallow: /\n"
