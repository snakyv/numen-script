import mimetypes
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.core.config import AppConfig, ENGINE_NAMES, PROFILE_NAMES
from app.core.pipeline import LocalTranscriber
from app.core.exceptions import MediaError
from app.media.file_utils import MEDIA_EXTENSIONS, validate_input_file
from app.media.probe import get_media_duration_seconds
from app.storage.repository import JobRepository, SQLiteJobRepository, WebJob, utc_now
from app.ui.logger import setup_logger


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"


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


def _safe_filename(filename: str) -> str:
    raw = Path(filename or "upload.wav").name.strip() or "upload.wav"
    suffix = Path(raw).suffix.lower()

    if suffix not in MEDIA_EXTENSIONS:
        raise ValueError(f"Unsupported media file extension: {suffix or '(empty)'}")

    return raw




def _format_size_limit(size_bytes: int) -> str:
    gib = size_bytes / (1024 ** 3)
    if gib >= 1:
        return f"{gib:.2f} GB"
    mib = size_bytes / (1024 ** 2)
    return f"{mib:.0f} MB"


async def _save_upload_with_limit(
    upload: UploadFile,
    destination: Path,
    *,
    max_bytes: int,
) -> int:
    """Stream an UploadFile to disk while enforcing a hard size limit."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    bytes_written = 0
    chunk_size = 1024 * 1024

    try:
        with destination.open("wb") as target:
            while True:
                chunk = await upload.read(chunk_size)

                if not chunk:
                    break

                bytes_written += len(chunk)

                if bytes_written > max_bytes:
                    raise ValueError(
                        "Uploaded file is too large. "
                        f"Limit: {_format_size_limit(max_bytes)}."
                    )

                target.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    if bytes_written <= 0:
        destination.unlink(missing_ok=True)
        raise ValueError("Uploaded file is empty.")

    return bytes_written


def _validate_uploaded_media_limits(
    path: Path,
    *,
    max_duration_seconds: int,
) -> float:
    """Validate media duration with ffprobe before accepting a job."""

    try:
        duration = get_media_duration_seconds(path)
    except MediaError as exc:
        path.unlink(missing_ok=True)
        raise ValueError(f"Could not inspect uploaded media with ffprobe: {exc}") from exc

    if duration <= 0:
        path.unlink(missing_ok=True)
        raise ValueError("Uploaded file has no measurable media duration.")

    if duration > max_duration_seconds:
        path.unlink(missing_ok=True)
        raise ValueError(
            "Uploaded media is too long. "
            f"Limit: {max_duration_seconds} seconds, got: {duration:.1f} seconds."
        )

    return duration


def _safe_header_filename(filename: str) -> str:
    return (
        Path(filename).name
        .replace("\\", "_")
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


def _job_public_payload(job: WebJob) -> dict[str, Any]:
    payload = job.to_dict()

    if payload.get("result"):
        payload["segment_count"] = len(payload["result"].get("segments", []))
    else:
        payload["segment_count"] = 0

    payload["media_url"] = f"/media/{job.id}"

    return payload


def _run_transcription_job(
    job_id: str,
    input_path: Path,
    config: AppConfig,
    store: JobRepository,
) -> None:
    store.update(
        job_id,
        status="running",
        progress_message="Loading model and preparing audio...",
    )
    store.add_event(job_id, "running", "Loading model and preparing audio...")

    logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)

    try:
        transcriber = LocalTranscriber(config, logger)

        store.update(
            job_id,
            progress_message="Transcribing audio/video...",
        )
        store.add_event(job_id, "transcribing", "Transcribing audio/video...")

        result, saved = transcriber.transcribe_file(validate_input_file(input_path))

        store.update(
            job_id,
            status="done",
            progress_message="Completed",
            result=result.to_dict(),
            files={key: str(path) for key, path in saved.items()},
            profile=result.profile_name,
            device=result.device,
            engine=result.settings.get("engine", config.engine or "profile"),
            settings=result.settings,
            error=None,
        )

        telemetry = result.pipeline_telemetry
        if telemetry is not None:
            store.add_metrics(
                job_id,
                execution_time=telemetry.processing_seconds,
                chunks_processed=telemetry.chunk_count,
            )

        store.add_event(job_id, "done", "Completed")

    except Exception as exc:
        store.update(
            job_id,
            status="failed",
            progress_message="Failed",
            error=str(exc),
        )
        store.add_event(job_id, "failed", str(exc))


def register_web_routes(
    app: FastAPI,
    base_config: AppConfig,
    executor: ThreadPoolExecutor | None = None,
) -> None:
    executor = executor or ThreadPoolExecutor(max_workers=2)

    upload_dir = base_config.temp_dir / "web_uploads"
    store = SQLiteJobRepository(base_config.job_db_path)

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    if not STATIC_DIR.exists():
        STATIC_DIR.mkdir(parents=True, exist_ok=True)

    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static",
    )

    def render(
        request: Request,
        template: str,
        context: dict[str, Any] | None = None,
    ):
        data: dict[str, Any] = {
            "request": request,
            "app_name": "Numen Script",
            "profiles": PROFILE_NAMES,
            "engines": ENGINE_NAMES,
            "default_config": base_config,
        }

        if context:
            data.update(context)

        return templates.TemplateResponse(template, data)

    @app.get("/", response_class=HTMLResponse, response_model=None)
    def dashboard(request: Request):
        jobs = [_job_public_payload(job) for job in store.list(limit=50)]

        stats = {
            "total": len(jobs),
            "done": sum(1 for job in jobs if job["status"] == "done"),
            "running": sum(1 for job in jobs if job["status"] == "running"),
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

    @app.post("/upload", response_class=HTMLResponse, response_model=None)
    async def upload_file(
        request: Request,
        file: UploadFile = File(...),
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
            filename = _safe_filename(file.filename or "upload.wav")

            job_id = uuid.uuid4().hex
            job_dir = upload_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)

            destination = job_dir / filename

            upload_size = await _save_upload_with_limit(
                file,
                destination,
                max_bytes=base_config.max_upload_bytes,
            )
            media_duration = _validate_uploaded_media_limits(
                destination,
                max_duration_seconds=base_config.max_media_duration_seconds,
            )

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

            now = utc_now()

            job = WebJob(
                id=job_id,
                status="queued",
                original_filename=filename,
                uploaded_path=str(destination),
                created_at=now,
                updated_at=now,
                profile=config.profile,
                language=config.language,
                device=config.device or "auto",
                engine=config.engine or "profile",
                progress_message="Queued",
                settings={
                    "audio_enhance": config.audio_enhance,
                    "normalize_audio": config.normalize_audio,
                    "remove_silence": config.remove_silence,
                    "word_timestamps": config.word_timestamps,
                    "summary": config.summary,
                    "chapters": config.chapters,
                    "action_items": config.action_items,
                    "keywords": config.keywords,
                    "diarize": config.diarize,
                    "export_docx": config.export_docx,
                    "upload_size_bytes": upload_size,
                    "media_duration_seconds": media_duration,
                },
            )

            store.create(job)

            executor.submit(
                _run_transcription_job,
                job_id,
                destination,
                config,
                store,
            )

            return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)

        except Exception as exc:
            return render(
                request,
                "upload.html",
                {
                    "error": str(exc),
                },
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

        return render(
            request,
            "job_detail.html",
            {
                "job": _job_public_payload(job),
            },
        )

    @app.get("/jobs/{job_id}/poll", response_model=None)
    def job_poll(job_id: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        return _job_public_payload(job)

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

        if job.status != "done" or not job.result:
            return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)

        return render(
            request,
            "editor.html",
            {
                "job": _job_public_payload(job),
                "result": job.result,
            },
        )

    @app.get("/downloads/{job_id}/{kind}", response_model=None)
    def download_file(job_id: str, kind: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        path = job.files.get(kind)

        if not path or not Path(path).exists():
            return JSONResponse({"error": "file not found"}, status_code=404)

        return FileResponse(path, filename=Path(path).name)

    @app.get("/media/{job_id}", response_model=None)
    def media_file(job_id: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        candidate_paths: list[Path] = []

        if job.result:
            browser_media = job.result.get("browser_media_path")
            prepared_audio = job.result.get("prepared_audio_path")

            if browser_media:
                candidate_paths.append(Path(browser_media))
            if prepared_audio:
                candidate_paths.append(Path(prepared_audio))

        if job.files.get("browser_media"):
            candidate_paths.append(Path(job.files["browser_media"]))
        if job.files.get("prepared_audio"):
            candidate_paths.append(Path(job.files["prepared_audio"]))

        candidate_paths.append(Path(job.uploaded_path))

        path = next((item for item in candidate_paths if item.exists() and item.is_file()), None)

        if path is None:
            return JSONResponse({"error": "media file not found"}, status_code=404)

        allowed_roots = [upload_dir, base_config.output_dir, base_config.temp_dir]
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

    @app.get("/api/jobs", response_model=None)
    def api_jobs():
        return {
            "jobs": [_job_public_payload(job) for job in store.list(limit=100)]
        }

    @app.get("/api/jobs/{job_id}", response_model=None)
    def api_job(job_id: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        return _job_public_payload(job)

    @app.get("/api/jobs/{job_id}/result", response_model=None)
    def api_job_result(job_id: str):
        job = store.get(job_id)

        if job is None:
            return JSONResponse({"error": "job not found"}, status_code=404)

        if job.status != "done" or job.result is None:
            return JSONResponse(
                {
                    "error": "job is not done",
                    "status": job.status,
                },
                status_code=409,
            )

        return job.result

    @app.get("/api/jobs/{job_id}/download/{kind}", response_model=None)
    def api_download(job_id: str, kind: str):
        return download_file(job_id, kind)

    @app.get("/api/jobs/{job_id}/media", response_model=None)
    def api_media(job_id: str):
        return media_file(job_id)

    @app.post("/api/transcribe", response_model=None)
    async def api_transcribe(file: UploadFile = File(...)):
        filename = _safe_filename(file.filename or "upload.wav")

        job_id = uuid.uuid4().hex
        job_dir = upload_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        destination = job_dir / filename

        upload_size = await _save_upload_with_limit(
            file,
            destination,
            max_bytes=base_config.max_upload_bytes,
        )
        media_duration = _validate_uploaded_media_limits(
            destination,
            max_duration_seconds=base_config.max_media_duration_seconds,
        )

        now = utc_now()

        job = WebJob(
            id=job_id,
            status="queued",
            original_filename=filename,
            uploaded_path=str(destination),
            created_at=now,
            updated_at=now,
            profile=base_config.profile,
            language=base_config.language,
            device=base_config.device or "auto",
            engine=base_config.engine or "profile",
            settings={
                "upload_size_bytes": upload_size,
                "media_duration_seconds": media_duration,
            },
        )

        store.create(job)

        executor.submit(
            _run_transcription_job,
            job_id,
            destination,
            base_config,
            store,
        )

        return {
            "job_id": job_id,
            "status": "queued",
            "status_url": f"/api/jobs/{job_id}",
            "media_url": f"/media/{job_id}",
        }

    @app.post("/v1/audio/transcriptions", response_model=None)
    async def openai_compatible(file: UploadFile = File(...)):
        filename = _safe_filename(file.filename or "upload.wav")

        job_id = uuid.uuid4().hex
        job_dir = upload_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        destination = job_dir / filename

        await _save_upload_with_limit(
            file,
            destination,
            max_bytes=base_config.max_upload_bytes,
        )
        _validate_uploaded_media_limits(
            destination,
            max_duration_seconds=base_config.max_media_duration_seconds,
        )

        logger = setup_logger(
            base_config.log_dir,
            privacy_mode=base_config.privacy_mode,
        )

        transcriber = LocalTranscriber(base_config, logger)
        result, _saved = transcriber.transcribe_file(validate_input_file(destination))

        return {
            "text": result.full_text(),
            "segments": [segment.to_dict() for segment in result.segments],
        }

    @app.get("/robots.txt", response_class=PlainTextResponse, response_model=None)
    def robots():
        return "User-agent: *\nDisallow: /\n"