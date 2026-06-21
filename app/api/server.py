from __future__ import annotations

import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app.core.config import AppConfig
from app.core.pipeline import LocalTranscriber
from app.media.file_utils import validate_input_file
from app.ui.logger import setup_logger

JOBS: dict[str, dict[str, Any]] = {}
EXECUTOR = ThreadPoolExecutor(max_workers=2)
UPLOAD_DIR = Path(".temp/api_uploads")


def create_app(config: AppConfig | None = None):
    try:
        from fastapi import FastAPI, File, UploadFile
        from fastapi.responses import FileResponse, JSONResponse
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Для server нужен fastapi и uvicorn. Выполните: pip install -r requirements.txt") from exc

    config = config or AppConfig.from_env()
    app = FastAPI(title="Transcriber Pro API", version="2.0.0")

    def _run_job(job_id: str, file_path: Path) -> None:
        logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)
        JOBS[job_id]["status"] = "running"
        try:
            transcriber = LocalTranscriber(config, logger)
            result, saved = transcriber.transcribe_file(file_path)
            JOBS[job_id].update({
                "status": "done",
                "result": result.to_dict(),
                "files": {k: str(v) for k, v in saved.items()},
            })
        except Exception as exc:
            JOBS[job_id].update({"status": "failed", "error": str(exc)})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/transcribe")
    async def transcribe(file: UploadFile = File(...)):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        dest = UPLOAD_DIR / f"{job_id}{suffix}"
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        JOBS[job_id] = {"status": "queued", "input": str(dest)}
        EXECUTOR.submit(_run_job, job_id, dest)
        return {"job_id": job_id, "status": "queued"}

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str):
        if job_id not in JOBS:
            return JSONResponse({"error": "job not found"}, status_code=404)
        payload = dict(JOBS[job_id])
        payload.pop("result", None)
        return payload

    @app.get("/jobs/{job_id}/result")
    def job_result(job_id: str):
        if job_id not in JOBS:
            return JSONResponse({"error": "job not found"}, status_code=404)
        if JOBS[job_id].get("status") != "done":
            return JSONResponse({"error": "job is not done", "status": JOBS[job_id].get("status")}, status_code=409)
        return JOBS[job_id]["result"]

    @app.get("/jobs/{job_id}/download/{kind}")
    def job_download(job_id: str, kind: str):
        if job_id not in JOBS:
            return JSONResponse({"error": "job not found"}, status_code=404)
        path = JOBS[job_id].get("files", {}).get(kind)
        if not path or not Path(path).exists():
            return JSONResponse({"error": "file not found"}, status_code=404)
        return FileResponse(path)

    @app.post("/v1/audio/transcriptions")
    async def openai_compatible(file: UploadFile = File(...)):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        dest = UPLOAD_DIR / f"{job_id}{suffix}"
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)
        transcriber = LocalTranscriber(config, logger)
        result, _ = transcriber.transcribe_file(validate_input_file(dest))
        return {"text": result.full_text(), "segments": [s.to_dict() for s in result.segments]}

    return app


def run_server(host: str, port: int, config: AppConfig | None = None) -> None:
    try:
        import uvicorn
    except Exception as exc:
        raise RuntimeError("Для server нужен uvicorn. Выполните: pip install -r requirements.txt") from exc
    uvicorn.run(create_app(config), host=host, port=port)
