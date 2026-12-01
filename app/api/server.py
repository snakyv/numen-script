from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import RequestResponseEndpoint

from app import __version__
from app.api.errors import ApiContractError, api_error_response
from app.api.schemas.runtime import RuntimeHealthResponse
from app.asr.model_lifecycle import ASRRuntimeService
from app.core.config import AppConfig
from app.storage.artifact_store import ArtifactStore
from app.storage.database import database_maintenance_lock
from app.storage.job_gc import cancel_task, pending_deletion_gc_loop
from app.storage.repository import SQLiteJobRepository
from app.transcript.repository import TranscriptWorkspaceRepository
from app.transcript.service import TranscriptWorkspaceService
from app.web.routes import register_web_routes
from app.worker.supervisor import WorkerRuntimeSnapshot, WorkerSupervisor, external_worker_snapshot

WorkerSupervisorFactory = Callable[[AppConfig], WorkerSupervisor]
ASRRuntimeServiceFactory = Callable[[AppConfig], ASRRuntimeService]


def _is_cross_origin_write(request: Request) -> bool:
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return False

    fetch_site = request.headers.get("sec-fetch-site")
    if fetch_site in {"cross-site", "same-site"}:
        return True
    if fetch_site == "same-origin":
        # A reverse proxy may forward a different scheme or host to the app.
        return False

    origin = request.headers.get("origin")
    request_origin = f"{request.url.scheme}://{request.url.netloc}"
    return origin is not None and origin.lower() != request_origin.lower()


def create_app(
    config: AppConfig | None = None,
    *,
    embedded_worker: bool = False,
    worker_supervisor_factory: WorkerSupervisorFactory | None = None,
    asr_runtime_service_factory: ASRRuntimeServiceFactory | None = None,
) -> FastAPI:
    """Build the FastAPI application and its process-scoped resources."""

    resolved_config = config or AppConfig.from_env()
    repository = SQLiteJobRepository(resolved_config.job_db_path)
    artifact_store = ArtifactStore.from_database_path(resolved_config.job_db_path)
    transcript_workspace = TranscriptWorkspaceService(
        TranscriptWorkspaceRepository(repository.session_factory)
    )
    logger = logging.getLogger(__name__)
    runtime: dict[str, WorkerSupervisor | None] = {"supervisor": None}
    asr_runtime = (
        asr_runtime_service_factory(resolved_config)
        if asr_runtime_service_factory is not None
        else ASRRuntimeService(resolved_config, logger=logger)
    )

    def worker_snapshot() -> WorkerRuntimeSnapshot:
        supervisor = runtime["supervisor"]
        return supervisor.snapshot() if supervisor is not None else external_worker_snapshot()

    def worker_status_payload() -> dict[str, object]:
        return worker_snapshot().to_dict()

    def runtime_status_payload() -> dict[str, Any]:
        """Merge API preflight with model state owned by the managed worker."""

        payload = dict(asr_runtime.snapshot())
        supervisor = runtime["supervisor"]
        model_provider = (
            None if supervisor is None else getattr(supervisor, "model_runtime_snapshot", None)
        )
        worker_model = model_provider() if callable(model_provider) else None
        if not isinstance(worker_model, dict):
            return payload
        model = worker_model.get("model")
        preload = worker_model.get("preload")
        if not isinstance(model, dict) or not isinstance(preload, dict):
            return payload

        payload["model"] = model
        payload["preload"] = preload
        report = asr_runtime.report
        state = str(model.get("state", "empty"))
        stopping = payload.get("status") == "stopping"
        manager_failed = state in {"degraded", "failed"}
        strict_model_missing = bool(report is not None and report.strict and state != "ready")
        ready = bool(
            report is not None
            and report.ready
            and not manager_failed
            and not strict_model_missing
            and not stopping
        )
        if stopping:
            status = "stopping"
        elif state == "loading" and ready:
            status = "preparing"
        elif ready:
            status = "available" if bool(payload.get("enabled")) else "disabled"
        else:
            status = "unavailable"
        payload["ready"] = ready
        payload["status"] = status
        payload["exit_code"] = (
            report.exit_code if report is not None and report.exit_code else (0 if ready else 3)
        )
        return payload

    def database_is_ready() -> bool:
        try:
            with repository.engine.connect() as connection:
                connection.exec_driver_sql("SELECT 1 FROM jobs LIMIT 1")
            return True
        except Exception:
            logger.exception("Database readiness probe failed")
            return False

    def readiness_response() -> JSONResponse:
        database_ready = database_is_ready()
        worker = worker_snapshot()
        asr = runtime_status_payload()
        ready = database_ready and worker.ready and bool(asr.get("ready"))
        checks = {
            str(check.get("name")): str(check.get("status"))
            for check in asr.get("checks", [])
            if isinstance(check, dict)
        }
        return JSONResponse(
            {
                "status": "ready" if ready else "unavailable",
                "app": "Numen Script",
                "database": "ready" if database_ready else "unavailable",
                "worker": worker.to_dict(),
                "media": {
                    "ffmpeg": checks.get("ffmpeg", "unknown"),
                    "ffprobe": checks.get("ffprobe", "unknown"),
                },
                "asr": asr,
            },
            status_code=200 if ready else 503,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        gc_task: asyncio.Task[None] | None = None
        supervisor: WorkerSupervisor | None = None
        app.state.config = resolved_config
        app.state.job_repository = repository
        app.state.artifact_store = artifact_store
        app.state.transcript_workspace = transcript_workspace
        app.state.worker_mode = "embedded" if embedded_worker else "external"
        app.state.worker_supervisor = None
        app.state.asr_runtime_service = asr_runtime

        try:
            try:

                def migrate_legacy_results() -> int:
                    with database_maintenance_lock(resolved_config.job_db_path):
                        return repository.migrate_legacy_inline_results(artifact_store)

                migrated = await asyncio.to_thread(migrate_legacy_results)
                if migrated:
                    logger.info("Migrated legacy inline transcript results: %d", migrated)
            except Exception:
                logger.exception("Legacy inline result migration failed; compatibility reads remain enabled")

            try:
                await asyncio.to_thread(asr_runtime.refresh)
            except Exception:
                logger.exception("ASR runtime preflight failed unexpectedly")

            if embedded_worker:
                factory = worker_supervisor_factory or WorkerSupervisor
                supervisor = factory(resolved_config)
                runtime["supervisor"] = supervisor
                app.state.worker_supervisor = supervisor
                started = await asyncio.to_thread(
                    supervisor.start,
                    wait_until_ready=not resolved_config.asr_model_preload,
                )
                if not resolved_config.asr_model_preload and not started.ready:
                    raise RuntimeError(
                        "Embedded worker did not become ready: "
                        f"state={started.state.value} error={started.last_error or 'unknown'}"
                    )

            if resolved_config.job_gc_enabled:
                gc_task = asyncio.create_task(
                    pending_deletion_gc_loop(
                        repository,
                        resolved_config,
                        logger,
                        artifact_store,
                    ),
                    name="numen-job-gc",
                )

            yield
        finally:
            if supervisor is not None:
                await asyncio.to_thread(supervisor.stop)
            await asyncio.to_thread(asr_runtime.stop)
            await cancel_task(gc_task)
            repository.close()

    app = FastAPI(
        title="Numen Script",
        version=__version__,
        description="Local-first speech intelligence web interface and API.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def protect_browser_requests(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if _is_cross_origin_write(request):
            response = api_error_response(
                ApiContractError.invalid_request(
                    code="cross_origin_request",
                    message="Open Numen Script directly to submit or modify a transcription.",
                    status_code=403,
                )
            )
        else:
            response = await call_next(request)
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return {
            "status": "ok",
            "app": "Numen Script",
        }

    @app.get("/health/ready", response_model=None)
    def health_ready():
        return readiness_response()

    @app.get("/health", response_model=None)
    def health():
        return readiness_response()

    @app.get("/api/runtime", response_model=RuntimeHealthResponse)
    def runtime_capabilities() -> RuntimeHealthResponse:
        return RuntimeHealthResponse.model_validate(runtime_status_payload())

    register_web_routes(
        app,
        resolved_config,
        store=repository,
        artifact_store=artifact_store,
        transcript_workspace=transcript_workspace,
        worker_status_provider=worker_status_payload,
        runtime_status_provider=runtime_status_payload,
    )
    return app


def run_server(
    host: str,
    port: int,
    config: AppConfig | None = None,
    *,
    embedded_worker: bool = True,
) -> None:
    try:
        import uvicorn
    except Exception as exc:
        raise RuntimeError("Для server нужен uvicorn. Выполните: pip install -r requirements.txt") from exc

    uvicorn.run(
        create_app(config, embedded_worker=embedded_worker),
        host=host,
        port=port,
    )
