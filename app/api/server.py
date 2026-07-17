from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.core.config import AppConfig
from app.storage.artifact_store import ArtifactStore
from app.storage.database import database_maintenance_lock
from app.storage.job_gc import cancel_task, pending_deletion_gc_loop
from app.storage.repository import SQLiteJobRepository
from app.web.routes import register_web_routes


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Build the FastAPI application and its process-scoped resources."""

    resolved_config = config or AppConfig.from_env()
    repository = SQLiteJobRepository(resolved_config.job_db_path)
    artifact_store = ArtifactStore.from_database_path(resolved_config.job_db_path)
    logger = logging.getLogger(__name__)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        gc_task: asyncio.Task[None] | None = None
        app.state.config = resolved_config
        app.state.job_repository = repository
        app.state.artifact_store = artifact_store

        try:

            def migrate_legacy_results() -> int:
                with database_maintenance_lock(resolved_config.job_db_path):
                    return repository.migrate_legacy_inline_results(artifact_store)

            migrated = await asyncio.to_thread(migrate_legacy_results)
            if migrated:
                logger.info("Migrated legacy inline transcript results: %d", migrated)
        except Exception:
            logger.exception("Legacy inline result migration failed; compatibility reads remain enabled")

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

        try:
            yield
        finally:
            await cancel_task(gc_task)
            repository.close()

    app = FastAPI(
        title="Numen Script",
        version=__version__,
        description="Local-first speech intelligence web interface and API.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "app": "Numen Script",
        }

    register_web_routes(
        app,
        resolved_config,
        store=repository,
        artifact_store=artifact_store,
    )
    return app


def run_server(host: str, port: int, config: AppConfig | None = None) -> None:
    try:
        import uvicorn
    except Exception as exc:
        raise RuntimeError("Для server нужен uvicorn. Выполните: pip install -r requirements.txt") from exc

    uvicorn.run(create_app(config), host=host, port=port)
