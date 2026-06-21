from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI

from app.core.config import AppConfig
from app.web.routes import register_web_routes


EXECUTOR = ThreadPoolExecutor(max_workers=2)


def create_app(config: AppConfig | None = None) -> FastAPI:
    config = config or AppConfig.from_env()

    app = FastAPI(
        title="Numen Script",
        version="2.1.0",
        description="Local-first speech intelligence web interface and API.",
    )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "app": "Numen Script",
        }

    register_web_routes(app, config, EXECUTOR)

    return app


def run_server(host: str, port: int, config: AppConfig | None = None) -> None:
    try:
        import uvicorn
    except Exception as exc:
        raise RuntimeError(
            "Для server нужен uvicorn. Выполните: pip install -r requirements.txt"
        ) from exc

    uvicorn.run(create_app(config), host=host, port=port)