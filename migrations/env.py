from __future__ import annotations

import os
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, event, pool
from sqlalchemy.engine import Engine, make_url

from app.storage.database import configure_sqlite_connection, database_maintenance_lock
from app.storage.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _should_use_job_db_path_environment() -> bool:
    """Return whether ``JOB_DB_PATH`` may override Alembic's configured URL.

    Real Alembic CLI invocations should honor ``JOB_DB_PATH``. Programmatic
    Alembic calls, including migration tests, commonly set ``sqlalchemy.url``
    explicitly and must remain isolated from application environment variables
    loaded elsewhere in the process. Programmatic callers can opt in by setting
    ``config.attributes["use_job_db_path_env"] = True``.
    """

    explicit_preference = config.attributes.get("use_job_db_path_env")
    if explicit_preference is not None:
        return bool(explicit_preference)
    return config.cmd_opts is not None


def _configure_cli_database() -> None:
    if config.attributes.get("connection") is not None:
        return

    configured_path = os.getenv("JOB_DB_PATH")
    if configured_path and _should_use_job_db_path_environment():
        database_path = Path(configured_path).expanduser()
        database_path.parent.mkdir(parents=True, exist_ok=True)
        config.set_main_option("sqlalchemy.url", f"sqlite:///{database_path.as_posix()}")

    database_url = make_url(config.get_main_option("sqlalchemy.url"))
    if database_url.get_backend_name() == "sqlite" and database_url.database:
        database_path = Path(database_url.database).expanduser()
        config.attributes.setdefault("artifact_root", str(database_path.parent / "artifacts"))


_configure_cli_database()


def run_migrations_offline() -> None:
    """Run migrations without creating an Engine."""

    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations with either an injected or Alembic-owned connection."""

    injected_connection = config.attributes.get("connection")
    if injected_connection is not None:
        context.configure(
            connection=injected_connection,
            target_metadata=target_metadata,
            render_as_batch=injected_connection.dialect.name == "sqlite",
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    if connectable.dialect.name == "sqlite":
        event.listen(connectable, "connect", configure_sqlite_connection)
        database_url = make_url(config.get_main_option("sqlalchemy.url"))
        if not database_url.database:
            raise RuntimeError("SQLite Alembic URL must contain a database path.")
        with database_maintenance_lock(Path(database_url.database)):
            _run_with_connection(connectable)
        return

    _run_with_connection(connectable)


def _run_with_connection(connectable: Engine) -> None:
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=connection.dialect.name == "sqlite",
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
