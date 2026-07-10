from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, event, inspect
from sqlalchemy.engine import Engine

_MIGRATION_LOCK_TIMEOUT_SECONDS = 60.0
_MIGRATION_BACKUP_RETENTION = 3


def configure_sqlite_connection(dbapi_connection: Any, _connection_record: Any) -> None:
    """Apply mandatory SQLite integrity and concurrency settings per connection."""

    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=5000")
    finally:
        cursor.close()


def create_sqlite_engine(db_path: Path | str, *, echo: bool = False) -> Engine:
    """Create the application SQLite engine with production-safe pragmas."""

    resolved_path = Path(db_path).expanduser()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{resolved_path.as_posix()}",
        echo=echo,
        future=True,
        connect_args={"check_same_thread": False, "timeout": 5.0},
    )
    event.listen(engine, "connect", configure_sqlite_connection)
    return engine


def upgrade_database(engine: Engine, *, db_path: Path | str) -> Path | None:
    """Safely upgrade SQLite to the latest bundled Alembic revision.

    A cross-process file lock serializes migrations between the API and local
    worker. Existing non-empty databases receive a consistent SQLite backup
    before any pending migration is applied.
    """

    resolved_path = Path(db_path).expanduser()
    existed_before_upgrade = resolved_path.is_file() and resolved_path.stat().st_size > 0

    with database_maintenance_lock(resolved_path):
        config = _build_alembic_config(engine, resolved_path)
        if not _migration_is_pending(engine, config):
            return None

        backup_path = None
        if existed_before_upgrade and _database_has_application_tables(engine):
            backup_path = _backup_sqlite_database(resolved_path)

        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        return backup_path


def _build_alembic_config(engine: Engine, db_path: Path) -> Config:
    project_root = Path(__file__).resolve().parents[2]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.set_main_option("sqlalchemy.url", str(engine.url))
    config.attributes["artifact_root"] = str(db_path.parent / "artifacts")
    return config


def _migration_is_pending(engine: Engine, config: Config) -> bool:
    expected_heads = set(ScriptDirectory.from_config(config).get_heads())
    with engine.connect() as connection:
        current_heads = set(MigrationContext.configure(connection).get_current_heads())
    return current_heads != expected_heads


def _database_has_application_tables(engine: Engine) -> bool:
    with engine.connect() as connection:
        tables = set(inspect(connection).get_table_names())
    return bool(tables - {"alembic_version"})


def _backup_sqlite_database(db_path: Path) -> Path:
    backup_directory = db_path.parent / "backups"
    backup_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    backup_path = backup_directory / f"{db_path.stem}.pre_migration.{timestamp}.sqlite3"

    source = sqlite3.connect(str(db_path), timeout=30.0)
    destination = sqlite3.connect(str(backup_path), timeout=30.0)
    try:
        source.backup(destination)
        destination.commit()
    finally:
        destination.close()
        source.close()

    _prune_migration_backups(backup_directory, db_path.stem)
    return backup_path


def _prune_migration_backups(backup_directory: Path, database_stem: str) -> None:
    backups = sorted(
        backup_directory.glob(f"{database_stem}.pre_migration.*.sqlite3"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    for stale_backup in backups[_MIGRATION_BACKUP_RETENTION:]:
        stale_backup.unlink(missing_ok=True)


@contextmanager
def database_maintenance_lock(db_path: Path | str) -> Iterator[None]:
    resolved_path = Path(db_path).expanduser()
    lock_path = resolved_path.with_suffix(f"{resolved_path.suffix}.migration.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        _ensure_lock_byte(handle)
        deadline = time.monotonic() + _MIGRATION_LOCK_TIMEOUT_SECONDS
        while True:
            try:
                _acquire_file_lock(handle)
                break
            except (BlockingIOError, OSError) as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for database migration lock: {lock_path}") from exc
                time.sleep(0.1)

        try:
            yield
        finally:
            _release_file_lock(handle)


def _ensure_lock_byte(handle: BinaryIO) -> None:
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
    handle.seek(0)


def _acquire_file_lock(handle: BinaryIO) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(  # type: ignore[attr-defined]
            handle.fileno(),
            msvcrt.LK_NBLCK,  # type: ignore[attr-defined]
            1,
        )
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _release_file_lock(handle: BinaryIO) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(  # type: ignore[attr-defined]
            handle.fileno(),
            msvcrt.LK_UNLCK,  # type: ignore[attr-defined]
            1,
        )
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
