"""Introduce durable job runs, artifacts, and canonical lifecycle state.

Revision ID: 0001_durable_jobs
Revises: None
Create Date: 2026-07-10
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision: str = "0001_durable_jobs"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_STATUS_MAP = {
    "processing": "failed",
    "running": "failed",
    "done": "completed",
}
_CANONICAL_STATUSES = {
    "queued",
    "running",
    "completed",
    "failed",
    "cancelling",
    "cancelled",
    "pending_deletion",
}


def _identifier(*parts: object) -> str:
    raw = ":".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _safe_relative_path(job_id: str, value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    pure_path = PurePosixPath(value.strip().replace("\\", "/"))
    if pure_path.is_absolute() or ".." in pure_path.parts or not pure_path.parts:
        return None
    if pure_path.parts[0] != job_id:
        return None
    return pure_path.as_posix()


def _file_metadata(relative_path: str) -> tuple[int | None, str | None, str]:
    config = op.get_context().config
    artifact_root_value = config.attributes.get("artifact_root")
    media_type = mimetypes.guess_type(relative_path)[0] or "application/octet-stream"
    if not artifact_root_value:
        return None, None, media_type

    candidate = (Path(str(artifact_root_value)) / Path(*PurePosixPath(relative_path).parts)).resolve(
        strict=False
    )
    artifact_root = Path(str(artifact_root_value)).resolve(strict=False)
    try:
        candidate.relative_to(artifact_root)
    except ValueError:
        return None, None, media_type
    if not candidate.is_file():
        return None, None, media_type

    digest = hashlib.sha256()
    with candidate.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return candidate.stat().st_size, digest.hexdigest(), media_type


def _table_columns(table_name: str) -> set[str]:
    return {column["name"] for column in inspect(op.get_bind()).get_columns(table_name)}


def _index_names(table_name: str) -> set[str]:
    return {index["name"] for index in inspect(op.get_bind()).get_indexes(table_name)}


def _foreign_keys(table_name: str) -> list[dict[str, Any]]:
    return list(inspect(op.get_bind()).get_foreign_keys(table_name))


def _has_run_foreign_key(table_name: str) -> bool:
    return any(
        foreign_key.get("referred_table") == "job_runs"
        and foreign_key.get("constrained_columns") == ["run_id"]
        for foreign_key in _foreign_keys(table_name)
    )


def _check_constraint_names(table_name: str) -> set[str]:
    return {
        str(constraint["name"])
        for constraint in inspect(op.get_bind()).get_check_constraints(table_name)
        if constraint.get("name")
    }


def _drop_stale_batch_tables() -> None:
    """Remove Alembic batch leftovers from an interrupted SQLite migration.

    SQLite DDL is not fully transactional. If a previous batch-table rebuild
    failed while copying rows, Alembic can leave an ``_alembic_tmp_*`` table
    behind. It is safe to remove that temporary table only while the original
    source table still exists.
    """

    bind = op.get_bind()
    tables = set(inspect(bind).get_table_names())
    for table_name in ("jobs", "job_runs", "job_events", "job_metrics"):
        temporary_name = f"_alembic_tmp_{table_name}"
        if temporary_name not in tables:
            continue
        if table_name not in tables:
            raise RuntimeError(
                "Interrupted SQLite migration left "
                f"{temporary_name!r} without its source table {table_name!r}. "
                "Restore the pre-migration backup before retrying."
            )
        bind.execute(sa.text(f'DROP TABLE "{temporary_name}"'))


def _repair_legacy_run_references() -> None:
    """Normalize legacy event/metric references before adding run FKs.

    Stage 1 databases may contain orphan rows created before SQLite foreign-key
    enforcement was enabled. A previously interrupted Stage 2 migration may
    also leave non-null ``run_id`` values that do not exist in ``job_runs``.
    Rows that still belong to a job are attached to that job's active run; rows
    whose parent job no longer exists are inaccessible legacy orphans and are
    removed so the new integrity constraints can be installed.
    """

    bind = op.get_bind()
    for table_name in ("job_events", "job_metrics"):
        # Rows without a parent job cannot be represented in the durable model.
        bind.execute(
            sa.text(
                f"""
                DELETE FROM {table_name}
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM jobs
                    WHERE jobs.id = {table_name}.job_id
                )
                """
            )
        )

        # Reattach NULL or stale run references to the canonical active run.
        bind.execute(
            sa.text(
                f"""
                UPDATE {table_name}
                SET run_id = (
                    SELECT jobs.active_run_id
                    FROM jobs
                    WHERE jobs.id = {table_name}.job_id
                )
                WHERE run_id IS NULL
                   OR NOT EXISTS (
                        SELECT 1
                        FROM job_runs
                        WHERE job_runs.id = {table_name}.run_id
                   )
                """
            )
        )

        # Keep the column nullable for any unusual legacy row whose job has no
        # active run. This is valid under the intended SET NULL relationship.
        bind.execute(
            sa.text(
                f"""
                UPDATE {table_name}
                SET run_id = NULL
                WHERE run_id IS NOT NULL
                  AND NOT EXISTS (
                        SELECT 1
                        FROM job_runs
                        WHERE job_runs.id = {table_name}.run_id
                  )
                """
            )
        )


def _create_status_guards() -> None:
    status_expression = (
        "status IN ('queued', 'running', 'completed', 'failed', "
        "'cancelling', 'cancelled', 'pending_deletion')"
    )
    if "ck_job_runs_status" not in _check_constraint_names("job_runs"):
        with op.batch_alter_table("job_runs", recreate="always") as batch_op:
            batch_op.create_check_constraint("ck_job_runs_status", status_expression)

    bind = op.get_bind()
    valid_statuses = (
        "'queued', 'running', 'completed', 'failed', "
        "'cancelling', 'cancelled', 'pending_deletion'"
    )
    allowed_transition = """
        NEW.status = OLD.status
        OR (OLD.status = 'queued' AND NEW.status IN ('running', 'cancelled', 'pending_deletion'))
        OR (OLD.status = 'running' AND NEW.status IN ('completed', 'failed', 'cancelling'))
        OR (OLD.status = 'cancelling' AND NEW.status IN ('cancelled', 'failed'))
        OR (OLD.status = 'completed' AND NEW.status = 'pending_deletion')
        OR (OLD.status = 'failed' AND NEW.status IN ('queued', 'pending_deletion'))
        OR (OLD.status = 'cancelled' AND NEW.status IN ('queued', 'pending_deletion'))
    """

    for table_name in ("jobs", "job_runs"):
        bind.execute(
            sa.text(
                f"""
                CREATE TRIGGER IF NOT EXISTS trg_{table_name}_status_insert
                BEFORE INSERT ON {table_name}
                WHEN NEW.status NOT IN ({valid_statuses})
                BEGIN
                    SELECT RAISE(ABORT, 'invalid {table_name}.status');
                END
                """
            )
        )
        bind.execute(
            sa.text(
                f"""
                CREATE TRIGGER IF NOT EXISTS trg_{table_name}_status_update
                BEFORE UPDATE OF status ON {table_name}
                WHEN NOT ({allowed_transition})
                BEGIN
                    SELECT RAISE(ABORT, 'illegal {table_name}.status transition');
                END
                """
            )
        )


def _drop_jobs_status_guards() -> None:
    bind = op.get_bind()
    for table_name in ("jobs", "job_runs"):
        bind.execute(sa.text(f"DROP TRIGGER IF EXISTS trg_{table_name}_status_insert"))
        bind.execute(sa.text(f"DROP TRIGGER IF EXISTS trg_{table_name}_status_update"))


def _create_legacy_tables_if_missing() -> None:
    inspector = inspect(op.get_bind())
    tables = set(inspector.get_table_names())

    if "jobs" not in tables:
        op.create_table(
            "jobs",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("file_path", sa.Text(), nullable=False),
            sa.Column("params", sa.JSON(), nullable=False),
            sa.Column("original_filename", sa.Text(), nullable=False),
            sa.Column("profile", sa.String(length=64), nullable=False),
            sa.Column("language", sa.String(length=32), nullable=False),
            sa.Column("device", sa.String(length=32), nullable=False),
            sa.Column("engine", sa.String(length=32), nullable=False),
            sa.Column("progress_message", sa.Text(), nullable=False),
            sa.Column("error", sa.Text(), nullable=True),
            sa.Column("result", sa.JSON(), nullable=True),
            sa.Column("files", sa.JSON(), nullable=False),
            sa.Column("settings", sa.JSON(), nullable=False),
            sa.Column("active_run_id", sa.String(length=64), nullable=True),
            sa.Column("final_result_artifact_id", sa.String(length=64), nullable=True),
            sa.Column("segment_count", sa.Integer(), server_default="0", nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_jobs_status", "jobs", ["status"])
        op.create_index("ix_jobs_created_at", "jobs", ["created_at"])
        op.create_index("ix_jobs_updated_at", "jobs", ["updated_at"])
        op.create_index("ix_jobs_active_run_id", "jobs", ["active_run_id"])
        op.create_index(
            "ix_jobs_final_result_artifact_id",
            "jobs",
            ["final_result_artifact_id"],
        )
    else:
        columns = _table_columns("jobs")
        if "active_run_id" not in columns:
            op.add_column("jobs", sa.Column("active_run_id", sa.String(length=64), nullable=True))
        if "final_result_artifact_id" not in columns:
            op.add_column(
                "jobs",
                sa.Column("final_result_artifact_id", sa.String(length=64), nullable=True),
            )
        if "segment_count" not in columns:
            op.add_column(
                "jobs",
                sa.Column("segment_count", sa.Integer(), server_default="0", nullable=False),
            )
        indexes = _index_names("jobs")
        if "ix_jobs_active_run_id" not in indexes:
            op.create_index("ix_jobs_active_run_id", "jobs", ["active_run_id"])
        if "ix_jobs_final_result_artifact_id" not in indexes:
            op.create_index(
                "ix_jobs_final_result_artifact_id",
                "jobs",
                ["final_result_artifact_id"],
            )

    tables = set(inspect(op.get_bind()).get_table_names())
    if "job_events" not in tables:
        op.create_table(
            "job_events",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("job_id", sa.String(length=64), nullable=False),
            sa.Column("run_id", sa.String(length=64), nullable=True),
            sa.Column("stage", sa.String(length=128), nullable=False),
            sa.Column("message", sa.Text(), nullable=False),
            sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_job_events_job_id", "job_events", ["job_id"])
        op.create_index("ix_job_events_run_id", "job_events", ["run_id"])
        op.create_index("ix_job_events_stage", "job_events", ["stage"])
        op.create_index("ix_job_events_timestamp", "job_events", ["timestamp"])
    elif "run_id" not in _table_columns("job_events"):
        op.add_column("job_events", sa.Column("run_id", sa.String(length=64), nullable=True))
        op.create_index("ix_job_events_run_id", "job_events", ["run_id"])

    tables = set(inspect(op.get_bind()).get_table_names())
    if "job_metrics" not in tables:
        op.create_table(
            "job_metrics",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("job_id", sa.String(length=64), nullable=False),
            sa.Column("run_id", sa.String(length=64), nullable=True),
            sa.Column("execution_time", sa.Float(), nullable=True),
            sa.Column("chunks_processed", sa.Integer(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_job_metrics_job_id", "job_metrics", ["job_id"])
        op.create_index("ix_job_metrics_run_id", "job_metrics", ["run_id"])
        op.create_index("ix_job_metrics_created_at", "job_metrics", ["created_at"])
    elif "run_id" not in _table_columns("job_metrics"):
        op.add_column("job_metrics", sa.Column("run_id", sa.String(length=64), nullable=True))
        op.create_index("ix_job_metrics_run_id", "job_metrics", ["run_id"])


def _create_durable_tables() -> None:
    tables = set(inspect(op.get_bind()).get_table_names())
    if "job_runs" not in tables:
        op.create_table(
            "job_runs",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("job_id", sa.String(length=64), nullable=False),
            sa.Column("attempt_number", sa.Integer(), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False),
            sa.Column("worker_id", sa.String(length=128), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("progress_stage", sa.String(length=128), nullable=False),
            sa.Column("progress_percent", sa.Integer(), nullable=True),
            sa.Column("progress_message", sa.Text(), nullable=False),
            sa.Column("error_code", sa.String(length=128), nullable=True),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.CheckConstraint(
                "status IN ('queued', 'running', 'completed', 'failed', "
                "'cancelling', 'cancelled', 'pending_deletion')",
                name="ck_job_runs_status",
            ),
            sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("job_id", "attempt_number", name="uq_job_runs_job_attempt"),
        )
        op.create_index("ix_job_runs_job_id", "job_runs", ["job_id"])
        op.create_index("ix_job_runs_status", "job_runs", ["status"])
        op.create_index("ix_job_runs_worker_id", "job_runs", ["worker_id"])
        op.create_index("ix_job_runs_heartbeat_at", "job_runs", ["heartbeat_at"])
        op.create_index("ix_job_runs_lease_expires_at", "job_runs", ["lease_expires_at"])
        op.create_index(
            "ix_job_runs_status_lease",
            "job_runs",
            ["status", "lease_expires_at"],
        )

    tables = set(inspect(op.get_bind()).get_table_names())
    if "artifacts" not in tables:
        op.create_table(
            "artifacts",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("job_id", sa.String(length=64), nullable=False),
            sa.Column("run_id", sa.String(length=64), nullable=False),
            sa.Column("kind", sa.String(length=64), nullable=False),
            sa.Column("relative_path", sa.Text(), nullable=False),
            sa.Column("media_type", sa.String(length=255), nullable=False),
            sa.Column("size_bytes", sa.Integer(), nullable=True),
            sa.Column("sha256", sa.String(length=64), nullable=True),
            sa.Column("schema_version", sa.Integer(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["run_id"], ["job_runs.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("run_id", "kind", name="uq_artifacts_run_kind"),
            sa.UniqueConstraint("relative_path", name="uq_artifacts_relative_path"),
        )
        op.create_index("ix_artifacts_job_id", "artifacts", ["job_id"])
        op.create_index("ix_artifacts_run_id", "artifacts", ["run_id"])
        op.create_index("ix_artifacts_kind", "artifacts", ["kind"])


def _create_run_reference_constraints() -> None:
    for table_name in ("job_events", "job_metrics"):
        if _has_run_foreign_key(table_name):
            continue
        with op.batch_alter_table(table_name, recreate="always") as batch_op:
            batch_op.create_foreign_key(
                f"fk_{table_name}_run_id_job_runs",
                "job_runs",
                ["run_id"],
                ["id"],
                ondelete="SET NULL",
            )


def _drop_run_reference_constraints() -> None:
    for table_name in ("job_events", "job_metrics"):
        for foreign_key in _foreign_keys(table_name):
            if foreign_key.get("referred_table") == "job_runs" and foreign_key.get("constrained_columns") == [
                "run_id"
            ]:
                constraint_name = foreign_key.get("name")
                if constraint_name:
                    with op.batch_alter_table(table_name, recreate="always") as batch_op:
                        batch_op.drop_constraint(constraint_name, type_="foreignkey")
                break


def _backfill_existing_jobs() -> None:
    bind = op.get_bind()
    rows = bind.execute(
        sa.text(
            """
            SELECT id, status, created_at, updated_at, progress_message, error, result, files
            FROM jobs
            ORDER BY created_at ASC
            """
        )
    ).mappings()

    for row in rows:
        job_id = str(row["id"])
        original_status = str(row["status"] or "failed").strip().lower()
        status = _STATUS_MAP.get(original_status, original_status)
        if status not in _CANONICAL_STATUSES:
            status = "failed"

        run_id = _identifier("legacy-run", job_id, 1)
        created_at = row["created_at"]
        updated_at = row["updated_at"]
        is_started = status not in {"queued"}
        is_finished = status in {"completed", "failed", "cancelled", "pending_deletion"}
        error_message = row["error"]
        if original_status in {"running", "processing"}:
            error_message = error_message or "Interrupted during durable lifecycle migration."

        bind.execute(
            sa.text(
                """
                INSERT OR IGNORE INTO job_runs (
                    id, job_id, attempt_number, status, worker_id, created_at,
                    claimed_at, started_at, finished_at, heartbeat_at,
                    lease_expires_at, progress_stage, progress_percent,
                    progress_message, error_code, error_message
                ) VALUES (
                    :id, :job_id, 1, :status, :worker_id, :created_at,
                    :claimed_at, :started_at, :finished_at, NULL,
                    NULL, :progress_stage, NULL,
                    :progress_message, :error_code, :error_message
                )
                """
            ),
            {
                "id": run_id,
                "job_id": job_id,
                "status": status,
                "worker_id": "legacy" if is_started else None,
                "created_at": created_at,
                "claimed_at": created_at if is_started else None,
                "started_at": created_at if is_started else None,
                "finished_at": updated_at if is_finished else None,
                "progress_stage": status,
                "progress_message": row["progress_message"] or status.title(),
                "error_code": "legacy_interrupted" if original_status in {"running", "processing"} else None,
                "error_message": error_message,
            },
        )
        bind.execute(
            sa.text(
                """
                UPDATE jobs
                SET status = :status,
                    active_run_id = :run_id,
                    error = :error_message
                WHERE id = :job_id
                """
            ),
            {
                "status": status,
                "run_id": run_id,
                "error_message": error_message,
                "job_id": job_id,
            },
        )
        bind.execute(
            sa.text("UPDATE job_events SET run_id = :run_id WHERE job_id = :job_id AND run_id IS NULL"),
            {"run_id": run_id, "job_id": job_id},
        )
        bind.execute(
            sa.text("UPDATE job_metrics SET run_id = :run_id WHERE job_id = :job_id AND run_id IS NULL"),
            {"run_id": run_id, "job_id": job_id},
        )

        result = _json_object(row["result"])
        result_path = _safe_relative_path(job_id, result.get("relative_path"))
        segment_count = result.get("segment_count")
        if not isinstance(segment_count, int) or segment_count < 0:
            segments = result.get("segments")
            segment_count = len(segments) if isinstance(segments, list) else 0

        if result_path is not None:
            result_artifact_id = _identifier("artifact", job_id, run_id, "result")
            size_bytes = result.get("size_bytes")
            sha256 = result.get("sha256")
            media_type = result.get("media_type") or "application/json"
            if not isinstance(size_bytes, int) or size_bytes < 0 or not isinstance(sha256, str):
                detected_size, detected_sha, detected_media = _file_metadata(result_path)
                size_bytes = detected_size
                sha256 = detected_sha
                media_type = detected_media or media_type

            bind.execute(
                sa.text(
                    """
                    INSERT OR IGNORE INTO artifacts (
                        id, job_id, run_id, kind, relative_path, media_type,
                        size_bytes, sha256, schema_version, created_at
                    ) VALUES (
                        :id, :job_id, :run_id, 'result', :relative_path, :media_type,
                        :size_bytes, :sha256, :schema_version, :created_at
                    )
                    """
                ),
                {
                    "id": result_artifact_id,
                    "job_id": job_id,
                    "run_id": run_id,
                    "relative_path": result_path,
                    "media_type": str(media_type),
                    "size_bytes": size_bytes,
                    "sha256": sha256 if isinstance(sha256, str) else None,
                    "schema_version": int(result.get("schema_version") or 1),
                    "created_at": updated_at,
                },
            )
            bind.execute(
                sa.text(
                    """
                    UPDATE jobs
                    SET final_result_artifact_id = :artifact_id,
                        segment_count = :segment_count
                    WHERE id = :job_id
                    """
                ),
                {
                    "artifact_id": result_artifact_id,
                    "segment_count": segment_count,
                    "job_id": job_id,
                },
            )

        files = _json_object(row["files"])
        for kind, value in files.items():
            if kind == "json" and result_path == _safe_relative_path(job_id, value):
                continue
            relative_path = _safe_relative_path(job_id, value)
            if relative_path is None:
                continue
            size_bytes, sha256, media_type = _file_metadata(relative_path)
            bind.execute(
                sa.text(
                    """
                    INSERT OR IGNORE INTO artifacts (
                        id, job_id, run_id, kind, relative_path, media_type,
                        size_bytes, sha256, schema_version, created_at
                    ) VALUES (
                        :id, :job_id, :run_id, :kind, :relative_path, :media_type,
                        :size_bytes, :sha256, 1, :created_at
                    )
                    """
                ),
                {
                    "id": _identifier("artifact", job_id, run_id, kind),
                    "job_id": job_id,
                    "run_id": run_id,
                    "kind": str(kind)[:64],
                    "relative_path": relative_path,
                    "media_type": media_type,
                    "size_bytes": size_bytes,
                    "sha256": sha256,
                    "created_at": updated_at,
                },
            )


def upgrade() -> None:
    _drop_stale_batch_tables()
    _create_legacy_tables_if_missing()
    _create_durable_tables()
    _backfill_existing_jobs()
    _repair_legacy_run_references()
    _create_status_guards()
    _create_run_reference_constraints()


def downgrade() -> None:
    _drop_run_reference_constraints()
    _drop_jobs_status_guards()
    op.drop_table("artifacts")
    op.drop_table("job_runs")

    if "run_id" in _table_columns("job_metrics"):
        if "ix_job_metrics_run_id" in _index_names("job_metrics"):
            op.drop_index("ix_job_metrics_run_id", table_name="job_metrics")
        with op.batch_alter_table("job_metrics") as batch_op:
            batch_op.drop_column("run_id")
    if "run_id" in _table_columns("job_events"):
        if "ix_job_events_run_id" in _index_names("job_events"):
            op.drop_index("ix_job_events_run_id", table_name="job_events")
        with op.batch_alter_table("job_events") as batch_op:
            batch_op.drop_column("run_id")

    columns = _table_columns("jobs")
    indexes = _index_names("jobs")
    if "ix_jobs_active_run_id" in indexes:
        op.drop_index("ix_jobs_active_run_id", table_name="jobs")
    if "ix_jobs_final_result_artifact_id" in indexes:
        op.drop_index("ix_jobs_final_result_artifact_id", table_name="jobs")
    with op.batch_alter_table("jobs") as batch_op:
        if "segment_count" in columns:
            batch_op.drop_column("segment_count")
        if "final_result_artifact_id" in columns:
            batch_op.drop_column("final_result_artifact_id")
        if "active_run_id" in columns:
            batch_op.drop_column("active_run_id")
