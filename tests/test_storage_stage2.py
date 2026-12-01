from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError

from app.api.server import create_app
from app.core.config import AppConfig
from app.storage.artifact_store import ArtifactStore
from app.storage.job_lifecycle import InvalidJobTransitionError, JobStatus
from app.storage.models import ArtifactRow, Base, JobRunRow
from app.storage.repository import (
    InMemoryJobRepository,
    SQLiteJobRepository,
    WebJob,
    utc_datetime,
    utc_now,
)


def _config(tmp_path: Path) -> AppConfig:
    return replace(
        AppConfig.from_env(),
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "db" / "jobs.sqlite3",
        job_gc_enabled=False,
    )


def _queued_job(job_id: str, upload: Path) -> WebJob:
    now = utc_now()
    return WebJob(
        id=job_id,
        status=JobStatus.QUEUED.value,
        original_filename=upload.name,
        uploaded_path=str(upload),
        created_at=now,
        updated_at=now,
        progress_message="Queued",
    )


def _create_legacy_database(db_path: Path, artifact_root: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    job_id = "legacy-job"
    job_artifacts = artifact_root / job_id
    job_artifacts.mkdir(parents=True, exist_ok=True)
    result_path = job_artifacts / "result.json"
    result_payload = {"segments": [{"id": 1, "text": "legacy"}], "detected_language": "en"}
    result_path.write_text(json.dumps(result_payload), encoding="utf-8")

    connection = sqlite3.connect(db_path)
    connection.executescript(
        """
        CREATE TABLE jobs (
            id VARCHAR(64) NOT NULL PRIMARY KEY,
            status VARCHAR(32) NOT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            file_path TEXT NOT NULL,
            params JSON NOT NULL,
            original_filename TEXT NOT NULL,
            profile VARCHAR(64) NOT NULL,
            language VARCHAR(32) NOT NULL,
            device VARCHAR(32) NOT NULL,
            engine VARCHAR(32) NOT NULL,
            progress_message TEXT NOT NULL,
            error TEXT,
            result JSON,
            files JSON NOT NULL,
            settings JSON NOT NULL
        );
        CREATE TABLE job_events (
            id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
            job_id VARCHAR(64) NOT NULL,
            stage VARCHAR(128) NOT NULL,
            message TEXT NOT NULL,
            timestamp DATETIME NOT NULL,
            FOREIGN KEY(job_id) REFERENCES jobs (id) ON DELETE CASCADE
        );
        CREATE TABLE job_metrics (
            id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
            job_id VARCHAR(64) NOT NULL,
            execution_time FLOAT,
            chunks_processed INTEGER,
            created_at DATETIME NOT NULL,
            FOREIGN KEY(job_id) REFERENCES jobs (id) ON DELETE CASCADE
        );
        """
    )
    timestamp = "2026-07-09 12:00:00"
    result_metadata = {
        "kind": "result",
        "relative_path": f"{job_id}/result.json",
        "size_bytes": result_path.stat().st_size,
        "sha256": "legacy-sha",
        "media_type": "application/json",
        "schema_version": 1,
        "segment_count": 1,
    }
    connection.execute(
        """
        INSERT INTO jobs (
            id, status, created_at, updated_at, file_path, params,
            original_filename, profile, language, device, engine,
            progress_message, error, result, files, settings
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            job_id,
            "processing",
            timestamp,
            timestamp,
            str(db_path.parent / "legacy.wav"),
            "{}",
            "legacy.wav",
            "balanced",
            "auto",
            "cpu",
            "profile",
            "Processing",
            None,
            json.dumps(result_metadata),
            json.dumps({"json": f"{job_id}/result.json"}),
            "{}",
        ),
    )
    connection.execute(
        "INSERT INTO job_events (job_id, stage, message, timestamp) VALUES (?, ?, ?, ?)",
        (job_id, "processing", "legacy event", timestamp),
    )
    connection.commit()
    connection.close()


def test_alembic_migrates_legacy_database_without_losing_job(tmp_path: Path) -> None:
    db_path = tmp_path / "db" / "jobs.sqlite3"
    artifact_root = db_path.parent / "artifacts"
    _create_legacy_database(db_path, artifact_root)

    repository = SQLiteJobRepository(db_path)
    migrated = repository.get("legacy-job")

    assert migrated is not None
    assert migrated.status == JobStatus.FAILED.value
    assert migrated.active_run_id is not None
    assert migrated.attempt_number == 1
    assert migrated.result is not None
    assert migrated.result["relative_path"] == "legacy-job/result.json"
    assert migrated.result["segment_count"] == 1

    runs = repository.list_runs(migrated.id)
    assert len(runs) == 1
    assert runs[0].status == JobStatus.FAILED.value
    assert runs[0].error_code == "legacy_interrupted"

    artifacts = repository.list_artifacts(migrated.id)
    assert [artifact.kind for artifact in artifacts] == ["result"]

    with repository.engine.connect() as connection:
        revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        event_run_id = connection.execute(
            text("SELECT run_id FROM job_events WHERE job_id = 'legacy-job'")
        ).scalar_one()
    assert revision == "0005_transcript_workspace"
    assert event_run_id == migrated.active_run_id

    backups = list((db_path.parent / "backups").glob("jobs.pre_migration.*.sqlite3"))
    assert len(backups) == 1
    backup_connection = sqlite3.connect(backups[0])
    try:
        backup_columns = {row[1] for row in backup_connection.execute("PRAGMA table_info(jobs)").fetchall()}
        backup_status = backup_connection.execute(
            "SELECT status FROM jobs WHERE id = 'legacy-job'"
        ).fetchone()[0]
    finally:
        backup_connection.close()
    assert "active_run_id" not in backup_columns
    assert backup_status == "processing"

    with pytest.raises(IntegrityError), repository.engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO job_events "
                "(job_id, run_id, stage, message, timestamp) "
                "VALUES (:job_id, :run_id, 'invalid', 'invalid', CURRENT_TIMESTAMP)"
            ),
            {"job_id": migrated.id, "run_id": "missing-run"},
        )

    with pytest.raises(IntegrityError), repository.engine.begin() as connection:
        connection.execute(
            text("UPDATE jobs SET status = 'done' WHERE id = :job_id"),
            {"job_id": migrated.id},
        )

    with pytest.raises(IntegrityError), repository.engine.begin() as connection:
        connection.execute(
            text("UPDATE job_runs SET status = 'done' WHERE id = :run_id"),
            {"run_id": migrated.active_run_id},
        )

    with repository.engine.begin() as connection:
        for target in ("queued", "running", "completed"):
            connection.execute(
                text("UPDATE jobs SET status = :target WHERE id = :job_id"),
                {"target": target, "job_id": migrated.id},
            )
            connection.execute(
                text("UPDATE job_runs SET status = :target WHERE id = :run_id"),
                {"target": target, "run_id": migrated.active_run_id},
            )

    with pytest.raises(IntegrityError), repository.engine.begin() as connection:
        connection.execute(
            text("UPDATE jobs SET status = 'running' WHERE id = :job_id"),
            {"job_id": migrated.id},
        )

    with pytest.raises(IntegrityError), repository.engine.begin() as connection:
        connection.execute(
            text("UPDATE job_runs SET status = 'running' WHERE id = :run_id"),
            {"run_id": migrated.active_run_id},
        )
    repository.close()


def test_retry_creates_new_run_under_same_job_and_preserves_history(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(_queued_job("retry-job", upload))
    first_run_id = job.active_run_id
    assert first_run_id is not None

    claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert claimed is not None
    failed = repository.fail_run(
        claimed.id,
        claimed.active_run_id or "",
        worker_id="worker-a",
        error_code="TestError",
        error_message="first attempt failed",
    )
    assert failed is not None
    assert failed.status == JobStatus.FAILED.value

    retried = repository.retry_job(job.id)
    assert retried is not None
    assert retried.id == job.id
    assert retried.status == JobStatus.QUEUED.value
    assert retried.attempt_number == 2
    assert retried.active_run_id != first_run_id

    runs = repository.list_runs(job.id)
    assert [run.attempt_number for run in runs] == [2, 1]
    assert [run.status for run in runs] == [JobStatus.QUEUED.value, JobStatus.FAILED.value]
    repository.close()


def test_atomic_claim_prevents_double_claim_across_repository_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.sqlite3"
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    creator = SQLiteJobRepository(db_path)
    creator.create(_queued_job("claim-job", upload))
    creator.close()

    first = SQLiteJobRepository(db_path)
    second = SQLiteJobRepository(db_path)

    def claim(repository: SQLiteJobRepository, worker_id: str) -> WebJob | None:
        return repository.claim_next_queued(worker_id=worker_id, lease_seconds=60)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda args: claim(*args),
                [(first, "worker-a"), (second, "worker-b")],
            )
        )

    claimed = [result for result in results if result is not None]
    assert len(claimed) == 1
    assert claimed[0].status == JobStatus.RUNNING.value
    assert claimed[0].worker_id in {"worker-a", "worker-b"}
    assert first.list_runs("claim-job")[0].status == JobStatus.RUNNING.value
    first.close()
    second.close()


def test_lease_heartbeat_and_expiry_recover_abandoned_job(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    repository.create(_queued_job("lease-job", upload))
    claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=30)
    assert claimed is not None and claimed.active_run_id is not None

    assert repository.heartbeat_run(
        claimed.id,
        claimed.active_run_id,
        worker_id="worker-a",
        lease_seconds=90,
    )
    refreshed = repository.get(claimed.id)
    assert refreshed is not None
    assert refreshed.heartbeat_at is not None
    assert refreshed.lease_expires_at is not None

    with repository.session_factory.begin() as session:
        session.execute(
            update(JobRunRow)
            .where(JobRunRow.id == claimed.active_run_id)
            .values(lease_expires_at=utc_datetime() - timedelta(seconds=1))
        )

    assert repository.mark_stale_running_as_failed(older_than_seconds=3600) == 1
    recovered = repository.get(claimed.id)
    assert recovered is not None
    assert recovered.status == JobStatus.FAILED.value
    assert recovered.active_run is not None
    assert recovered.active_run.error_code == "worker_lease_expired"
    repository.close()


def test_strict_status_transitions_reject_completed_to_running(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    job = _queued_job("transition-job", upload)
    job.status = JobStatus.COMPLETED.value
    job.progress_message = "Completed"
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    repository.create(job)

    with pytest.raises(InvalidJobTransitionError):
        repository.update(job.id, status=JobStatus.RUNNING.value)
    repository.close()


def test_completed_run_registers_normalized_artifact_rows(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    artifact_store = ArtifactStore.from_database_path(repository.db_path)
    repository.create(_queued_job("artifact-job", upload))
    claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert claimed is not None and claimed.active_run_id is not None

    exported = tmp_path / "result.srt"
    exported.write_text("subtitle", encoding="utf-8")
    published = artifact_store.publish_transcription_records(
        claimed.id,
        result_payload={"segments": [{"id": 1, "text": "hello"}]},
        exported_files={"srt": exported},
        run_id=claimed.active_run_id,
    )
    completed = repository.complete_run(
        claimed.id,
        claimed.active_run_id,
        worker_id="worker-a",
        result_record=published.result,
        export_records=published.exports,
        segment_count=published.segment_count,
        profile="balanced",
        language="en",
        device="cpu",
        engine="standard",
        settings={"engine": "standard"},
        execution_time=1.2,
        chunks_processed=1,
    )

    assert completed.status == JobStatus.COMPLETED.value
    run_prefix = f"artifact-job/runs/{claimed.active_run_id}"
    assert completed.files == {
        "json": f"{run_prefix}/result.json",
        "srt": f"{run_prefix}/srt.srt",
    }
    assert {artifact.kind for artifact in completed.artifacts} == {"result", "srt"}

    with repository.session_factory() as session:
        assert session.scalar(select(func.count()).select_from(ArtifactRow)) == 2
        job_row = session.execute(
            text(
                "SELECT length(result), length(files), final_result_artifact_id "
                "FROM jobs WHERE id = :job_id"
            ),
            {"job_id": completed.id},
        ).one()
    assert job_row[0] < 1000
    assert job_row[1] < 1000
    assert job_row[2] is not None
    repository.close()


def test_api_exposes_attempt_history_without_loading_transcript_in_list(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = config.temp_dir / "web_uploads" / "api-run-job" / "sample.wav"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"audio")

    app = create_app(config)
    with TestClient(app) as client:
        repository = app.state.job_repository
        repository.create(_queued_job("api-run-job", upload))
        claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
        assert claimed is not None and claimed.active_run_id is not None
        repository.fail_run(
            claimed.id,
            claimed.active_run_id,
            worker_id="worker-a",
            error_code="TestError",
            error_message="failed",
        )
        retried = repository.retry_job(claimed.id)
        assert retried is not None

        collection = client.get("/api/jobs")
        assert collection.status_code == 200
        summary = collection.json()["jobs"][0]
        assert summary["id"] == claimed.id
        assert summary["attempt_number"] == 2
        assert "active_run" not in summary
        assert "artifacts" not in summary
        assert len(json.dumps(collection.json())) < 5000

        detail = client.get(f"/api/jobs/{claimed.id}")
        assert detail.status_code == 200
        assert detail.json()["active_run"]["attempt_number"] == 2
        assert detail.json()["runs_url"].endswith("/runs")

        history = client.get(f"/api/jobs/{claimed.id}/runs")
        assert history.status_code == 200
        assert [run["attempt_number"] for run in history.json()["runs"]] == [2, 1]


def test_running_cancellation_is_two_phase(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    repository.create(_queued_job("cancel-job", upload))
    claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert claimed is not None and claimed.active_run_id is not None

    cancelling = repository.cancel_job(claimed.id)
    assert cancelling is not None
    assert cancelling.status == JobStatus.CANCELLING.value

    cancelled = repository.finalize_cancellation(
        claimed.id,
        claimed.active_run_id,
        worker_id="worker-a",
    )
    assert cancelled is not None
    assert cancelled.status == JobStatus.CANCELLED.value
    repository.close()


def test_retry_keeps_artifacts_from_previous_run_isolated(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    artifact_store = ArtifactStore.from_database_path(repository.db_path)
    repository.create(_queued_job("history-job", upload))

    first = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert first is not None and first.active_run_id is not None
    first_run_id = first.active_run_id
    first_export = tmp_path / "first.srt"
    first_export.write_text("first attempt", encoding="utf-8")
    first_published = artifact_store.publish_transcription_records(
        first.id,
        result_payload={"segments": [{"id": 1, "text": "first"}]},
        exported_files={"srt": first_export},
        run_id=first_run_id,
    )
    repository.register_artifact(first.id, record=first_published.result, run_id=first_run_id)
    for record in first_published.exports.values():
        repository.register_artifact(first.id, record=record, run_id=first_run_id)
    repository.fail_run(
        first.id,
        first_run_id,
        worker_id="worker-a",
        error_code="TestError",
        error_message="retry required",
    )

    retried = repository.retry_job(first.id)
    assert retried is not None and retried.active_run_id is not None
    second_run_id = retried.active_run_id
    assert second_run_id != first_run_id
    second = repository.claim_next_queued(worker_id="worker-b", lease_seconds=60)
    assert second is not None and second.active_run_id == second_run_id

    second_export = tmp_path / "second.srt"
    second_export.write_text("second attempt", encoding="utf-8")
    second_published = artifact_store.publish_transcription_records(
        second.id,
        result_payload={"segments": [{"id": 1, "text": "second"}]},
        exported_files={"srt": second_export},
        run_id=second_run_id,
    )
    repository.complete_run(
        second.id,
        second_run_id,
        worker_id="worker-b",
        result_record=second_published.result,
        export_records=second_published.exports,
        segment_count=second_published.segment_count,
        profile="balanced",
        language="en",
        device="cpu",
        engine="standard",
        settings={"engine": "standard"},
        execution_time=1.0,
        chunks_processed=1,
    )

    first_result = artifact_store.load_json(first.id, first_published.result)
    second_result = artifact_store.load_json(second.id, second_published.result)
    assert first_result["segments"][0]["text"] == "first"
    assert second_result["segments"][0]["text"] == "second"
    assert first_published.result.relative_path != second_published.result.relative_path
    assert len(repository.list_artifacts(first.id, first_run_id)) == 2
    assert len(repository.list_artifacts(first.id, second_run_id)) == 2
    repository.close()


def test_alembic_round_trip_preserves_legacy_job(tmp_path: Path) -> None:
    db_path = tmp_path / "db" / "jobs.sqlite3"
    artifact_root = db_path.parent / "artifacts"
    _create_legacy_database(db_path, artifact_root)

    repository = SQLiteJobRepository(db_path)
    repository.close()

    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    config.attributes["artifact_root"] = str(artifact_root)

    command.downgrade(config, "base")
    connection = sqlite3.connect(db_path)
    try:
        columns_after_downgrade = {row[1] for row in connection.execute("PRAGMA table_info(jobs)").fetchall()}
        assert "active_run_id" not in columns_after_downgrade
        assert connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
    finally:
        connection.close()

    command.upgrade(config, "head")
    repository = SQLiteJobRepository(db_path)
    restored = repository.get("legacy-job")
    assert restored is not None
    assert restored.active_run_id is not None
    assert restored.result is not None
    assert restored.result["relative_path"] == "legacy-job/result.json"
    assert len(repository.list_runs(restored.id)) == 1
    repository.close()


def test_live_worker_periodically_recovers_expired_lease(tmp_path: Path) -> None:
    from app.worker.local_worker import LocalTranscriptionWorker, WorkerConfig

    config = _config(tmp_path)
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(config.job_db_path)
    repository.create(_queued_job("expired-live-job", upload))
    claimed = repository.claim_next_queued(worker_id="dead-worker", lease_seconds=30)
    assert claimed is not None and claimed.active_run_id is not None

    with repository.session_factory.begin() as session:
        session.execute(
            update(JobRunRow)
            .where(JobRunRow.id == claimed.active_run_id)
            .values(lease_expires_at=utc_datetime() - timedelta(seconds=1))
        )

    worker = LocalTranscriptionWorker(
        base_config=config,
        repository=repository,
        artifact_store=ArtifactStore.from_database_path(config.job_db_path),
        worker_config=WorkerConfig(
            worker_id="recovery-worker",
            stale_job_timeout_seconds=3600,
            stale_scan_interval_seconds=1,
            auto_recovery_enabled=False,
            once=True,
        ),
    )

    assert worker.run_once() is False
    recovered = repository.get(claimed.id)
    assert recovered is not None
    assert recovered.status == JobStatus.FAILED.value
    assert recovered.active_run is not None
    assert recovered.active_run.error_code == "worker_lease_expired"
    repository.close()


def test_alembic_cli_honors_job_db_path_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "дані 100%" / "jobs%2F.sqlite3"
    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.attributes["use_job_db_path_env"] = True
    monkeypatch.setenv("JOB_DB_PATH", str(db_path))

    command.upgrade(config, "head")

    connection = sqlite3.connect(db_path)
    try:
        revision = connection.execute("SELECT version_num FROM alembic_version").fetchone()[0]
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        triggers = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
        }
    finally:
        connection.close()

    assert revision == "0005_transcript_workspace"
    assert str(journal_mode).lower() == "wal"
    assert {
        "trg_jobs_status_insert",
        "trg_jobs_status_update",
        "trg_job_runs_status_insert",
        "trg_job_runs_status_update",
    } <= triggers


def test_programmatic_alembic_url_is_not_overridden_by_job_db_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit_db_path = tmp_path / "explicit" / "jobs.sqlite3"
    environment_db_path = tmp_path / "environment" / "jobs.sqlite3"
    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{explicit_db_path.as_posix()}")
    monkeypatch.setenv("JOB_DB_PATH", str(environment_db_path))

    command.upgrade(config, "head")

    explicit_connection = sqlite3.connect(explicit_db_path)
    try:
        revision = explicit_connection.execute("SELECT version_num FROM alembic_version").fetchone()[0]
    finally:
        explicit_connection.close()

    assert revision == "0005_transcript_workspace"
    assert not environment_db_path.exists()


def test_concurrent_repository_startup_serializes_alembic_upgrade(tmp_path: Path) -> None:
    db_path = tmp_path / "спільні дані 100%" / "jobs%2F.sqlite3"

    def open_repository(_index: int) -> str:
        repository = SQLiteJobRepository(db_path)
        try:
            with repository.engine.connect() as connection:
                return connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        finally:
            repository.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        revisions = list(executor.map(open_repository, range(2)))

    assert revisions == ["0005_transcript_workspace", "0005_transcript_workspace"]
    assert db_path.is_file()


def test_in_memory_repository_matches_retry_and_artifact_contract(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    repository = InMemoryJobRepository()
    repository.create(_queued_job("memory-job", upload))

    first = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert first is not None and first.active_run_id is not None
    first_run_id = first.active_run_id

    repository.fail_run(
        first.id,
        first_run_id,
        worker_id="worker-a",
        error_code="TestError",
        error_message="retry required",
    )

    retried = repository.retry_job(first.id)
    assert retried is not None and retried.active_run_id is not None
    second_run_id = retried.active_run_id
    assert second_run_id != first_run_id

    second = repository.claim_next_queued(worker_id="worker-b", lease_seconds=60)
    assert second is not None and second.active_run_id == second_run_id

    artifact_store = ArtifactStore(tmp_path / "artifacts")
    published = artifact_store.publish_transcription_records(
        second.id,
        result_payload={"segments": [{"id": 1, "text": "completed"}]},
        exported_files={},
        run_id=second_run_id,
    )
    completed = repository.complete_run(
        second.id,
        second_run_id,
        worker_id="worker-b",
        result_record=published.result,
        export_records=published.exports,
        segment_count=published.segment_count,
        profile="balanced",
        language="en",
        device="cpu",
        engine="standard",
        settings={"engine": "standard"},
        execution_time=1.0,
        chunks_processed=1,
    )

    assert completed.status == JobStatus.COMPLETED.value
    assert [run.attempt_number for run in repository.list_runs(first.id)] == [2, 1]
    assert repository.list_runs(first.id)[0].status == JobStatus.COMPLETED.value
    assert repository.list_runs(first.id)[1].status == JobStatus.FAILED.value
    artifacts = repository.list_artifacts(first.id, second_run_id)
    assert len(artifacts) == 1
    assert artifacts[0].relative_path.endswith(f"runs/{second_run_id}/result.json")
    assert (
        repository.heartbeat_run(
            first.id,
            second_run_id,
            worker_id="worker-b",
            lease_seconds=60,
        )
        is False
    )


def test_worker_config_generates_unique_default_ownership_ids() -> None:
    from app.worker.local_worker import WorkerConfig

    first = WorkerConfig()
    second = WorkerConfig()

    assert first.worker_id.startswith("local-")
    assert second.worker_id.startswith("local-")
    assert first.worker_id != second.worker_id


def test_alembic_head_matches_sqlalchemy_metadata(tmp_path: Path) -> None:
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    try:
        with repository.engine.connect() as connection:
            context = MigrationContext.configure(
                connection,
                opts={
                    "compare_type": True,
                    "compare_server_default": True,
                },
            )
            assert compare_metadata(context, Base.metadata) == []
    finally:
        repository.close()


def test_retry_endpoint_reuses_job_and_creates_new_run(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = config.temp_dir / "web_uploads" / "api-retry-job" / "sample.wav"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"audio")

    app = create_app(config)
    with TestClient(app) as client:
        repository = app.state.job_repository
        created = repository.create(_queued_job("api-retry-job", upload))
        claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
        assert claimed is not None and claimed.active_run_id is not None
        first_run_id = claimed.active_run_id
        repository.fail_run(
            claimed.id,
            first_run_id,
            worker_id="worker-a",
            error_code="TestError",
            error_message="retry required",
        )

        response = client.post(f"/api/jobs/{created.id}/retry")
        assert response.status_code == 200
        payload = response.json()
        assert payload["job_id"] == created.id
        assert payload["previous_run_id"] == first_run_id
        assert payload["run_id"] != first_run_id
        assert payload["attempt_number"] == 2
        assert payload["status"] == JobStatus.QUEUED.value

        history = client.get(payload["runs_url"])
        assert history.status_code == 200
        assert [run["attempt_number"] for run in history.json()["runs"]] == [2, 1]


def test_purging_job_cascades_runs_artifacts_events_and_metrics(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    artifact_store = ArtifactStore.from_database_path(repository.db_path)
    repository.create(_queued_job("cascade-job", upload))
    claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert claimed is not None and claimed.active_run_id is not None

    published = artifact_store.publish_transcription_records(
        claimed.id,
        result_payload={"segments": [{"id": 1, "text": "hello"}]},
        exported_files={},
        run_id=claimed.active_run_id,
    )
    repository.complete_run(
        claimed.id,
        claimed.active_run_id,
        worker_id="worker-a",
        result_record=published.result,
        export_records=published.exports,
        segment_count=published.segment_count,
        profile="balanced",
        language="en",
        device="cpu",
        engine="standard",
        settings={"engine": "standard"},
        execution_time=1.0,
        chunks_processed=1,
    )

    assert repository.purge_job_row(claimed.id) is True
    with repository.engine.connect() as connection:
        counts = {
            table: connection.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
            for table in ("jobs", "job_runs", "artifacts", "job_events", "job_metrics")
        }
    assert counts == {
        "jobs": 0,
        "job_runs": 0,
        "artifacts": 0,
        "job_events": 0,
        "job_metrics": 0,
    }
    repository.close()


def test_non_owner_cannot_mutate_or_complete_active_run(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    artifact_store = ArtifactStore.from_database_path(repository.db_path)
    repository.create(_queued_job("ownership-job", upload))
    claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert claimed is not None and claimed.active_run_id is not None

    assert (
        repository.heartbeat_run(
            claimed.id,
            claimed.active_run_id,
            worker_id="worker-b",
            lease_seconds=60,
        )
        is False
    )
    assert (
        repository.update_progress(
            claimed.id,
            claimed.active_run_id,
            worker_id="worker-b",
            stage="processing",
            message="not owned",
        )
        is False
    )

    published = artifact_store.publish_transcription_records(
        claimed.id,
        result_payload={"segments": []},
        exported_files={},
        run_id=claimed.active_run_id,
    )
    with pytest.raises(RuntimeError, match="does not own"):
        repository.complete_run(
            claimed.id,
            claimed.active_run_id,
            worker_id="worker-b",
            result_record=published.result,
            export_records=published.exports,
            segment_count=0,
            profile="balanced",
            language="en",
            device="cpu",
            engine="standard",
            settings={"engine": "standard"},
            execution_time=1.0,
            chunks_processed=1,
        )

    current = repository.get(claimed.id)
    assert current is not None
    assert current.status == JobStatus.RUNNING.value
    assert current.worker_id == "worker-a"
    repository.close()


def test_artifact_id_endpoint_downloads_exact_historical_run_file(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = config.temp_dir / "web_uploads" / "artifact-api-job" / "sample.wav"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"audio")

    app = create_app(config)
    with TestClient(app) as client:
        repository = app.state.job_repository
        artifact_store = app.state.artifact_store
        repository.create(_queued_job("artifact-api-job", upload))
        first = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
        assert first is not None and first.active_run_id is not None
        first_run_id = first.active_run_id
        first_export = tmp_path / "first.srt"
        first_export.write_text("first historical subtitle", encoding="utf-8")
        published = artifact_store.publish_transcription_records(
            first.id,
            result_payload={"segments": []},
            exported_files={"srt": first_export},
            run_id=first_run_id,
        )
        first_artifact = repository.register_artifact(
            first.id,
            record=published.exports["srt"],
            run_id=first_run_id,
        )
        repository.fail_run(
            first.id,
            first_run_id,
            worker_id="worker-a",
            error_code="TestError",
            error_message="retry required",
        )
        retried = repository.retry_job(first.id)
        assert retried is not None and retried.active_run_id != first_run_id

        response = client.get(f"/api/jobs/{first.id}/artifacts/{first_artifact.id}")
        assert response.status_code == 200
        assert response.text == "first historical subtitle"

        wrong_job = client.get(f"/api/jobs/not-the-owner/artifacts/{first_artifact.id}")
        assert wrong_job.status_code == 404


def test_migration_repairs_stale_run_references_and_batch_leftovers(tmp_path: Path) -> None:
    db_path = tmp_path / "db" / "jobs.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(db_path)
    connection.executescript(
        """
        PRAGMA foreign_keys=OFF;

        CREATE TABLE jobs (
            id VARCHAR(64) NOT NULL PRIMARY KEY,
            status VARCHAR(32) NOT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            file_path TEXT NOT NULL,
            params JSON NOT NULL,
            original_filename TEXT NOT NULL,
            profile VARCHAR(64) NOT NULL,
            language VARCHAR(32) NOT NULL,
            device VARCHAR(32) NOT NULL,
            engine VARCHAR(32) NOT NULL,
            progress_message TEXT NOT NULL,
            error TEXT,
            result JSON,
            files JSON NOT NULL,
            settings JSON NOT NULL
        );

        CREATE TABLE job_events (
            id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
            job_id VARCHAR(64) NOT NULL,
            run_id VARCHAR(64),
            stage VARCHAR(128) NOT NULL,
            message TEXT NOT NULL,
            timestamp DATETIME NOT NULL,
            FOREIGN KEY(job_id) REFERENCES jobs (id) ON DELETE CASCADE
        );

        CREATE TABLE job_metrics (
            id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
            job_id VARCHAR(64) NOT NULL,
            run_id VARCHAR(64),
            execution_time FLOAT,
            chunks_processed INTEGER,
            created_at DATETIME NOT NULL,
            FOREIGN KEY(job_id) REFERENCES jobs (id) ON DELETE CASCADE
        );

        CREATE TABLE _alembic_tmp_job_events (
            id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
            job_id VARCHAR(64) NOT NULL,
            run_id VARCHAR(64),
            stage VARCHAR(128) NOT NULL,
            message TEXT NOT NULL,
            timestamp DATETIME NOT NULL
        );
        """
    )
    timestamp = "2026-07-09 12:00:00"
    connection.execute(
        """
        INSERT INTO jobs (
            id, status, created_at, updated_at, file_path, params,
            original_filename, profile, language, device, engine,
            progress_message, error, result, files, settings
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "legacy-broken",
            "completed",
            timestamp,
            timestamp,
            str(tmp_path / "legacy.wav"),
            "{}",
            "legacy.wav",
            "balanced",
            "auto",
            "cpu",
            "profile",
            "Completed",
            None,
            None,
            "{}",
            "{}",
        ),
    )
    connection.execute(
        """
        INSERT INTO job_events (job_id, run_id, stage, message, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """,
        ("legacy-broken", "stale-run-id", "legacy", "valid parent", timestamp),
    )
    connection.execute(
        """
        INSERT INTO job_events (job_id, run_id, stage, message, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """,
        ("missing-job", "missing-run", "orphan", "orphan event", timestamp),
    )
    connection.execute(
        """
        INSERT INTO job_metrics (
            job_id, run_id, execution_time, chunks_processed, created_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        ("legacy-broken", "stale-run-id", 1.0, 1, timestamp),
    )
    connection.execute(
        """
        INSERT INTO job_metrics (
            job_id, run_id, execution_time, chunks_processed, created_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        ("missing-job", "missing-run", 2.0, 2, timestamp),
    )
    connection.commit()
    connection.close()

    repository = SQLiteJobRepository(db_path)
    migrated = repository.get("legacy-broken")
    assert migrated is not None
    assert migrated.active_run_id is not None

    with repository.engine.connect() as sql_connection:
        event_rows = sql_connection.execute(text("SELECT job_id, run_id FROM job_events ORDER BY id")).all()
        metric_rows = sql_connection.execute(text("SELECT job_id, run_id FROM job_metrics ORDER BY id")).all()
        temporary_table = sql_connection.execute(
            text(
                "SELECT name FROM sqlite_master " "WHERE type = 'table' AND name = '_alembic_tmp_job_events'"
            )
        ).first()
        foreign_key_violations = sql_connection.execute(text("PRAGMA foreign_key_check")).all()

    assert event_rows == [("legacy-broken", migrated.active_run_id)]
    assert metric_rows == [("legacy-broken", migrated.active_run_id)]
    assert temporary_table is None
    assert foreign_key_violations == []
