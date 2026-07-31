from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import update

from app.api.server import create_app
from app.asr.failures import CudaOutOfMemoryError
from app.core.config import AppConfig
from app.core.models import HardwareResources, RuntimeSettings
from app.storage.artifact_store import ArtifactStore
from app.storage.models import JobRunRow
from app.storage.repository import (
    InMemoryJobRepository,
    SQLiteJobRepository,
    WebJob,
    utc_datetime,
    utc_now,
)
from app.worker import local_worker as worker_module
from app.worker.local_worker import LocalTranscriptionWorker, WorkerConfig


def _config(tmp_path: Path, **updates: object) -> AppConfig:
    values: dict[str, object] = {
        "profile": "auto",
        "explicit_overrides": (),
        "output_dir": tmp_path / "output",
        "log_dir": tmp_path / "logs",
        "temp_dir": tmp_path / "temp",
        "job_db_path": tmp_path / "db" / "jobs.sqlite3",
        "job_gc_enabled": False,
        "resource_aware_runtime": True,
        "resource_fallback_max_attempts": 2,
    }
    values.update(updates)
    return replace(AppConfig.from_env(), **values)


def _queued_job(job_id: str, upload: Path, *, config: AppConfig | None = None) -> WebJob:
    now = utc_now()
    settings: dict[str, object] = {}
    if config is not None:
        settings["config_overrides"] = {
            "profile": config.profile,
            "device": config.device,
            "model_size": config.model_size,
            "compute_type": config.compute_type,
            "engine": config.engine,
            "batch_size": config.batch_size,
            "explicit_overrides": list(config.explicit_overrides),
        }
    return WebJob(
        id=job_id,
        status="queued",
        original_filename=upload.name,
        uploaded_path=str(upload),
        created_at=now,
        updated_at=now,
        profile="auto",
        device="auto",
        progress_message="Queued",
        settings=settings,
    )


def _runtime() -> RuntimeSettings:
    return RuntimeSettings(
        profile_name="balanced_batch",
        profile_description="test runtime",
        engine="batched",
        model_size="large-v3",
        language="auto",
        device="cuda",
        compute_type="float16",
        batch_size=8,
        beam_size=5,
        best_of=5,
        patience=1.0,
        temperature=0.0,
        vad_filter=True,
        vad_min_silence_duration_ms=500,
        vad_threshold=0.5,
        vad_min_speech_duration_ms=250,
        vad_max_speech_duration_s=45.0,
        vad_speech_pad_ms=400,
        chunk_length_seconds=900,
        chunk_overlap_seconds=2,
        word_timestamps=False,
        condition_on_previous_text=False,
    )


def _hardware() -> HardwareResources:
    return HardwareResources(
        cuda_available=True,
        cuda_device_count=1,
        cpu_count=8,
        available_ram_bytes=16 * 1024**3,
        supported_compute_types={
            "cuda": ["float16", "int8_float16", "int8"],
            "cpu": ["int8", "float32"],
        },
        cuda_name="Test GPU",
        cuda_vram_total_mb=8192,
        cuda_vram_free_mb=5000,
    )


def _queue_fallback(
    repository: SQLiteJobRepository,
    *,
    job_id: str,
    run_id: str,
    worker_id: str,
    max_attempts: int = 2,
):
    return repository.fail_run_and_queue_resource_fallback(
        job_id,
        run_id,
        worker_id=worker_id,
        error_code="cuda_out_of_memory",
        error_message="CUDA ran out of memory while executing the transcription plan.",
        fallback_reason="cuda_out_of_memory",
        runtime_overrides={
            "model_size": "large-v3",
            "device": "cuda",
            "compute_type": "int8_float16",
            "engine": "standard",
            "batch_size": 1,
        },
        resource_evidence={"policy_version": "resource-admission-v1"},
        max_fallback_attempts=max_attempts,
    )


def test_sqlite_resource_fallback_is_atomic_and_bounded(tmp_path: Path) -> None:
    upload = tmp_path / "audio.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    repository.create(_queued_job("resource-lineage", upload))
    first = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert first is not None and first.active_run_id is not None

    queued = _queue_fallback(
        repository,
        job_id=first.id,
        run_id=first.active_run_id,
        worker_id="worker-a",
        max_attempts=1,
    )
    assert queued is not None and queued.queued is True
    second = repository.claim_next_queued(worker_id="worker-b", lease_seconds=60)
    assert second is not None and second.active_run_id == queued.fallback_run_id

    exhausted = _queue_fallback(
        repository,
        job_id=second.id,
        run_id=second.active_run_id,
        worker_id="worker-b",
        max_attempts=1,
    )
    assert exhausted is not None and exhausted.queued is False
    assert repository.get(first.id).status == "failed"  # type: ignore[union-attr]

    runs = repository.list_runs(first.id)
    assert len(runs) == 2
    assert runs[0].fallback_from_run_id == first.active_run_id
    assert runs[0].fallback_step == 1
    assert runs[0].runtime_overrides["compute_type"] == "int8_float16"
    assert runs[0].resource_evidence["policy_version"] == "resource-admission-v1"
    assert runs[1].status == "failed"
    repository.close()


def test_worker_queues_new_run_only_for_confirmed_cuda_oom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    upload = tmp_path / "long.wav"
    upload.write_bytes(b"audio")
    repository = InMemoryJobRepository()
    repository.create(_queued_job("oom-job", upload))
    cache_cleared: list[bool] = []

    class OOMTranscriber:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.runtime = _runtime()

        def transcribe_file(self, _path: Path):
            raise CudaOutOfMemoryError("CUDA ran out of memory")

    monkeypatch.setattr(worker_module, "LocalTranscriber", OOMTranscriber)
    monkeypatch.setattr(worker_module, "detect_runtime_resources", lambda _logger: _hardware())
    monkeypatch.setattr(worker_module, "clear_model_cache", lambda _logger: cache_cleared.append(True))
    worker = LocalTranscriptionWorker(
        base_config=config,
        repository=repository,
        artifact_store=ArtifactStore.from_database_path(config.job_db_path),
        worker_config=WorkerConfig(worker_id="oom-worker", once=True),
    )

    assert worker.run_once() is True
    recovered = repository.get("oom-job")
    assert recovered is not None and recovered.status == "queued"
    runs = repository.list_runs(recovered.id)
    assert len(runs) == 2
    assert runs[0].fallback_from_run_id == runs[1].id
    assert runs[0].fallback_reason == "cuda_out_of_memory"
    assert runs[0].runtime_overrides != {}
    assert runs[1].error_code == "cuda_out_of_memory"
    assert cache_cleared == [True]


def test_worker_does_not_retry_unknown_asr_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    upload = tmp_path / "broken.wav"
    upload.write_bytes(b"audio")
    repository = InMemoryJobRepository()
    repository.create(_queued_job("ordinary-failure", upload))

    class BrokenTranscriber:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.runtime = _runtime()

        def transcribe_file(self, _path: Path):
            raise RuntimeError("decoder returned invalid timestamps")

    monkeypatch.setattr(worker_module, "LocalTranscriber", BrokenTranscriber)
    worker = LocalTranscriptionWorker(
        base_config=config,
        repository=repository,
        artifact_store=ArtifactStore.from_database_path(config.job_db_path),
        worker_config=WorkerConfig(worker_id="ordinary-worker", once=True),
    )

    assert worker.run_once() is True
    failed = repository.get("ordinary-failure")
    assert failed is not None and failed.status == "failed"
    assert len(repository.list_runs(failed.id)) == 1
    assert repository.list_runs(failed.id)[0].error_code == "RuntimeError"


def test_crash_recovery_preserves_resource_fallback_runtime(tmp_path: Path) -> None:
    upload = tmp_path / "audio.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    repository.create(_queued_job("fallback-recovery", upload))
    first = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert first is not None and first.active_run_id is not None
    fallback = _queue_fallback(
        repository,
        job_id=first.id,
        run_id=first.active_run_id,
        worker_id="worker-a",
    )
    assert fallback is not None and fallback.fallback_run_id is not None
    second = repository.claim_next_queued(worker_id="worker-b", lease_seconds=60)
    assert second is not None and second.active_run_id == fallback.fallback_run_id

    with repository.session_factory.begin() as session:
        session.execute(
            update(JobRunRow)
            .where(JobRunRow.id == second.active_run_id)
            .values(lease_expires_at=utc_datetime() - timedelta(seconds=1))
        )
    swept = repository.recover_stale_running(
        older_than_seconds=3600,
        max_recovery_attempts=1,
    )
    assert swept.recovery_attempts_created == 1
    recovery = repository.list_runs(first.id)[0]
    assert recovery.resume_from_run_id == second.active_run_id
    assert recovery.fallback_from_run_id == first.active_run_id
    assert recovery.fallback_step == 1
    assert recovery.runtime_overrides["compute_type"] == "int8_float16"
    repository.close()


def test_resource_fallback_lineage_is_exposed_by_run_history_api(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = tmp_path / "audio.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(config.job_db_path)
    repository.create(_queued_job("resource-api", upload))
    first = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert first is not None and first.active_run_id is not None
    fallback = _queue_fallback(
        repository,
        job_id=first.id,
        run_id=first.active_run_id,
        worker_id="worker-a",
    )
    assert fallback is not None
    repository.close()

    app = create_app(config, embedded_worker=False)
    with TestClient(app) as client:
        response = client.get("/api/jobs/resource-api/runs")
    assert response.status_code == 200
    active = response.json()["runs"][0]
    assert active["fallback_from_run_id"] == first.active_run_id
    assert active["fallback_reason"] == "cuda_out_of_memory"
    assert active["fallback_step"] == 1
    assert active["runtime_overrides"]["compute_type"] == "int8_float16"
    assert active["resource_evidence"]["policy_version"] == "resource-admission-v1"


def test_resource_fallback_migration_upgrade_and_downgrade_preserve_runs(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.sqlite3"
    upload = tmp_path / "audio.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(db_path)
    created = repository.create(_queued_job("migration-resource", upload))
    run_id = created.active_run_id
    repository.add_event(created.id, "test", "preserve run reference")
    repository.close()

    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    config.attributes["use_job_db_path_env"] = False

    command.downgrade(config, "0003_worker_recovery")
    connection = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(job_runs)")}
        assert "runtime_overrides" not in columns
        assert connection.execute(
            "SELECT COUNT(*) FROM job_runs WHERE id = ?",
            (run_id,),
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT run_id FROM job_events WHERE stage = 'test'",
        ).fetchone()[0] == run_id
    finally:
        connection.close()

    command.upgrade(config, "head")
    restored = SQLiteJobRepository(db_path)
    try:
        run = restored.list_runs(created.id)[0]
        assert run.id == run_id
        assert run.runtime_overrides == {}
        assert run.resource_evidence == {}
    finally:
        restored.close()
