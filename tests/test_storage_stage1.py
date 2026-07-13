from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text

from app.api.server import create_app
from app.core.config import AppConfig
from app.storage.artifact_store import ArtifactSecurityError, ArtifactStore
from app.storage.repository import JobEventRow, JobMetricRow, SQLiteJobRepository, WebJob, utc_now


def _job(job_id: str, uploaded_path: Path) -> WebJob:
    now = utc_now()
    return WebJob(
        id=job_id,
        status="completed",
        original_filename=uploaded_path.name,
        uploaded_path=str(uploaded_path),
        created_at=now,
        updated_at=now,
        progress_message="Completed",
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


def test_sqlite_pragmas_and_cascade_delete(tmp_path: Path) -> None:
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"audio")
    job = _job("job-cascade", upload)
    repository.create(job)
    repository.add_event(job.id, "test", "event")
    repository.add_metrics(job.id, execution_time=1.0, chunks_processed=2)

    with repository.engine.connect() as connection:
        assert connection.execute(text("PRAGMA foreign_keys")).scalar_one() == 1
        assert connection.execute(text("PRAGMA journal_mode")).scalar_one().lower() == "wal"
        assert connection.execute(text("PRAGMA synchronous")).scalar_one() == 1

    assert repository.purge_job_row(job.id) is True

    with repository.session_factory() as session:
        assert session.scalar(select(func.count()).select_from(JobEventRow)) == 0
        assert session.scalar(select(func.count()).select_from(JobMetricRow)) == 0

    repository.close()


def test_artifact_store_is_atomic_relative_and_traversal_safe(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "data" / "jobs")
    source = tmp_path / "transcript.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
    payload = {"segments": [{"id": 1, "text": "Hello"}], "detected_language": "en"}

    result_metadata, files = store.publish_transcription(
        "job-safe",
        result_payload=payload,
        exported_files={"srt": source},
    )

    assert result_metadata["segment_count"] == 1
    assert result_metadata["relative_path"] == "job-safe/result.json"
    assert files == {
        "json": "job-safe/result.json",
        "srt": "job-safe/srt.srt",
    }
    assert store.load_json("job-safe", result_metadata) == payload
    assert not list((tmp_path / "data" / "jobs" / "job-safe").glob("*.tmp"))

    with pytest.raises(ArtifactSecurityError):
        store.resolve("job-safe", "job-safe/../other-job/result.json", must_exist=False)

    with pytest.raises(ArtifactSecurityError):
        store.resolve("job-safe", "other-job/result.json", must_exist=False)


def test_api_job_list_uses_strict_lightweight_contract(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = config.temp_dir / "web_uploads" / "job-api" / "sample.wav"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"audio")

    app = create_app(config)
    with TestClient(app) as client:
        repository = app.state.job_repository
        artifact_store = app.state.artifact_store
        job = _job("job-api", upload)
        repository.create(job)

        result_payload = {
            "segments": [{"id": index, "text": "x" * 1000} for index in range(100)],
            "detected_language": "en",
        }
        result_metadata, files = artifact_store.publish_transcription(
            job.id,
            result_payload=result_payload,
            exported_files={},
        )
        repository.update(job.id, result=result_metadata, files=files)

        response = client.get("/api/jobs")
        assert response.status_code == 200
        payload = response.json()
        assert payload["jobs"][0]["segment_count"] == 100
        assert "result" not in payload["jobs"][0]
        assert "settings" not in payload["jobs"][0]
        assert "uploaded_path" not in payload["jobs"][0]
        assert "files" not in payload["jobs"][0]
        assert len(json.dumps(payload)) < 5000

        detail = client.get(f"/api/jobs/{job.id}")
        assert detail.status_code == 200
        assert detail.json()["files"]["json"].endswith(f"/{job.id}/download/json")

        result = client.get(f"/api/jobs/{job.id}/result")
        assert result.status_code == 200
        assert len(result.json()["segments"]) == 100


def test_download_rejects_path_outside_job_artifact_directory(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = config.temp_dir / "web_uploads" / "job-traversal" / "sample.wav"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"audio")
    secret = tmp_path / "secret.txt"
    secret.write_text("secret", encoding="utf-8")

    app = create_app(config)
    with TestClient(app) as client:
        repository = app.state.job_repository
        job = _job("job-traversal", upload)
        job.files = {"txt": str(secret)}
        repository.create(job)

        response = client.get(f"/downloads/{job.id}/txt")
        assert response.status_code == 403
        assert response.json() == {"error": "artifact path is not allowed"}


def test_worker_persists_large_result_outside_sqlite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.worker import local_worker as worker_module

    config = _config(tmp_path)
    upload = config.temp_dir / "web_uploads" / "job-worker" / "sample.wav"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(config.job_db_path)
    artifact_store = ArtifactStore.from_database_path(config.job_db_path)

    job = _job("job-worker", upload)
    job.status = "queued"
    job.progress_message = "Queued"
    repository.create(job)

    exported_txt = tmp_path / "pipeline-output.txt"
    exported_txt.write_text("transcript", encoding="utf-8")
    pipeline_manifest = tmp_path / "pipeline_manifest.json"
    pipeline_manifest.write_text('{"status": "completed"}', encoding="utf-8")
    artifact_lineage = tmp_path / "artifact_lineage.json"
    artifact_lineage.write_text('{"edges": []}', encoding="utf-8")
    assembled_transcript = tmp_path / "assembled_transcript.json"
    assembled_transcript.write_text('{"segments": []}', encoding="utf-8")
    large_result = {
        "segments": [{"id": index, "text": "x" * 2000} for index in range(250)],
        "detected_language": "en",
    }

    class FakeResult:
        pipeline_telemetry = None
        profile_name = "balanced"
        detected_language = "en"
        device = "cpu"
        settings = {"engine": "standard"}

        def to_dict(self) -> dict[str, object]:
            return large_result

    class FakeTranscriber:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def transcribe_file(self, _input_path: Path):
            return FakeResult(), {
                "txt": exported_txt,
                "pipeline_manifest": pipeline_manifest,
                "artifact_lineage": artifact_lineage,
                "assembled_transcript": assembled_transcript,
            }

    monkeypatch.setattr(worker_module, "LocalTranscriber", FakeTranscriber)
    worker = worker_module.LocalTranscriptionWorker(
        base_config=config,
        repository=repository,
        artifact_store=artifact_store,
    )

    assert worker.run_once() is True
    stored = repository.get(job.id)
    assert stored is not None
    assert stored.status == "completed"
    assert stored.result is not None
    assert "segments" not in stored.result
    assert stored.result["segment_count"] == 250
    assert stored.active_run_id is not None
    run_prefix = f"job-worker/runs/{stored.active_run_id}"
    assert stored.files == {
        "json": f"{run_prefix}/result.json",
        "txt": f"{run_prefix}/txt.txt",
        "pipeline_manifest": f"{run_prefix}/pipeline_manifest.json",
        "artifact_lineage": f"{run_prefix}/artifact_lineage.json",
        "assembled_transcript": f"{run_prefix}/assembled_transcript.json",
    }
    assert artifact_store.load_json(job.id, stored.result) == large_result

    with repository.engine.connect() as connection:
        stored_json_size = connection.execute(
            text("SELECT length(result) FROM jobs WHERE id = :job_id"),
            {"job_id": job.id},
        ).scalar_one()
    assert stored_json_size < 1000
    repository.close()


def test_lifespan_migrates_legacy_inline_result(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = config.temp_dir / "web_uploads" / "job-legacy" / "sample.wav"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"audio")

    repository = SQLiteJobRepository(config.job_db_path)
    job = _job("job-legacy", upload)
    job.result = {"segments": [{"id": 1, "text": "legacy"}], "detected_language": "en"}
    repository.create(job)
    repository.close()

    app = create_app(config)
    with TestClient(app) as client:
        migrated = app.state.job_repository.get(job.id)
        assert migrated is not None
        assert migrated.result is not None
        assert "segments" not in migrated.result
        assert migrated.active_run_id is not None
        assert migrated.result["relative_path"] == (f"job-legacy/runs/{migrated.active_run_id}/result.json")
        assert migrated.result["segment_count"] == 1

        response = client.get(f"/api/jobs/{job.id}/result")
        assert response.status_code == 200
        assert response.json()["segments"][0]["text"] == "legacy"


def test_legacy_download_is_migrated_only_from_job_owned_directory(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = config.temp_dir / "web_uploads" / "job-download" / "sample.wav"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"audio")

    output_job_dir = config.output_dir / "sample_hash"
    output_job_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_job_dir / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    legacy_srt = output_job_dir / "sample.srt"
    legacy_srt.write_text("legacy subtitle", encoding="utf-8")

    repository = SQLiteJobRepository(config.job_db_path)
    job = _job("job-download", upload)
    job.result = {
        "segments": [{"id": 1, "text": "legacy subtitle"}],
        "settings": {"manifest_path": str(manifest)},
    }
    job.settings = {"manifest_path": str(manifest)}
    job.files = {"srt": str(legacy_srt)}
    repository.create(job)
    repository.close()

    app = create_app(config)
    with TestClient(app) as client:
        response = client.get(f"/downloads/{job.id}/srt")
        assert response.status_code == 200
        assert response.content == b"legacy subtitle"

        migrated = app.state.job_repository.get(job.id)
        assert migrated is not None
        assert migrated.active_run_id is not None
        assert migrated.files["srt"] == (f"job-download/runs/{migrated.active_run_id}/srt.srt")
        assert app.state.artifact_store.resolve(job.id, migrated.files["srt"]).is_file()
