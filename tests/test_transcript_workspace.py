from __future__ import annotations

import copy
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.api.server import create_app
from app.core.config import AppConfig
from app.storage.models import TranscriptDocumentRow, TranscriptRevisionRow
from app.storage.repository import SQLiteJobRepository, WebJob, utc_now
from app.transcript.contracts import (
    MAX_TRANSCRIPT_PAYLOAD_BYTES,
    TranscriptValidationError,
    decode_payload,
)
from app.transcript.repository import TranscriptConflictError, TranscriptWorkspaceRepository
from app.transcript.service import TranscriptWorkspaceService


def _config(tmp_path: Path) -> AppConfig:
    return replace(
        AppConfig.from_env(),
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "db" / "jobs.sqlite3",
        job_gc_enabled=False,
        asr_preflight_enabled=False,
    )


def _source_result() -> dict[str, object]:
    return {
        "segments": [
            {
                "id": 1,
                "start": 0.0,
                "end": 1.2,
                "text": "Original first segment",
                "speaker": "SPEAKER_00",
                "avg_logprob": -0.2,
            },
            {
                "id": 2,
                "start": 1.2,
                "end": 2.4,
                "text": "Original second segment",
                "speaker": "SPEAKER_01",
            },
        ],
        "detected_language": "en",
        "duration_seconds": 2.4,
        "profile_name": "balanced",
        "settings": {},
    }


def _seed_completed_job(
    app: FastAPI,
    tmp_path: Path,
    *,
    job_id: str = "workspace-job",
) -> tuple[WebJob, dict[str, object]]:
    repository = app.state.job_repository
    artifact_store = app.state.artifact_store
    upload = tmp_path / f"{job_id}.wav"
    upload.write_bytes(b"audio")
    now = utc_now()
    job = WebJob(
        id=job_id,
        status="completed",
        original_filename=upload.name,
        uploaded_path=str(upload),
        created_at=now,
        updated_at=now,
        progress_message="Completed",
    )
    repository.create(job)
    source = _source_result()
    metadata, files = artifact_store.publish_transcription(
        job_id,
        result_payload=source,
        exported_files={},
    )
    stored = repository.update(job_id, result=metadata, files=files)
    assert stored is not None
    return stored, source


def _save_payload(
    document: dict[str, object],
    segments: list[dict[str, object]],
    *,
    mutation_id: str,
) -> dict[str, object]:
    return {
        "job_id": document["job_id"],
        "base_revision": document["revision"],
        "base_sha256": document["sha256"],
        "mutation_id": mutation_id,
        "segments": segments,
    }


def test_workspace_persists_structural_edits_across_server_restart(tmp_path: Path) -> None:
    config = _config(tmp_path)
    app = create_app(config)

    with TestClient(app) as client:
        job, source = _seed_completed_job(app, tmp_path)
        initial_response = client.get(f"/api/jobs/{job.id}/transcript")
        assert initial_response.status_code == 200
        initial = initial_response.json()
        assert initial["revision"] == 1
        assert initial_response.headers["etag"].startswith('"r1-')

        edited = [
            {
                **initial["segments"][0],
                "id": "split-a",
                "end": 0.6,
                "text": "Corrected first half",
                "speaker": "Alice",
            },
            {
                **initial["segments"][0],
                "id": "split-b",
                "start": 0.6,
                "text": "Corrected second half",
                "speaker": "Alice",
            },
            {
                **initial["segments"][1],
                "id": "merged-tail",
                "text": "Merged and corrected tail",
                "speaker": "Bob",
            },
        ]
        saved_response = client.put(
            f"/api/jobs/{job.id}/transcript",
            json=_save_payload(
                initial,
                edited,
                mutation_id="mutation:persistence-0001",
            ),
        )
        assert saved_response.status_code == 200
        saved = saved_response.json()["document"]
        assert saved["revision"] == 2
        assert [segment["id"] for segment in saved["segments"]] == [
            "split-a",
            "split-b",
            "merged-tail",
        ]
        assert saved["speakers"] == ["Alice", "Bob"]
        assert app.state.artifact_store.load_json(job.id, job.result) == source

    restarted_app = create_app(config)
    with TestClient(restarted_app) as client:
        persisted = client.get("/api/jobs/workspace-job/transcript")
        editor = client.get("/editor/workspace-job")

        assert persisted.status_code == 200
        assert persisted.json()["revision"] == 2
        assert persisted.json()["segments"] == saved["segments"]
        assert editor.status_code == 200
        assert "Corrected first half" in editor.text
        assert "Opening saved workspace" in editor.text


def test_workspace_optimistic_concurrency_and_idempotency(tmp_path: Path) -> None:
    app = create_app(_config(tmp_path))
    with TestClient(app) as client:
        job, _source = _seed_completed_job(app, tmp_path)
        initial = client.get(f"/api/jobs/{job.id}/transcript").json()

        first_segments = copy.deepcopy(initial["segments"])
        first_segments[0]["text"] = "Saved by the first tab"
        first_request = _save_payload(
            initial,
            first_segments,
            mutation_id="mutation:first-tab-000001",
        )
        first = client.put(f"/api/jobs/{job.id}/transcript", json=first_request)
        assert first.status_code == 200
        assert first.json()["document"]["revision"] == 2
        assert first.json()["idempotent_replay"] is False

        replay = client.put(f"/api/jobs/{job.id}/transcript", json=first_request)
        assert replay.status_code == 200
        assert replay.json()["document"]["revision"] == 2
        assert replay.json()["applied_revision"] == 2
        assert replay.json()["idempotent_replay"] is True

        stale_segments = copy.deepcopy(initial["segments"])
        stale_segments[0]["text"] = "Stale second tab"
        stale = client.put(
            f"/api/jobs/{job.id}/transcript",
            json=_save_payload(
                initial,
                stale_segments,
                mutation_id="mutation:second-tab-00001",
            ),
        )
        assert stale.status_code == 409
        assert stale.json()["error"]["code"] == "transcript_revision_conflict"
        assert stale.json()["current"]["revision"] == 2
        assert stale.json()["current"]["segments"][0]["text"] == "Saved by the first tab"

        current = stale.json()["current"]
        reused_mutation = client.put(
            f"/api/jobs/{job.id}/transcript",
            json=_save_payload(
                current,
                stale_segments,
                mutation_id="mutation:first-tab-000001",
            ),
        )
        assert reused_mutation.status_code == 409
        assert reused_mutation.json()["error"]["code"] == "transcript_mutation_conflict"


def test_identical_autosave_does_not_create_history_noise(tmp_path: Path) -> None:
    app = create_app(_config(tmp_path))
    with TestClient(app) as client:
        job, _source = _seed_completed_job(app, tmp_path)
        initial = client.get(f"/api/jobs/{job.id}/transcript").json()
        response = client.put(
            f"/api/jobs/{job.id}/transcript",
            json=_save_payload(
                initial,
                initial["segments"],
                mutation_id="mutation:no-op-autosave-001",
            ),
        )

        assert response.status_code == 200
        assert response.json()["document"]["revision"] == 1
        assert response.json()["applied_revision"] == 1
        history = client.get(f"/api/jobs/{job.id}/transcript/revisions").json()
        assert [item["revision"] for item in history["revisions"]] == [1]


def test_restore_creates_a_new_revision_and_exports_saved_document(tmp_path: Path) -> None:
    app = create_app(_config(tmp_path))
    with TestClient(app) as client:
        job, source = _seed_completed_job(app, tmp_path)
        initial = client.get(f"/api/jobs/{job.id}/transcript").json()
        edited_segments = copy.deepcopy(initial["segments"])
        edited_segments[0]["text"] = "Server canonical edit"
        edited_segments[0]["speaker"] = "Alice"
        saved_response = client.put(
            f"/api/jobs/{job.id}/transcript",
            json=_save_payload(
                initial,
                edited_segments,
                mutation_id="mutation:export-edit-00001",
            ),
        )
        assert saved_response.status_code == 200
        saved = saved_response.json()["document"]

        text_export = client.get(f"/api/jobs/{job.id}/transcript/export/txt")
        srt_export = client.get(f"/api/jobs/{job.id}/transcript/export/srt")
        vtt_export = client.get(f"/api/jobs/{job.id}/transcript/export/vtt")
        json_export = client.get(f"/api/jobs/{job.id}/transcript/export/json")

        assert text_export.status_code == 200
        assert "Alice: Server canonical edit" in text_export.text
        assert "00:00:00.000 --> 00:00:01.200" in text_export.text
        assert srt_export.text.startswith("1\n00:00:00,000 --> 00:00:01,200")
        assert "Alice: Server canonical edit" in srt_export.text
        assert vtt_export.text.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.200")
        assert json_export.json()["revision"] == 2
        assert json_export.json()["segments"] == saved["segments"]
        for response in (text_export, srt_export, vtt_export, json_export):
            assert response.headers["x-transcript-revision"] == "2"
            assert "attachment" in response.headers["content-disposition"]

        restore_response = client.post(
            f"/api/jobs/{job.id}/transcript/revisions/1/restore",
            json={
                "job_id": job.id,
                "base_revision": saved["revision"],
                "base_sha256": saved["sha256"],
                "mutation_id": "mutation:restore-original-01",
            },
        )
        assert restore_response.status_code == 200
        restored = restore_response.json()["document"]
        assert restored["revision"] == 3
        assert [item["text"] for item in restored["segments"]] == [
            "Original first segment",
            "Original second segment",
        ]

        history = client.get(f"/api/jobs/{job.id}/transcript/revisions").json()
        assert [item["revision"] for item in history["revisions"]] == [3, 2, 1]
        assert history["revisions"][0]["reason"] == "restore"
        assert history["revisions"][0]["restored_from_revision"] == 1

        historical_export = client.get(
            f"/api/jobs/{job.id}/transcript/export/txt",
            params={"revision": 2, "sha256": saved["sha256"]},
        )
        assert historical_export.status_code == 200
        assert historical_export.headers["x-transcript-revision"] == "2"
        assert "Server canonical edit" in historical_export.text
        current_export = client.get(f"/api/jobs/{job.id}/transcript/export/txt")
        assert current_export.headers["x-transcript-revision"] == "3"
        assert "Original first segment" in current_export.text
        checksum_mismatch = client.get(
            f"/api/jobs/{job.id}/transcript/export/txt",
            params={"revision": 2, "sha256": "0" * 64},
        )
        assert checksum_mismatch.status_code == 409
        assert app.state.artifact_store.load_json(job.id, job.result) == source


@pytest.mark.parametrize(
    "mutate",
    [
        lambda segments: segments.__setitem__(1, {**segments[1], "id": segments[0]["id"]}),
        lambda segments: segments.reverse(),
        lambda segments: segments.__setitem__(0, {**segments[0], "start": 1.0, "end": 1.0}),
        lambda segments: segments.__setitem__(0, {**segments[0], "speaker": "x" * 129}),
    ],
)
def test_workspace_rejects_invalid_documents_without_advancing_revision(
    tmp_path: Path,
    mutate,
) -> None:
    app = create_app(_config(tmp_path))
    with TestClient(app) as client:
        job, _source = _seed_completed_job(app, tmp_path)
        initial = client.get(f"/api/jobs/{job.id}/transcript").json()
        segments = copy.deepcopy(initial["segments"])
        mutate(segments)

        response = client.put(
            f"/api/jobs/{job.id}/transcript",
            json=_save_payload(
                initial,
                segments,
                mutation_id="mutation:invalid-input-0001",
            ),
        )
        assert response.status_code == 422
        current = client.get(f"/api/jobs/{job.id}/transcript").json()
        assert current["revision"] == 1
        assert current["sha256"] == initial["sha256"]


def test_concurrent_compare_and_swap_allows_exactly_one_writer(tmp_path: Path) -> None:
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    try:
        upload = tmp_path / "sample.wav"
        upload.write_bytes(b"audio")
        now = utc_now()
        repository.create(
            WebJob(
                id="concurrent-job",
                status="completed",
                original_filename=upload.name,
                uploaded_path=str(upload),
                created_at=now,
                updated_at=now,
                progress_message="Completed",
                result=_source_result(),
            )
        )
        workspace = TranscriptWorkspaceService(TranscriptWorkspaceRepository(repository.session_factory))
        document = workspace.ensure_document("concurrent-job", _source_result())
        barrier = Barrier(2)

        def save(index: int) -> str:
            segments = [item.to_dict() for item in document.payload.segments]
            segments[0]["text"] = f"writer-{index}"
            barrier.wait()
            try:
                workspace.save_document(
                    "concurrent-job",
                    base_revision=document.revision,
                    base_sha256=document.sha256,
                    mutation_id=f"mutation:concurrent-{index:08d}",
                    segments=segments,
                )
            except TranscriptConflictError:
                return "conflict"
            return "saved"

        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = sorted(executor.map(save, range(2)))
        assert outcomes == ["conflict", "saved"]
        assert workspace.repository.get("concurrent-job").revision == 2
    finally:
        repository.close()


def test_job_deletion_cascades_transcript_workspace_rows(tmp_path: Path) -> None:
    app = create_app(_config(tmp_path))
    with TestClient(app) as client:
        job, _source = _seed_completed_job(app, tmp_path)
        assert client.get(f"/api/jobs/{job.id}/transcript").status_code == 200
        repository = app.state.job_repository
        assert repository.purge_job_row(job.id) is True

        with repository.session_factory() as session:
            assert session.scalar(select(func.count()).select_from(TranscriptDocumentRow)) == 0
            assert session.scalar(select(func.count()).select_from(TranscriptRevisionRow)) == 0


def test_compressed_transcript_decoder_rejects_oversized_or_corrupt_data() -> None:
    with pytest.raises(TranscriptValidationError, match="invalid or too large"):
        decode_payload(
            zlib.compress(b"x" * (MAX_TRANSCRIPT_PAYLOAD_BYTES + 1)),
            expected_size=MAX_TRANSCRIPT_PAYLOAD_BYTES,
            expected_sha256="0" * 64,
        )
