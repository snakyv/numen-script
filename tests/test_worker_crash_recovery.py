from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import update

from app.api.server import create_app
from app.core.config import AppConfig
from app.core.models import SpeechWindowPlan, TranscriptSegment
from app.media.chunker import build_chunk_plan
from app.pipeline.recovery import (
    RecoveryExpectations,
    RecoveryRejectedError,
    RecoveryReport,
    RecoverySource,
    import_recovery_prefix,
)
from app.pipeline.serialization import segment_from_dict
from app.pipeline.stages.transcription import TranscriptionRepairExecutor
from app.segmentation import SegmentationOwner, SegmentationReport
from app.storage.artifact_store import ArtifactStore
from app.storage.checkpoints import checkpoint_path, save_checkpoint
from app.storage.manifest import ManifestStore, now_utc_iso, read_json, write_json
from app.storage.models import JobRunRow
from app.storage.repository import SQLiteJobRepository, WebJob, utc_datetime, utc_now
from app.worker import local_worker as worker_module
from app.worker.local_worker import LocalTranscriptionWorker, WorkerConfig, _RunHeartbeat

_PLAN_VERSION = "3"
_PLAN_HASH = "a" * 64
_INPUT_FINGERPRINT = "b" * 64
_PREPARED_FINGERPRINT = "c" * 64
_MODEL_IDENTITY = "large-v3@revision:cuda:float16:standard"
_SPEECH_PLAN_HASH = "d" * 64
_CHUNK_PLAN_HASH = "e" * 64
_REPAIR_POLICY = "unified-repair-policy-v1"


def _config(tmp_path: Path) -> AppConfig:
    return replace(
        AppConfig.from_env(),
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "db" / "jobs.sqlite3",
        job_gc_enabled=False,
        worker_auto_recovery=True,
        worker_max_recovery_attempts=2,
    )


def _queued_job(job_id: str, upload: Path) -> WebJob:
    now = utc_now()
    return WebJob(
        id=job_id,
        status="queued",
        original_filename=upload.name,
        uploaded_path=str(upload),
        created_at=now,
        updated_at=now,
        progress_message="Queued",
    )


def _expire_run(repository: SQLiteJobRepository, run_id: str) -> datetime:
    expired_at = utc_datetime() - timedelta(seconds=1)
    with repository.session_factory.begin() as session:
        session.execute(
            update(JobRunRow)
            .where(JobRunRow.id == run_id)
            .values(lease_expires_at=expired_at)
        )
    return expired_at


def _expectations(job_id: str) -> RecoveryExpectations:
    return RecoveryExpectations(
        job_id=job_id,
        plan_version=_PLAN_VERSION,
        plan_hash=_PLAN_HASH,
        input_fingerprint=_INPUT_FINGERPRINT,
        prepared_audio_fingerprint=_PREPARED_FINGERPRINT,
        model_identity=_MODEL_IDENTITY,
        segmentation_owner="external_vad",
        speech_window_plan_hash=_SPEECH_PLAN_HASH,
        chunk_plan_hash=_CHUNK_PLAN_HASH,
        repair_policy_version=_REPAIR_POLICY,
        audio_duration_seconds=120.0,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _recovery_fixture(
    tmp_path: Path,
    *,
    job_id: str = "recovery-job",
    run_id: str = "source-run",
    chunk_count: int = 2,
    committed_chunks: int = 2,
    segments_by_chunk: list[list[TranscriptSegment]] | None = None,
    repair_state: dict[str, Any] | None = None,
) -> tuple[RecoverySource, RecoveryExpectations, Path, dict[str, Any]]:
    source_root = tmp_path / "source"
    checkpoints = source_root / "checkpoints"
    manifest_store = ManifestStore(source_root / "manifest.json")
    chunks = [
        {
            "index": index,
            "start": float(index * 10),
            "duration": 10.0,
            "status": "pending",
            "segment_count": 0,
            "speech_windows_count": 0,
            "speech_duration": 0.0,
            "error": None,
            "stats": {},
            "checkpoint_sha256": None,
            "producer_execution_id": None,
            "committed_at_utc": None,
        }
        for index in range(chunk_count)
    ]
    state = dict(repair_state or {})
    manifest = manifest_store.create(
        input_file=tmp_path / "audio.wav",
        total_duration=120.0,
        runtime={},
        chunks=chunks,
        execution_plan={
            "plan_version": _PLAN_VERSION,
            "planner_version": "execution-planner-v3",
            "plan_hash": _PLAN_HASH,
            "input_fingerprint": _INPUT_FINGERPRINT,
        },
        prepared_audio_fingerprint=_PREPARED_FINGERPRINT,
        model_identity=_MODEL_IDENTITY,
        execution_id=run_id,
        job_id=job_id,
        segmentation_owner="external_vad",
        speech_window_plan_hash=_SPEECH_PLAN_HASH,
        chunk_plan_hash=_CHUNK_PLAN_HASH,
        repair_policy_version=_REPAIR_POLICY,
        repair_state=state,
    )

    all_segments = segments_by_chunk or [
        [
            TranscriptSegment(
                id=index,
                start=float(index * 10),
                end=float(index * 10 + 2),
                text=f"chunk {index}",
                speaker=f"SPEAKER_{index % 2:02d}",
            )
        ]
        for index in range(chunk_count)
    ]
    for index in range(chunk_count):
        checkpoint = checkpoint_path(checkpoints, index)
        digest = save_checkpoint(
            checkpoint,
            job_id=job_id,
            chunk_index=index,
            status="done",
            segments=all_segments[index],
            detected_language="en",
            language_probability=0.99,
            speech_windows_count=1,
            speech_duration=8.0,
            plan_version=_PLAN_VERSION,
            plan_hash=_PLAN_HASH,
            input_fingerprint=_INPUT_FINGERPRINT,
            prepared_audio_fingerprint=_PREPARED_FINGERPRINT,
            model_identity=_MODEL_IDENTITY,
            execution_id=run_id,
            segmentation_owner="external_vad",
            speech_window_plan_hash=_SPEECH_PLAN_HASH,
            chunk_plan_hash=_CHUNK_PLAN_HASH,
            repair_policy_version=_REPAIR_POLICY,
            repair_ledger_hash=str(state.get("ledger_hash", "")),
            repair_state_hash=str(state.get("state_hash", "")),
            repair_state=state,
        )
        if index < committed_chunks:
            manifest["chunks"][index].update(
                {
                    "status": "done",
                    "segment_count": len(all_segments[index]),
                    "speech_windows_count": 1,
                    "speech_duration": 8.0,
                    "checkpoint_sha256": digest,
                    "producer_execution_id": run_id,
                    "committed_at_utc": now_utc_iso(),
                }
            )
    manifest["repair_ledger_hash"] = str(state.get("ledger_hash", ""))
    manifest["repair_state_hash"] = str(state.get("state_hash", ""))
    manifest["repair_state"] = state
    manifest_store.save(manifest)
    interrupted_at = (datetime.now(UTC) + timedelta(seconds=1)).isoformat()
    return (
        RecoverySource(
            job_id=job_id,
            run_id=run_id,
            manifest_path=manifest_store.manifest_path,
            checkpoints_dir=checkpoints,
            interrupted_at_utc=interrupted_at,
            interrupted_status="failed",
            interruption_error_code="worker_lease_expired",
        ),
        _expectations(job_id),
        checkpoints,
        manifest,
    )


def test_expired_lease_atomically_creates_bounded_recovery_lineage(tmp_path: Path) -> None:
    upload = tmp_path / "long.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    created = repository.create(_queued_job("lineage-job", upload))
    claimed = repository.claim_next_queued(worker_id="worker-old", lease_seconds=30)
    assert claimed is not None and claimed.active_run_id is not None
    source_run_id = claimed.active_run_id
    expired_at = _expire_run(repository, source_run_id)

    sweep = repository.recover_stale_running(
        older_than_seconds=3600,
        max_recovery_attempts=2,
    )

    assert sweep.interrupted_runs == 1
    assert sweep.recovery_attempts_created == 1
    recovered = repository.get(created.id)
    assert recovered is not None
    assert recovered.status == "queued"
    assert recovered.active_run_id != source_run_id
    runs = repository.list_runs(created.id)
    assert [run.attempt_number for run in runs] == [2, 1]
    assert runs[0].resume_from_run_id == source_run_id
    assert runs[0].recovery_reason == "worker_lease_expired"
    assert runs[1].status == "failed"
    assert runs[1].error_code == "worker_lease_expired"
    assert runs[1].finished_at is not None
    assert datetime.fromisoformat(runs[1].finished_at) == expired_at
    repository.close()


def test_revoked_worker_cannot_heartbeat_progress_fail_or_complete_new_attempt(
    tmp_path: Path,
) -> None:
    upload = tmp_path / "long.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    store = ArtifactStore(tmp_path / "artifacts")
    repository.create(_queued_job("fenced-job", upload))
    claimed = repository.claim_next_queued(worker_id="worker-old", lease_seconds=30)
    assert claimed is not None and claimed.active_run_id is not None
    old_run_id = claimed.active_run_id
    _expire_run(repository, old_run_id)
    repository.recover_stale_running(older_than_seconds=3600, max_recovery_attempts=2)

    assert not repository.run_is_owned(
        claimed.id,
        old_run_id,
        worker_id="worker-old",
    )
    assert not repository.heartbeat_run(
        claimed.id,
        old_run_id,
        worker_id="worker-old",
        lease_seconds=60,
    )
    assert not repository.update_progress(
        claimed.id,
        old_run_id,
        worker_id="worker-old",
        stage="late",
        message="must not commit",
    )
    assert (
        repository.fail_run(
            claimed.id,
            old_run_id,
            worker_id="worker-old",
            error_code="LateFailure",
            error_message="must not replace recovery",
        )
        is None
    )

    result = store.save_json(
        claimed.id,
        kind="result",
        payload={"segments": []},
        filename="result.json",
        run_id=old_run_id,
    )
    with pytest.raises(RuntimeError, match="does not own"):
        repository.complete_run(
            claimed.id,
            old_run_id,
            worker_id="worker-old",
            result_record=result,
            export_records={},
            segment_count=0,
            profile="balanced",
            language="en",
            device="cpu",
            engine="standard",
            settings={},
            execution_time=1.0,
            chunks_processed=1,
        )
    current = repository.get(claimed.id)
    assert current is not None and current.status == "queued"
    assert current.active_run_id != old_run_id
    assert repository.list_artifacts(claimed.id) == []
    repository.close()


def test_cancellation_and_ordinary_failure_never_auto_recover(tmp_path: Path) -> None:
    upload = tmp_path / "audio.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")

    repository.create(_queued_job("cancelled-job", upload))
    cancelled = repository.claim_next_queued(worker_id="worker-a", lease_seconds=30)
    assert cancelled is not None and cancelled.active_run_id is not None
    repository.cancel_job(cancelled.id)
    _expire_run(repository, cancelled.active_run_id)
    cancelled_sweep = repository.recover_stale_running(
        older_than_seconds=3600,
        max_recovery_attempts=2,
    )
    assert cancelled_sweep.cancelled_runs == 1
    assert cancelled_sweep.recovery_attempts_created == 0
    assert repository.get(cancelled.id).status == "cancelled"  # type: ignore[union-attr]

    repository.create(_queued_job("asr-failure-job", upload))
    failed = repository.claim_next_queued(worker_id="worker-b", lease_seconds=30)
    assert failed is not None and failed.active_run_id is not None
    repository.fail_run(
        failed.id,
        failed.active_run_id,
        worker_id="worker-b",
        error_code="ASRError",
        error_message="model decode failed",
    )
    failure_sweep = repository.recover_stale_running(
        older_than_seconds=0,
        max_recovery_attempts=2,
    )
    assert failure_sweep.recovery_attempts_created == 0
    assert len(repository.list_runs(failed.id)) == 1
    repository.close()


def test_recovery_attempt_limit_prevents_infinite_retry_loop(tmp_path: Path) -> None:
    upload = tmp_path / "audio.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    repository.create(_queued_job("bounded-job", upload))

    first = repository.claim_next_queued(worker_id="worker-1", lease_seconds=30)
    assert first is not None and first.active_run_id is not None
    _expire_run(repository, first.active_run_id)
    first_sweep = repository.recover_stale_running(
        older_than_seconds=3600,
        max_recovery_attempts=1,
    )
    assert first_sweep.recovery_attempts_created == 1

    second = repository.claim_next_queued(worker_id="worker-2", lease_seconds=30)
    assert second is not None and second.active_run_id is not None
    _expire_run(repository, second.active_run_id)
    second_sweep = repository.recover_stale_running(
        older_than_seconds=3600,
        max_recovery_attempts=1,
    )
    assert second_sweep.recovery_attempts_created == 0
    assert second_sweep.exhausted_jobs == 1
    current = repository.get(first.id)
    assert current is not None and current.status == "failed"
    assert len(repository.list_runs(first.id)) == 2
    repository.close()


def test_valid_committed_prefix_reuses_segments_speakers_and_repair_state(
    tmp_path: Path,
) -> None:
    repair_state = {
        "state_hash": "state-identity",
        "ledger_hash": "ledger-identity",
        "completed_candidate_ids": ["candidate-1"],
        "budget": {
            "attempts_used": 1,
            "extra_audio_seconds_used": 2.5,
            "wall_seconds_used": 3.0,
        },
    }
    source, expectations, source_checkpoints, _manifest = _recovery_fixture(
        tmp_path,
        repair_state=repair_state,
    )
    target = tmp_path / "target" / "checkpoints"

    imported = import_recovery_prefix(
        source,
        target_checkpoints_dir=target,
        expectations=expectations,
    )

    assert imported.reused_chunks == 2
    assert imported.reused_audio_seconds == 20.0
    assert imported.lineage_run_ids == ("source-run",)
    assert [
        segment["text"]
        for chunk in imported.chunks
        for segment in chunk.checkpoint_payload["segments"]
    ] == ["chunk 0", "chunk 1"]
    assert [
        segment["speaker"]
        for chunk in imported.chunks
        for segment in chunk.checkpoint_payload["segments"]
    ] == ["SPEAKER_00", "SPEAKER_01"]
    assert imported.chunks[-1].checkpoint_payload["repair_state"] == repair_state
    for index in range(2):
        assert checkpoint_path(target, index).read_bytes() == checkpoint_path(
            source_checkpoints,
            index,
        ).read_bytes()


def test_resumed_execution_skips_reused_asr_and_matches_continuous_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, expectations, _source_checkpoints, _manifest = _recovery_fixture(
        tmp_path / "source-run",
        chunk_count=3,
        committed_chunks=2,
    )
    imported = import_recovery_prefix(
        source,
        target_checkpoints_dir=tmp_path / "imported-checkpoints",
        expectations=expectations,
    )
    recovered_segments = [
        segment_from_dict(dict(payload))
        for chunk in imported.chunks
        for payload in chunk.checkpoint_payload["segments"]
    ]

    class FakeSpeedState:
        def to_dict(self) -> dict[str, object]:
            return {}

    class FakeOrchestrator:
        calls: list[int] = []

        def __init__(self, **_kwargs: object) -> None:
            self.speed_state = FakeSpeedState()

        def transcribe_chunk(self, _chunk: object, **kwargs: object) -> SimpleNamespace:
            index = int(kwargs["chunk_index"])
            self.calls.append(index)
            return SimpleNamespace(
                segments=[
                    TranscriptSegment(
                        id=index,
                        start=float(index * 10),
                        end=float(index * 10 + 2),
                        text=f"chunk {index}",
                        speaker=f"SPEAKER_{index % 2:02d}",
                    )
                ],
                detected_language="en",
                language_probability=0.99,
                stats={"inference_seconds": 0.1},
            )

    class FakeRepairReport:
        def to_dict(self) -> dict[str, object]:
            return {
                "extra_decode_attempts": 0,
                "accepted_repairs": 0,
                "budget_exhausted": 0,
                "policy_version": _REPAIR_POLICY,
                "ledger_hash": "",
            }

    class FakeCoordinator:
        policy_version = _REPAIR_POLICY

        def checkpoint_chunk(self, _chunk_id: str) -> None:
            return

        def state_dict(self) -> dict[str, object]:
            return {"ledger_hash": "", "state_hash": ""}

        def build_report(self) -> FakeRepairReport:
            return FakeRepairReport()

    class FakeTranscriber:
        def __init__(self, execution_id: str) -> None:
            self.engine = object()
            self.runtime = SimpleNamespace(language="auto")
            self.config = SimpleNamespace()
            self.logger = logging.getLogger(f"test.recovery.executor.{execution_id}")
            self.initial_prompt = None
            self.job_id = expectations.job_id
            self.execution_id = execution_id
            self.execution_plan = SimpleNamespace(
                plan_version=expectations.plan_version,
                plan_hash=expectations.plan_hash,
                input_fingerprint=expectations.input_fingerprint,
                segmentation=SimpleNamespace(in_memory_chunks_enabled=False),
                model=SimpleNamespace(selected_profile="balanced"),
                preparation=SimpleNamespace(target_sample_rate=16_000),
                repair=SimpleNamespace(micro_rescue_enabled=False),
            )
            self.evaluation_controls = SimpleNamespace(
                boundary_reconciliation_enabled=False
            )

        def _ensure_runtime_ready(self) -> None:
            return

        def _emit_event(self, _stage: str, _message: str) -> None:
            return

        def _check_active(self, _boundary: str) -> None:
            return

        def _check_ownership(self, _boundary: str) -> None:
            return

        def _postprocess_segments(
            self,
            segments: list[TranscriptSegment],
            **_kwargs: object,
        ) -> list[TranscriptSegment]:
            return list(segments)

        def _deduplicate_segments(
            self,
            segments: list[TranscriptSegment],
        ) -> list[TranscriptSegment]:
            return sorted(segments, key=lambda item: (item.start, item.end, item.id))

        def _build_partial_result(self, *_args: object, **_kwargs: object) -> object:
            return object()

    monkeypatch.setattr(
        "app.pipeline.stages.transcription.ASROrchestrator",
        FakeOrchestrator,
    )
    monkeypatch.setattr(
        "app.pipeline.stages.transcription.extract_audio_chunk",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "app.pipeline.stages.transcription.export_txt",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "app.pipeline.stages.transcription.export_txt_with_timestamps",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "app.pipeline.stages.transcription.validate_repair_report",
        lambda _report: None,
    )

    chunk_plan = build_chunk_plan(
        30.0,
        10,
        0,
        owner=SegmentationOwner.FIXED_CHUNKS,
    )
    speech_plan = SpeechWindowPlan(
        enabled=False,
        sample_rate=16_000,
        total_duration_seconds=30.0,
    )

    def execute(
        *,
        execution_id: str,
        start_idx: int,
        initial_segments: list[TranscriptSegment],
        initial_speech_duration: float,
    ):
        run_root = tmp_path / execution_id
        paths = SimpleNamespace(
            checkpoints_dir=run_root / "checkpoints",
            partial_txt_path=run_root / "partial.txt",
            partial_txt_timestamps_path=run_root / "partial_timestamps.txt",
        )
        manifest = {
            "chunks": [
                {
                    "index": chunk.index,
                    "status": "done" if chunk.index < start_idx else "pending",
                }
                for chunk in chunk_plan
            ]
        }
        store = ManifestStore(run_root / "manifest.json")
        store.save(manifest)
        segmentation_report = SegmentationReport.build(
            planned_owner=SegmentationOwner.FIXED_CHUNKS,
            effective_owner=SegmentationOwner.FIXED_CHUNKS,
            audio_duration_seconds=30.0,
            speech_plan=speech_plan,
            chunks=chunk_plan,
            padding_seconds=0.0,
            configured_overlap_seconds=0.0,
            speech_window_plan_hash=expectations.speech_window_plan_hash,
            chunk_plan_hash=expectations.chunk_plan_hash,
            fallback_used=False,
            fallback_reason=None,
        )
        return TranscriptionRepairExecutor(FakeTranscriber(execution_id)).run(
            input_file=tmp_path / "audio.wav",
            source_audio=tmp_path / "audio.wav",
            original_duration=30.0,
            transcription_duration=30.0,
            chunk_plan=chunk_plan,
            speech_plan=speech_plan,
            segmentation_report=segmentation_report,
            paths=paths,
            temp_root=run_root / "temp",
            store=store,
            manifest=manifest,
            start_idx=start_idx,
            initial_segments=initial_segments,
            initial_language="en" if initial_segments else None,
            initial_language_probability=0.99 if initial_segments else None,
            initial_speech_windows_total=0,
            initial_speech_duration_total=initial_speech_duration,
            initial_asr_inference_seconds_total=0.0,
            initial_chunk_telemetry=[],
            prepared_audio_fingerprint=expectations.prepared_audio_fingerprint,
            model_identity=expectations.model_identity,
            effective_owner=SegmentationOwner.FIXED_CHUNKS,
            speech_window_plan_hash=expectations.speech_window_plan_hash,
            chunk_plan_hash=expectations.chunk_plan_hash,
            audio_quality=None,
            audio_preparation=None,
            repair_coordinator=FakeCoordinator(),  # type: ignore[arg-type]
        )

    FakeOrchestrator.calls = []
    continuous = execute(
        execution_id="continuous-run",
        start_idx=0,
        initial_segments=[],
        initial_speech_duration=0.0,
    )
    assert FakeOrchestrator.calls == [0, 1, 2]

    FakeOrchestrator.calls = []
    resumed = execute(
        execution_id="recovery-run",
        start_idx=imported.reused_chunks,
        initial_segments=recovered_segments,
        initial_speech_duration=sum(
            float(chunk.checkpoint_payload["speech_duration"])
            for chunk in imported.chunks
        ),
    )

    assert FakeOrchestrator.calls == [2]
    assert [segment.to_dict() for segment in resumed.repaired_segments] == [
        segment.to_dict() for segment in continuous.repaired_segments
    ]
    assert [segment.start for segment in resumed.repaired_segments] == sorted(
        segment.start for segment in resumed.repaired_segments
    )
    assert len(
        {
            (segment.start, segment.end, segment.text, segment.speaker)
            for segment in resumed.repaired_segments
        }
    ) == len(resumed.repaired_segments)


def test_uncommitted_checkpoint_is_recomputed_instead_of_reused(tmp_path: Path) -> None:
    source, expectations, _checkpoints, _manifest = _recovery_fixture(
        tmp_path,
        chunk_count=2,
        committed_chunks=1,
    )
    imported = import_recovery_prefix(
        source,
        target_checkpoints_dir=tmp_path / "target",
        expectations=expectations,
    )
    assert imported.reused_chunks == 1
    assert not checkpoint_path(tmp_path / "target", 1).exists()


def test_corrupt_or_post_fence_checkpoint_is_rejected(tmp_path: Path) -> None:
    source, expectations, checkpoints, manifest = _recovery_fixture(tmp_path)
    checkpoint_path(checkpoints, 0).write_text("corrupt", encoding="utf-8")
    with pytest.raises(RecoveryRejectedError) as corrupt:
        import_recovery_prefix(
            source,
            target_checkpoints_dir=tmp_path / "corrupt-target",
            expectations=expectations,
        )
    assert corrupt.value.reason == "source_checkpoint_digest_mismatch"

    source, expectations, _checkpoints, manifest = _recovery_fixture(tmp_path / "post-fence")
    manifest["chunks"][0]["committed_at_utc"] = (
        datetime.fromisoformat(source.interrupted_at_utc) + timedelta(seconds=1)
    ).isoformat()
    write_json(source.manifest_path, manifest)
    with pytest.raises(RecoveryRejectedError) as late:
        import_recovery_prefix(
            source,
            target_checkpoints_dir=tmp_path / "late-target",
            expectations=expectations,
        )
    assert late.value.reason == "source_checkpoint_committed_after_fence"


def test_manifest_written_after_lease_fence_is_never_reused(tmp_path: Path) -> None:
    source, expectations, _checkpoints, manifest = _recovery_fixture(tmp_path)
    interrupted_at = datetime.now(UTC) - timedelta(seconds=1)
    for entry in manifest["chunks"]:
        if entry["status"] == "done":
            entry["committed_at_utc"] = (interrupted_at - timedelta(seconds=1)).isoformat()
    write_json(source.manifest_path, manifest)
    source = replace(source, interrupted_at_utc=interrupted_at.isoformat())

    with pytest.raises(RecoveryRejectedError) as raised:
        import_recovery_prefix(
            source,
            target_checkpoints_dir=tmp_path / "target",
            expectations=expectations,
        )

    assert raised.value.reason == "source_manifest_modified_after_fence"


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("input_fingerprint", "f" * 64, "source_input_mismatch"),
        ("prepared_audio_fingerprint", "f" * 64, "source_prepared_audio_mismatch"),
        ("model_identity", "another-model@revision", "source_model_mismatch"),
        ("plan_hash", "f" * 64, "source_plan_mismatch"),
        ("chunk_plan_hash", "f" * 64, "source_chunk_plan_mismatch"),
    ],
)
def test_manifest_identity_mismatch_forces_clean_start(
    tmp_path: Path,
    field: str,
    value: str,
    reason: str,
) -> None:
    source, expectations, _checkpoints, manifest = _recovery_fixture(tmp_path)
    manifest[field] = value
    write_json(source.manifest_path, manifest)
    with pytest.raises(RecoveryRejectedError) as raised:
        import_recovery_prefix(
            source,
            target_checkpoints_dir=tmp_path / "target",
            expectations=expectations,
        )
    assert raised.value.reason == reason


def test_checkpoint_identity_and_cross_chunk_timeline_are_verified(tmp_path: Path) -> None:
    source, expectations, checkpoints, manifest = _recovery_fixture(tmp_path / "identity")
    checkpoint = checkpoint_path(checkpoints, 1)
    payload = read_json(checkpoint)
    payload["model_identity"] = "tampered-model"
    write_json(checkpoint, payload)
    manifest["chunks"][1]["checkpoint_sha256"] = _sha256(checkpoint)
    write_json(source.manifest_path, manifest)
    with pytest.raises(RecoveryRejectedError) as identity:
        import_recovery_prefix(
            source,
            target_checkpoints_dir=tmp_path / "identity-target",
            expectations=expectations,
        )
    assert identity.value.reason == "source_checkpoint_identity_mismatch"

    duplicate = TranscriptSegment(id=2, start=0.0, end=2.0, text="chunk 0", speaker="SPEAKER_00")
    source, expectations, _checkpoints, _manifest = _recovery_fixture(
        tmp_path / "timeline",
        segments_by_chunk=[
            [TranscriptSegment(id=0, start=0.0, end=2.0, text="chunk 0", speaker="SPEAKER_00")],
            [duplicate],
        ],
    )
    with pytest.raises(RecoveryRejectedError) as timeline:
        import_recovery_prefix(
            source,
            target_checkpoints_dir=tmp_path / "timeline-target",
            expectations=expectations,
        )
    assert timeline.value.reason in {
        "source_checkpoint_timeline_invalid",
        "source_checkpoint_duplicate_segment",
    }


def test_only_fenced_worker_interruptions_are_accepted_as_recovery_sources(
    tmp_path: Path,
) -> None:
    source, expectations, _checkpoints, _manifest = _recovery_fixture(tmp_path)
    controlled_shutdown = replace(
        source,
        interruption_error_code="worker_shutdown",
    )
    imported = import_recovery_prefix(
        controlled_shutdown,
        target_checkpoints_dir=tmp_path / "shutdown-target",
        expectations=expectations,
    )
    assert imported.reused_chunks == 2

    source = replace(
        source,
        interruption_error_code="ASRError",
    )
    with pytest.raises(RecoveryRejectedError) as raised:
        import_recovery_prefix(
            source,
            target_checkpoints_dir=tmp_path / "target",
            expectations=expectations,
        )
    assert raised.value.reason == "source_interruption_not_recoverable"


def test_heartbeat_sets_local_fence_when_renewal_is_rejected() -> None:
    rejected = threading.Event()

    class RejectingRepository:
        def heartbeat_run(self, *_args: object, **_kwargs: object) -> bool:
            rejected.set()
            return False

    heartbeat = _RunHeartbeat(
        repository=RejectingRepository(),  # type: ignore[arg-type]
        job_id="heartbeat-job",
        run_id="heartbeat-run",
        worker_id="worker-a",
        lease_seconds=30,
        interval_seconds=1.0,
        logger=logging.getLogger("test.heartbeat.fence"),
    )
    heartbeat.interval_seconds = 0.01
    with heartbeat:
        assert rejected.wait(timeout=1.0)
        assert heartbeat._ownership_lost.wait(timeout=1.0)
    assert heartbeat.ownership_lost


def test_restarted_worker_claims_recovery_in_separate_run_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    upload = tmp_path / "long.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(config.job_db_path)
    store = ArtifactStore.from_database_path(config.job_db_path)
    repository.create(_queued_job("restart-job", upload))
    interrupted = repository.claim_next_queued(worker_id="dead-worker", lease_seconds=30)
    assert interrupted is not None and interrupted.active_run_id is not None
    source_run_id = interrupted.active_run_id
    source_workspace = store.run_directory(interrupted.id, source_run_id) / "workspace"
    source_workspace.mkdir(parents=True, exist_ok=True)
    _expire_run(repository, source_run_id)
    exported = tmp_path / "finished.txt"
    exported.write_text("resumed transcript", encoding="utf-8")
    captured: dict[str, Any] = {}

    class FakeResult:
        pipeline_telemetry = None
        profile_name = "balanced"
        detected_language = "en"
        device = "cpu"
        settings = {"engine": "standard"}

        def to_dict(self) -> dict[str, object]:
            return {
                "segments": [
                    {"id": 0, "start": 0.0, "end": 1.0, "text": "resumed transcript"}
                ]
            }

    class FakeTranscriber:
        def __init__(
            self,
            job_config: AppConfig,
            _logger: object,
            **kwargs: object,
        ) -> None:
            captured["config"] = job_config
            captured.update(kwargs)

        def transcribe_file(self, _input_path: Path):
            callback = captured.get("recovery_callback")
            assert callable(callback)
            callback(
                RecoveryReport(
                    source_run_id=source_run_id,
                    reused_chunks=0,
                    reused_audio_seconds=0.0,
                    resumed_from_chunk=None,
                    fresh_start_reason="source_manifest_missing",
                )
            )
            return FakeResult(), {"txt": exported}

    monkeypatch.setattr(worker_module, "LocalTranscriber", FakeTranscriber)
    worker = LocalTranscriptionWorker(
        base_config=config,
        repository=repository,
        artifact_store=store,
        worker_config=WorkerConfig(
            worker_id="restart-worker",
            once=True,
            stale_scan_interval_seconds=0.01,
            auto_recovery_enabled=True,
            max_recovery_attempts=2,
        ),
    )

    assert worker.run_once()
    completed = repository.get(interrupted.id)
    assert completed is not None and completed.status == "completed"
    assert completed.active_run_id != source_run_id
    runs = repository.list_runs(interrupted.id)
    assert runs[0].resume_from_run_id == source_run_id
    assert runs[0].fresh_start_reason == "source_manifest_missing"
    assert runs[1].status == "failed"
    assert captured["recovery_source"].run_id == source_run_id
    recovery_config = captured["config"]
    assert isinstance(recovery_config, AppConfig)
    assert recovery_config.output_dir != source_workspace
    assert completed.active_run_id in recovery_config.output_dir.parts
    assert recovery_config.resume is config.resume
    repository.close()


def test_recovery_evidence_is_exposed_by_run_history_api(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = tmp_path / "audio.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(config.job_db_path)
    repository.create(_queued_job("api-recovery-job", upload))
    first = repository.claim_next_queued(worker_id="worker-old", lease_seconds=30)
    assert first is not None and first.active_run_id is not None
    _expire_run(repository, first.active_run_id)
    repository.recover_stale_running(older_than_seconds=3600, max_recovery_attempts=2)
    second = repository.claim_next_queued(worker_id="worker-new", lease_seconds=60)
    assert second is not None and second.active_run_id is not None
    assert repository.record_recovery_outcome(
        second.id,
        second.active_run_id,
        worker_id="worker-new",
        reused_chunks=17,
        reused_audio_seconds=2294.0,
        resumed_from_chunk=18,
        fresh_start_reason=None,
    )
    repository.close()

    app = create_app(config, embedded_worker=False)
    with TestClient(app) as client:
        response = client.get(f"/api/jobs/{second.id}/runs")
    assert response.status_code == 200
    active = response.json()["runs"][0]
    assert active["resume_from_run_id"] == first.active_run_id
    assert active["recovery_reason"] == "worker_lease_expired"
    assert active["reused_chunks"] == 17
    assert active["reused_audio_seconds"] == 2294.0
    assert active["resumed_from_chunk"] == 18


def test_worker_recovery_migration_upgrade_and_downgrade_preserve_runs(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "jobs.sqlite3"
    upload = tmp_path / "audio.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(db_path)
    created = repository.create(_queued_job("migration-job", upload))
    run_id = created.active_run_id
    repository.close()

    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    config.attributes["use_job_db_path_env"] = False

    command.downgrade(config, "0002_execution_plans")
    connection = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(job_runs)")}
        assert "resume_from_run_id" not in columns
        assert connection.execute(
            "SELECT COUNT(*) FROM job_runs WHERE id = ?",
            (run_id,),
        ).fetchone()[0] == 1
    finally:
        connection.close()

    command.upgrade(config, "head")
    restored = SQLiteJobRepository(db_path)
    try:
        runs = restored.list_runs(created.id)
        assert len(runs) == 1
        assert runs[0].id == run_id
        assert runs[0].resume_from_run_id is None
        assert runs[0].reused_chunks == 0
        assert runs[0].reused_audio_seconds == 0.0
    finally:
        restored.close()


def test_recovery_configuration_rejects_unbounded_values(tmp_path: Path) -> None:
    config = _config(tmp_path)
    replace(config, worker_max_recovery_attempts=0).validate()
    with pytest.raises(ValueError, match="WORKER_MAX_RECOVERY_ATTEMPTS"):
        replace(config, worker_max_recovery_attempts=-1).validate()
    with pytest.raises(ValueError, match="WORKER_MAX_RECOVERY_ATTEMPTS"):
        replace(config, worker_max_recovery_attempts=11).validate()
