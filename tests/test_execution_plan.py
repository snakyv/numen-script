from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
from sqlalchemy import text

from app.core.config import AppConfig
from app.core.models import AudioQualityReport, HardwareResources, TranscriptSegment
from app.planning import (
    ExecutionPlanIntegrityError,
    ExecutionPlanner,
    ExecutionPlanValidationError,
    execution_plan_from_dict,
    execution_plan_to_dict,
    validate_execution_plan,
)
from app.storage.artifact_store import ArtifactStore, ArtifactStoreError
from app.storage.checkpoints import load_checkpoint, save_checkpoint
from app.storage.repository import SQLiteJobRepository, WebJob, utc_now


def _config(tmp_path: Path, *, profile: str = "auto") -> AppConfig:
    return replace(
        AppConfig.from_env(),
        profile=profile,
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "db" / "jobs.sqlite3",
        explicit_overrides=(),
    )


def _audio(duration: float = 120.0, *, risk: str = "low") -> AudioQualityReport:
    return AudioQualityReport(
        duration_seconds=duration,
        mean_volume_db=-20.0,
        peak_volume_db=-2.0,
        sample_rate=16_000,
        channels=1,
        codec_name="pcm_s16le",
        format_name="wav",
        bit_rate=256_000,
        estimated_snr_db=18.0,
        speech_ratio=0.7,
        silence_ratio=0.3,
        clipping_risk=False,
        low_volume_risk=False,
        risk_level=risk,
        recommendations=["No critical audio problems detected."],
    )


def _hardware(*, cuda: bool = False) -> HardwareResources:
    return HardwareResources(
        cuda_available=cuda,
        cuda_device_count=1 if cuda else 0,
        cpu_count=8,
        available_ram_bytes=8 * 1024**3,
        supported_compute_types={
            "cpu": ["float32", "int8"],
            **({"cuda": ["float16", "int8_float16"]} if cuda else {}),
        },
        cuda_name="Test GPU" if cuda else None,
        cuda_vram_total_mb=8192 if cuda else None,
        cuda_vram_free_mb=7168 if cuda else None,
    )


def _resolve(tmp_path: Path, *, profile: str = "auto", duration: float = 120.0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    input_path = tmp_path / "sample.wav"
    input_path.write_bytes(b"deterministic-audio")
    return ExecutionPlanner().resolve(
        input_path=input_path,
        config=_config(tmp_path, profile=profile),
        audio_quality=_audio(duration),
        hardware_resources=_hardware(),
        initial_prompt="Numen project vocabulary",
    )


def test_execution_plan_is_deterministic_immutable_and_hash_verified(tmp_path: Path) -> None:
    first = _resolve(tmp_path)
    second = _resolve(tmp_path)

    assert first.plan == second.plan
    assert first.plan.plan_hash == second.plan.plan_hash
    assert len(first.plan.plan_hash) == 64
    assert first.plan.audio_facts.peak_to_mean_db == 18.0
    assert first.plan.segmentation.owner.value == "external_vad"
    assert first.plan.segmentation.external_vad_enabled is True
    assert first.plan.segmentation.internal_asr_vad_enabled is False
    assert not any("double_vad" in warning for warning in first.plan.warnings)

    readonly_field = "device"
    with pytest.raises(FrozenInstanceError):
        setattr(first.plan.model, readonly_field, "cuda")

    payload = execution_plan_to_dict(first.plan)
    restored = execution_plan_from_dict(payload)
    assert restored == first.plan

    payload["decoding"]["beam_size"] = 99
    with pytest.raises(ExecutionPlanIntegrityError):
        execution_plan_from_dict(payload)


def test_execution_planner_preserves_current_profile_routing(tmp_path: Path) -> None:
    short = _resolve(tmp_path / "short", duration=120.0)
    assert short.plan.model.selected_profile == "realtime_quality"
    assert short.plan.decoding.beam_size == 1

    long_dir = tmp_path / "long"
    long_dir.mkdir()
    long = _resolve(long_dir, duration=7200.0)
    assert long.plan.model.selected_profile == "long_cpu"
    assert long.plan.segmentation.target_chunk_seconds == 1200

    explicit_dir = tmp_path / "explicit"
    explicit_dir.mkdir()
    explicit = _resolve(explicit_dir, profile="balanced", duration=120.0)
    assert explicit.plan.model.requested_profile == "balanced"
    assert explicit.plan.model.selected_profile == "balanced"
    assert explicit.adaptive_strategy is None


def test_execution_plan_validation_rejects_impossible_cuda_plan(tmp_path: Path) -> None:
    planning = _resolve(tmp_path)
    invalid = replace(
        planning.plan,
        model=replace(planning.plan.model, device="cuda", compute_type="float16"),
    )
    with pytest.raises(ExecutionPlanValidationError, match="CUDA"):
        validate_execution_plan(invalid)


def test_execution_plan_is_persisted_per_run_without_overwrite(tmp_path: Path) -> None:
    upload = tmp_path / "sample.wav"
    upload.write_bytes(b"deterministic-audio")
    repository = SQLiteJobRepository(tmp_path / "db" / "jobs.sqlite3")
    store = ArtifactStore.from_database_path(repository.db_path)
    now = utc_now()
    repository.create(
        WebJob(
            id="plan-job",
            status="queued",
            original_filename=upload.name,
            uploaded_path=str(upload),
            created_at=now,
            updated_at=now,
        )
    )

    first_job = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert first_job is not None and first_job.active_run_id is not None
    first_plan = (
        ExecutionPlanner()
        .resolve(
            input_path=upload,
            config=_config(tmp_path),
            audio_quality=_audio(),
            hardware_resources=_hardware(),
            initial_prompt=None,
        )
        .plan
    )
    first_record = store.save_json(
        first_job.id,
        kind="execution_plan",
        payload=execution_plan_to_dict(first_plan),
        filename="execution_plan.json",
        run_id=first_job.active_run_id,
    )
    first_artifact = repository.attach_execution_plan(
        first_job.id,
        first_job.active_run_id,
        worker_id="worker-a",
        record=first_record,
        plan_version=first_plan.plan_version,
        planner_version=first_plan.planner_version,
        plan_hash=first_plan.plan_hash,
        input_fingerprint=first_plan.input_fingerprint,
    )
    first_run = repository.list_runs(first_job.id)[0]
    assert first_run.plan_hash == first_plan.plan_hash
    assert first_run.execution_plan_artifact_id == first_artifact.id
    assert store.load_json(first_job.id, first_record)["plan_hash"] == first_plan.plan_hash

    repository.fail_run(
        first_job.id,
        first_job.active_run_id,
        worker_id="worker-a",
        error_code="retry",
        error_message="retry",
    )
    retried = repository.retry_job(first_job.id)
    assert retried is not None and retried.active_run_id is not None
    second_job = repository.claim_next_queued(worker_id="worker-b", lease_seconds=60)
    assert second_job is not None and second_job.active_run_id == retried.active_run_id
    second_record = store.save_json(
        second_job.id,
        kind="execution_plan",
        payload=execution_plan_to_dict(first_plan),
        filename="execution_plan.json",
        run_id=second_job.active_run_id,
    )
    repository.attach_execution_plan(
        second_job.id,
        second_job.active_run_id,
        worker_id="worker-b",
        record=second_record,
        plan_version=first_plan.plan_version,
        planner_version=first_plan.planner_version,
        plan_hash=first_plan.plan_hash,
        input_fingerprint=first_plan.input_fingerprint,
    )

    assert first_record.relative_path != second_record.relative_path
    assert store.resolve(first_job.id, first_record).is_file()
    assert store.resolve(second_job.id, second_record).is_file()
    assert len(repository.list_artifacts(first_job.id, first_job.active_run_id)) == 1
    assert len(repository.list_artifacts(second_job.id, second_job.active_run_id)) == 1
    repository.close()


def test_execution_plan_artifact_is_immutable_within_a_run(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    first = store.save_json(
        "immutable-job",
        kind="execution_plan",
        payload={"plan_hash": "a" * 64},
        filename="execution_plan.json",
        run_id="run-one",
        overwrite=False,
    )
    repeated = store.save_json(
        "immutable-job",
        kind="execution_plan",
        payload={"plan_hash": "a" * 64},
        filename="execution_plan.json",
        run_id="run-one",
        overwrite=False,
    )
    assert repeated.sha256 == first.sha256

    with pytest.raises(ArtifactStoreError, match="different content"):
        store.save_json(
            "immutable-job",
            kind="execution_plan",
            payload={"plan_hash": "b" * 64},
            filename="execution_plan.json",
            run_id="run-one",
            overwrite=False,
        )
    assert store.load_json("immutable-job", first)["plan_hash"] == "a" * 64


def test_checkpoint_rejects_different_plan_or_input(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    save_checkpoint(
        checkpoint,
        job_id="checkpoint-job",
        chunk_index=0,
        status="done",
        segments=[TranscriptSegment(id=1, start=0.0, end=1.0, text="hello")],
        detected_language="en",
        language_probability=0.9,
        speech_windows_count=1,
        speech_duration=1.0,
        plan_version="1",
        plan_hash="a" * 64,
        input_fingerprint="b" * 64,
        prepared_audio_fingerprint="d" * 64,
        model_identity="small:cpu:int8:standard",
        execution_id="run-1",
        segmentation_owner="external_vad",
        speech_window_plan_hash="e" * 64,
        chunk_plan_hash="f" * 64,
    )

    loaded = load_checkpoint(
        checkpoint,
        expected_plan_version="1",
        expected_plan_hash="a" * 64,
        expected_input_fingerprint="b" * 64,
        expected_prepared_audio_fingerprint="d" * 64,
        expected_model_identity="small:cpu:int8:standard",
        expected_execution_id="run-1",
        expected_segmentation_owner="external_vad",
        expected_speech_window_plan_hash="e" * 64,
        expected_chunk_plan_hash="f" * 64,
    )
    assert loaded["version"] == 7

    with pytest.raises(RuntimeError, match="plan hash"):
        load_checkpoint(checkpoint, expected_plan_hash="c" * 64)
    with pytest.raises(RuntimeError, match="fingerprint"):
        load_checkpoint(checkpoint, expected_input_fingerprint="c" * 64)
    with pytest.raises(RuntimeError, match="prepared-audio"):
        load_checkpoint(checkpoint, expected_prepared_audio_fingerprint="c" * 64)
    with pytest.raises(RuntimeError, match="model identity"):
        load_checkpoint(checkpoint, expected_model_identity="large:cuda:float16:batched")
    with pytest.raises(RuntimeError, match="another execution"):
        load_checkpoint(checkpoint, expected_execution_id="run-2")
    with pytest.raises(RuntimeError, match="segmentation owner"):
        load_checkpoint(checkpoint, expected_segmentation_owner="internal_asr_vad")
    with pytest.raises(RuntimeError, match="speech-window plan"):
        load_checkpoint(checkpoint, expected_speech_window_plan_hash="0" * 64)
    with pytest.raises(RuntimeError, match="chunk plan"):
        load_checkpoint(checkpoint, expected_chunk_plan_hash="0" * 64)


def test_database_head_contains_execution_plan_columns(tmp_path: Path) -> None:
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    try:
        with repository.engine.connect() as connection:
            revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            columns = {row[1] for row in connection.execute(text("PRAGMA table_info(job_runs)")).all()}
        assert revision == "0005_transcript_workspace"
        assert {
            "plan_version",
            "planner_version",
            "plan_hash",
            "input_fingerprint",
            "execution_plan_artifact_id",
        } <= columns
    finally:
        repository.close()


def test_worker_persists_plan_before_completing_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.worker import local_worker as worker_module

    config = _config(tmp_path, profile="balanced")
    upload = config.temp_dir / "web_uploads" / "worker-plan-job" / "sample.wav"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"deterministic-audio")
    repository = SQLiteJobRepository(config.job_db_path)
    store = ArtifactStore.from_database_path(config.job_db_path)
    now = utc_now()
    repository.create(
        WebJob(
            id="worker-plan-job",
            status="queued",
            original_filename=upload.name,
            uploaded_path=str(upload),
            created_at=now,
            updated_at=now,
            profile="balanced",
        )
    )
    exported = tmp_path / "transcript.txt"
    exported.write_text("hello", encoding="utf-8")

    class FakeTelemetry:
        processing_seconds = 1.0
        chunk_count = 1

    class FakeResult:
        pipeline_telemetry = FakeTelemetry()
        profile_name = "balanced"
        detected_language = "en"
        device = "cpu"
        settings = {
            "engine": "standard",
            "segmentation_report": {
                "effective_owner": "external_vad",
                "internal_vad_calls": 0,
            },
            "repair_report": {
                "policy_version": "repair-policy-v1",
                "ledger_hash": "f" * 64,
                "extra_decode_attempts": 0,
            },
        }

        def to_dict(self) -> dict[str, object]:
            return {"segments": [{"id": 1, "text": "hello"}]}

    class FakeTranscriber:
        def __init__(
            self,
            job_config: AppConfig,
            _logger: object,
            *,
            event_callback: object = None,
            plan_callback: object = None,
            execution_id: str | None = None,
        ) -> None:
            self.job_config = job_config
            self.plan_callback = plan_callback
            self.execution_id = execution_id

        def transcribe_file(self, input_path: Path):
            plan = (
                ExecutionPlanner()
                .resolve(
                    input_path=input_path,
                    config=self.job_config,
                    audio_quality=_audio(),
                    hardware_resources=_hardware(),
                    initial_prompt=None,
                )
                .plan
            )
            assert callable(self.plan_callback)
            self.plan_callback(plan)
            return FakeResult(), {"txt": exported}

    monkeypatch.setattr(worker_module, "LocalTranscriber", FakeTranscriber)
    worker = worker_module.LocalTranscriptionWorker(
        base_config=config,
        repository=repository,
        artifact_store=store,
        worker_config=worker_module.WorkerConfig(worker_id="plan-worker", once=True),
    )
    assert worker.run_once() is True

    completed = repository.get("worker-plan-job")
    assert completed is not None and completed.status == "completed"
    run = repository.list_runs(completed.id)[0]
    assert run.plan_version == "7"
    assert run.planner_version == "execution-planner-v7"
    assert run.plan_hash is not None
    assert run.input_fingerprint is not None
    assert run.execution_plan_artifact_id is not None
    plan_artifacts = [
        item for item in repository.list_artifacts(completed.id) if item.kind == "execution_plan"
    ]
    assert len(plan_artifacts) == 1
    segmentation_artifacts = [
        item for item in repository.list_artifacts(completed.id) if item.kind == "segmentation_report"
    ]
    assert len(segmentation_artifacts) == 1
    repair_artifacts = [
        item for item in repository.list_artifacts(completed.id) if item.kind == "repair_report"
    ]
    assert len(repair_artifacts) == 1
    stored_report = store.load_json(completed.id, segmentation_artifacts[0].relative_path)
    assert stored_report["internal_vad_calls"] == 0
    stored_repair_report = store.load_json(completed.id, repair_artifacts[0].relative_path)
    assert stored_repair_report["policy_version"] == "repair-policy-v1"
    stored_plan = store.load_json(completed.id, plan_artifacts[0].relative_path)
    assert stored_plan["plan_hash"] == run.plan_hash
    repository.close()


def test_execution_plan_captures_runtime_controls_independently_from_mutable_config(tmp_path: Path) -> None:
    planning = _resolve(tmp_path, profile="realtime_quality")
    plan = planning.plan

    assert plan.segmentation.compact_chunking_enabled == planning.effective_config.realtime_compact_chunking
    assert plan.segmentation.in_memory_chunks_enabled == planning.effective_config.realtime_in_memory_chunks
    assert plan.decoding.dynamic_language_policy == planning.effective_config.dynamic_language_policy
    assert plan.repair.primary_beam_size == planning.effective_config.realtime_primary_beam_size
    assert plan.repair.escalation_beam_size == planning.effective_config.realtime_escalation_beam_size
    assert plan.repair.micro_rescue_enabled == planning.effective_config.realtime_micro_rescue
    assert (
        plan.repair.confidence_retry_padding_seconds
        == planning.effective_config.confidence_retry_padding_seconds
    )

    original_plan_hash = plan.plan_hash
    planning.effective_config.realtime_primary_beam_size = 99
    planning.effective_config.realtime_compact_chunking = not plan.segmentation.compact_chunking_enabled

    assert plan.repair.primary_beam_size != 99
    assert plan.plan_hash == original_plan_hash
    assert execution_plan_from_dict(execution_plan_to_dict(plan)) == plan


def test_migration_from_stage2_head_preserves_existing_run(tmp_path: Path) -> None:
    import sqlite3

    from alembic import command
    from alembic.config import Config

    db_path = tmp_path / "stage2.sqlite3"
    project_root = Path(__file__).resolve().parents[1]
    config = Config(str(project_root / "alembic.ini"))
    config.set_main_option("script_location", str(project_root / "migrations"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    config.attributes["use_job_db_path_env"] = False
    command.upgrade(config, "0001_durable_jobs")

    timestamp = "2026-07-10 12:00:00"
    connection = sqlite3.connect(db_path)
    try:
        connection.execute(
            """
            INSERT INTO jobs (
                id, status, created_at, updated_at, file_path, params,
                original_filename, profile, language, device, engine,
                progress_message, result, files, settings, active_run_id,
                final_result_artifact_id, segment_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "existing-job",
                "failed",
                timestamp,
                timestamp,
                str(tmp_path / "sample.wav"),
                "{}",
                "sample.wav",
                "balanced",
                "auto",
                "cpu",
                "standard",
                "Failed",
                None,
                "{}",
                "{}",
                "existing-run",
                None,
                0,
            ),
        )
        connection.execute(
            """
            INSERT INTO job_runs (
                id, job_id, attempt_number, status, worker_id, created_at,
                claimed_at, started_at, finished_at, heartbeat_at,
                lease_expires_at, progress_stage, progress_percent,
                progress_message, error_code, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "existing-run",
                "existing-job",
                1,
                "failed",
                "worker-a",
                timestamp,
                timestamp,
                timestamp,
                timestamp,
                timestamp,
                timestamp,
                "failed",
                100,
                "Failed",
                "TestError",
                "failure",
            ),
        )
        connection.commit()
    finally:
        connection.close()

    command.upgrade(config, "head")

    connection = sqlite3.connect(db_path)
    try:
        revision = connection.execute("SELECT version_num FROM alembic_version").fetchone()[0]
        run = connection.execute(
            """
            SELECT id, job_id, status, plan_hash, execution_plan_artifact_id
            FROM job_runs
            WHERE id = 'existing-run'
            """
        ).fetchone()
        job_count = connection.execute("SELECT COUNT(*) FROM jobs WHERE id = 'existing-job'").fetchone()[0]
        violations = connection.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        connection.close()

    assert revision == "0005_transcript_workspace"
    assert run == ("existing-run", "existing-job", "failed", None, None)
    assert job_count == 1
    assert violations == []


def test_orchestrator_and_micro_rescue_read_controls_from_execution_plan(tmp_path: Path) -> None:
    import logging

    from app.core.asr_orchestrator import ASROrchestrator
    from app.core.micro_rescue import MicroRescueController

    planning = _resolve(tmp_path, profile="realtime_quality")
    plan = planning.plan
    mutable_config = planning.effective_config

    mutable_config.realtime_quality_cascade = not plan.repair.quality_cascade_enabled
    mutable_config.dynamic_language_policy = not plan.decoding.dynamic_language_policy
    mutable_config.realtime_max_orchestrator_retries_per_job = 999
    mutable_config.realtime_max_micro_rescues_per_job = 999

    engine = object()
    logger = logging.getLogger("test.execution-plan")
    orchestrator = ASROrchestrator(
        engine=engine,
        runtime=planning.runtime,
        config=mutable_config,
        logger=logger,
        execution_plan=plan,
    )
    controller = MicroRescueController(
        engine=engine,
        config=mutable_config,
        logger=logger,
        execution_plan=plan,
    )

    assert orchestrator.cascade_enabled == plan.repair.quality_cascade_enabled
    assert orchestrator.language_window.enabled == plan.decoding.dynamic_language_policy
    assert orchestrator.language_window.max_size == plan.decoding.language_window_size
    assert orchestrator.retry_budget.max_job_retries == plan.repair.max_chunk_retries_per_job
    assert controller.build_budget().max_rescues_per_job == plan.repair.max_slice_repairs


def test_manifest_records_complete_resume_identity(tmp_path: Path) -> None:
    from app.storage.manifest import ManifestStore

    planning = _resolve(tmp_path / "planning", profile="balanced")
    manifest_path = tmp_path / "manifest.json"
    store = ManifestStore(manifest_path)
    manifest = store.create(
        input_file=tmp_path / "sample.wav",
        total_duration=12.0,
        runtime=planning.runtime.to_dict(),
        chunks=[],
        execution_plan=execution_plan_to_dict(planning.plan),
        prepared_audio_fingerprint="f" * 64,
        model_identity=planning.plan.model.identity,
        execution_id="run-one",
        segmentation_owner="external_vad",
        speech_window_plan_hash="a" * 64,
        chunk_plan_hash="b" * 64,
    )

    assert manifest["version"] == ManifestStore.VERSION
    assert manifest["plan_version"] == planning.plan.plan_version
    assert manifest["plan_hash"] == planning.plan.plan_hash
    assert manifest["input_fingerprint"] == planning.plan.input_fingerprint
    assert manifest["prepared_audio_fingerprint"] == "f" * 64
    assert manifest["model_identity"] == planning.plan.model.identity
    assert manifest["segmentation_owner"] == "external_vad"
    assert manifest["speech_window_plan_hash"] == "a" * 64
    assert manifest["chunk_plan_hash"] == "b" * 64
