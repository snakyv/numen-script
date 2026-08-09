from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from app.core.config import AppConfig
from app.storage.artifact_store import ArtifactStore
from app.storage.manifest import write_json
from app.storage.repository import (
    InMemoryJobRepository,
    JobRepository,
    SQLiteJobRepository,
    WebJob,
    utc_now,
)
from app.worker.local_worker import LocalTranscriptionWorker, WorkerConfig
from app.worker.process_executor import (
    ExecutionAbortReason,
    ProcessExecutionAborted,
    ProcessExecutionRequest,
    ProcessPreloadError,
    ProcessTerminationError,
    ProcessTranscriptionExecutor,
    RemotePipelineError,
    _ignore_parent_console_interrupts,
    process_result_path,
)


def _config(tmp_path: Path, run_name: str = "run-1") -> AppConfig:
    return replace(
        AppConfig.from_env(),
        output_dir=tmp_path / run_name / "workspace",
        log_dir=tmp_path / run_name / "logs",
        temp_dir=tmp_path / run_name / "temp",
        job_db_path=tmp_path / "jobs.sqlite3",
        worker_process_isolation=True,
        worker_process_poll_interval_seconds=0.05,
        worker_cancel_grace_seconds=0.05,
        worker_terminate_timeout_seconds=0.2,
        worker_shutdown_timeout_seconds=1.0,
    )


def _request(config: AppConfig, input_path: Path, *, run_id: str) -> ProcessExecutionRequest:
    config.output_dir.parent.mkdir(parents=True, exist_ok=True)
    return ProcessExecutionRequest(
        config=config,
        input_path=input_path,
        job_id="process-job",
        run_id=run_id,
        recovery_source=None,
        result_path=process_result_path(config),
    )


def _test_process_main(connection: Any, _cancel_event: Any) -> None:
    """Spawn-safe protocol double used to test process lifecycle semantics."""

    while True:
        command = connection.recv()
        if command.get("type") == "shutdown":
            connection.close()
            return
        if command.get("type") == "preload":
            owner_pid = os.getpid()
            connection.send(
                {
                    "type": "preload_result",
                    "request_id": command["request_id"],
                    "owner_pid": owner_pid,
                    "runtime": {
                        "profile": "balanced",
                        "model": "medium",
                        "device": "cpu",
                        "compute_type": "int8",
                        "engine": "standard",
                        "batch_size": 1,
                    },
                    "resource_admission": {"status": "admitted"},
                    "model_manager": {
                        "state": "ready",
                        "active_model": None,
                        "cached_models": [],
                        "cache_hits": 0,
                        "cache_misses": 1,
                        "successful_loads": 1,
                        "failed_loads": 0,
                        "last_source_resolution_seconds": 0.0,
                        "last_load_seconds": 0.01,
                        "last_ready_at": "2026-01-01T00:00:00+00:00",
                        "last_error_code": None,
                        "last_error_message": None,
                        "owner_pid": owner_pid,
                        "resident_estimated_mb": 1_000,
                        "free_vram_mb": None,
                        "evictions": 0,
                        "admission_failures": 0,
                    },
                    "elapsed_seconds": 0.01,
                }
            )
            continue
        request = command["request"]
        if request.input_path.stem == "hang":
            while True:
                time.sleep(60.0)

        callback_id = f"plan-{request.run_id}"
        connection.send(
            {
                "type": "plan",
                "job_id": request.job_id,
                "run_id": request.run_id,
                "request_id": callback_id,
                "payload": {"run_id": request.run_id},
            }
        )
        acknowledgement = connection.recv()
        if acknowledgement != {"type": "ack", "request_id": callback_id, "ok": True}:
            connection.close()
            return

        exported = request.config.output_dir / "transcript.txt"
        exported.parent.mkdir(parents=True, exist_ok=True)
        exported.write_text(f"child={os.getpid()}", encoding="utf-8")
        result = {
            "segments": [{"id": 1, "start": 0.0, "end": 1.0, "text": "hello"}],
            "profile_name": "balanced",
            "detected_language": "en",
            "device": "cpu",
            "settings": {"engine": "standard", "child_pid": os.getpid()},
            "pipeline_telemetry": {"processing_seconds": 0.25, "chunk_count": 1},
        }
        write_json(
            request.result_path,
            {
                "schema_version": 1,
                "job_id": request.job_id,
                "run_id": request.run_id,
                "result": result,
                "exported_files": {"txt": str(exported.resolve())},
            },
        )
        connection.send(
            {
                "type": "result",
                "job_id": request.job_id,
                "run_id": request.run_id,
                "runtime": None,
            }
        )


def _interrupt_policy_probe(connection: Any) -> None:
    """Spawn-safe probe proving that a child survives a direct SIGINT."""

    _ignore_parent_console_interrupts()
    connection.send(os.getpid())
    try:
        while connection.recv() != "stop":
            pass
    finally:
        connection.close()


def _executor() -> ProcessTranscriptionExecutor:
    return ProcessTranscriptionExecutor(
        poll_interval_seconds=0.05,
        cancellation_grace_seconds=0.05,
        terminate_timeout_seconds=0.2,
        logger=logging.getLogger("test.process-executor"),
        process_target=_test_process_main,
    )


def test_isolated_child_installs_console_interrupt_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    installed: list[tuple[int, Any]] = []
    monkeypatch.setattr(
        signal,
        "signal",
        lambda signum, handler: installed.append((signum, handler)),
    )

    _ignore_parent_console_interrupts()

    expected = [(signal.SIGINT, signal.SIG_IGN)]
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is not None:
        expected.append((sigbreak, signal.SIG_IGN))
    assert installed == expected


@pytest.mark.skipif(os.name == "nt", reason="os.kill(SIGINT) is not child-scoped on Windows")
def test_spawned_child_survives_direct_sigint() -> None:
    context = multiprocessing.get_context("spawn")
    parent_connection, child_connection = context.Pipe(duplex=True)
    process = context.Process(target=_interrupt_policy_probe, args=(child_connection,))
    process.start()
    child_connection.close()

    try:
        assert parent_connection.poll(3.0)
        process_id = parent_connection.recv()
        os.kill(process_id, signal.SIGINT)
        time.sleep(0.1)

        assert process.is_alive()
        parent_connection.send("stop")
        process.join(timeout=3.0)
        assert not process.is_alive()
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=3.0)
        parent_connection.close()
        process.close()


def test_successive_jobs_reuse_warm_spawned_process(tmp_path: Path) -> None:
    first_input = tmp_path / "first.wav"
    second_input = tmp_path / "second.wav"
    first_input.write_bytes(b"audio")
    second_input.write_bytes(b"audio")
    executor = _executor()
    plans: list[dict[str, Any]] = []

    try:
        first = executor.execute(
            _request(_config(tmp_path, "run-1"), first_input, run_id="run-1"),
            event_callback=lambda _stage, _message: None,
            plan_callback=plans.append,
            recovery_callback=lambda _payload: None,
            abort_check=lambda: None,
        )
        first_process_id = executor.process_id
        second = executor.execute(
            _request(_config(tmp_path, "run-2"), second_input, run_id="run-2"),
            event_callback=lambda _stage, _message: None,
            plan_callback=plans.append,
            recovery_callback=lambda _payload: None,
            abort_check=lambda: None,
        )

        assert first_process_id is not None
        assert executor.process_id == first_process_id
        assert first.settings["child_pid"] == first_process_id
        assert second.settings["child_pid"] == first_process_id
        assert first.execution_time == 0.25
        assert second.chunks_processed == 1
        assert first.exported_files["txt"].read_text(encoding="utf-8") == (
            f"child={first_process_id}"
        )
        assert plans == [{"run_id": "run-1"}, {"run_id": "run-2"}]
        assert not process_result_path(_config(tmp_path, "run-1")).exists()
        assert not process_result_path(_config(tmp_path, "run-2")).exists()
    finally:
        executor.close()


def test_preload_and_job_use_the_same_warm_child_pid(tmp_path: Path) -> None:
    input_path = tmp_path / "preloaded.wav"
    input_path.write_bytes(b"audio")
    config = _config(tmp_path, "preloaded-run")
    executor = _executor()

    try:
        preload = executor.preload(config)
        result = executor.execute(
            _request(config, input_path, run_id="preloaded-run"),
            event_callback=lambda _stage, _message: None,
            plan_callback=lambda _payload: None,
            recovery_callback=lambda _payload: None,
            abort_check=lambda: None,
        )

        assert preload.owner_pid == executor.process_id
        assert preload.model_manager["owner_pid"] == preload.owner_pid
        assert result.settings["child_pid"] == preload.owner_pid
    finally:
        executor.close()


def test_worker_preload_is_owned_by_isolated_executor(tmp_path: Path) -> None:
    config = replace(
        _config(tmp_path, "worker-preload"),
        asr_model_preload=True,
        profile="balanced",
        model_size="medium",
        device="cpu",
        compute_type="int8",
    )
    executor = _executor()
    worker = LocalTranscriptionWorker(
        base_config=config,
        repository=InMemoryJobRepository(),
        worker_config=WorkerConfig(
            worker_id="preload-owner-test",
            process_isolation=True,
        ),
        process_executor=executor,
    )

    try:
        runtime = worker.prepare_runtime()
        assert runtime is not None
        assert runtime["preload"]["completed"] is True
        assert runtime["model"]["state"] == "ready"
        assert runtime["model"]["owner_pid"] == executor.process_id
        assert runtime["model"]["owner_pid"] != os.getpid()
        executor.close()
        stale = worker.model_runtime_snapshot()
        assert stale is not None
        assert stale["model"]["state"] == "empty"
        assert stale["model"]["owner_pid"] is None
    finally:
        executor.close()


def test_strict_worker_does_not_poll_after_preload_failure(tmp_path: Path) -> None:
    config = replace(
        _config(tmp_path, "strict-preload-failure"),
        asr_model_preload=True,
        asr_preflight_strict=True,
    )

    class FailingExecutor:
        process_id = None
        process_alive = False

        def preload(self, _config: AppConfig):
            raise ProcessPreloadError(
                "synthetic preload failure",
                error_code="model_preparation_failed",
            )

    worker = LocalTranscriptionWorker(
        base_config=config,
        repository=InMemoryJobRepository(),
        worker_config=WorkerConfig(
            worker_id="strict-preload-test",
            process_isolation=True,
        ),
        process_executor=FailingExecutor(),  # type: ignore[arg-type]
    )

    with pytest.raises(RuntimeError, match="Strict worker model preload"):
        worker.prepare_runtime()

    runtime = worker.model_runtime_snapshot()
    assert runtime is not None
    assert runtime["model"]["state"] == "failed"
    assert runtime["preload"]["last_error_code"] == "model_preparation_failed"


def test_uncooperative_native_call_is_killed_within_bound_and_process_is_replaced(
    tmp_path: Path,
) -> None:
    hanging_input = tmp_path / "hang.wav"
    healthy_input = tmp_path / "healthy.wav"
    hanging_input.write_bytes(b"audio")
    healthy_input.write_bytes(b"audio")
    executor = _executor()
    abort_at = time.monotonic() + 0.1
    started = time.perf_counter()

    try:
        with pytest.raises(ProcessExecutionAborted) as raised:
            executor.execute(
                _request(_config(tmp_path, "hung-run"), hanging_input, run_id="hung-run"),
                event_callback=lambda _stage, _message: None,
                plan_callback=lambda _payload: None,
                recovery_callback=lambda _payload: None,
                abort_check=lambda: (
                    ExecutionAbortReason.WORKER_SHUTDOWN
                    if time.monotonic() >= abort_at
                    else None
                ),
            )
        elapsed = time.perf_counter() - started
        killed_process_id = executor.process_id

        assert raised.value.reason == ExecutionAbortReason.WORKER_SHUTDOWN
        assert elapsed < 2.0
        assert killed_process_id is None
        assert all(child.name != "numen-ml-executor" for child in multiprocessing.active_children())

        recovered = executor.execute(
            _request(_config(tmp_path, "healthy-run"), healthy_input, run_id="healthy-run"),
            event_callback=lambda _stage, _message: None,
            plan_callback=lambda _payload: None,
            recovery_callback=lambda _payload: None,
            abort_check=lambda: None,
        )
        assert recovered.result_payload["segments"][0]["text"] == "hello"
        assert executor.process_id is not None
    finally:
        executor.close()


def test_unconfirmed_os_termination_is_fail_closed() -> None:
    class UnstoppableProcess:
        pid = 4242

        def __init__(self) -> None:
            self.alive = True

        def is_alive(self) -> bool:
            return self.alive

        def terminate(self) -> None:
            return

        def kill(self) -> None:
            return

        def join(self, timeout: float | None = None) -> None:
            return

        def close(self) -> None:
            return

    executor = _executor()
    process = UnstoppableProcess()
    executor._process = process  # type: ignore[assignment]
    executor._cancel_event = threading.Event()

    with pytest.raises(ProcessTerminationError) as raised:
        executor.force_stop()

    assert raised.value.process_id == 4242
    assert executor.process_id == 4242
    process.alive = False
    executor.close()


def test_real_spawn_entrypoint_transports_failure_without_loading_a_model(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, "real-child-error")
    request = _request(
        config,
        tmp_path / "missing-input.wav",
        run_id="real-child-error",
    )
    executor = ProcessTranscriptionExecutor(
        poll_interval_seconds=0.05,
        cancellation_grace_seconds=0.05,
        terminate_timeout_seconds=1.0,
        logger=logging.getLogger("test.real-process-entrypoint"),
    )

    try:
        with pytest.raises(RemotePipelineError) as raised:
            executor.execute(
                request,
                event_callback=lambda _stage, _message: None,
                plan_callback=lambda _payload: None,
                recovery_callback=lambda _payload: None,
                abort_check=lambda: None,
            )
        assert str(raised.value)
        assert raised.value.remote_exception_type is not None
        assert executor.process_id is None
    finally:
        executor.close()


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


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_controlled_shutdown_atomically_fences_and_queues_recovery(
    tmp_path: Path,
    backend: str,
) -> None:
    upload = tmp_path / f"{backend}.wav"
    upload.write_bytes(b"audio")
    repository: JobRepository = (
        InMemoryJobRepository()
        if backend == "memory"
        else SQLiteJobRepository(tmp_path / "shutdown.sqlite3")
    )
    repository.create(_queued_job(f"shutdown-{backend}", upload))
    claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert claimed is not None and claimed.active_run_id is not None
    source_run_id = claimed.active_run_id

    recovered = repository.interrupt_run_for_shutdown(
        claimed.id,
        source_run_id,
        worker_id="worker-a",
        max_recovery_attempts=2,
    )

    assert recovered is not None and recovered.status == "queued"
    assert recovered.active_run_id != source_run_id
    runs = repository.list_runs(claimed.id)
    source = next(run for run in runs if run.id == source_run_id)
    target = next(run for run in runs if run.id == recovered.active_run_id)
    assert source.status == "failed"
    assert source.error_code == "worker_shutdown"
    assert source.finished_at is not None
    assert target.status == "queued"
    assert target.resume_from_run_id == source_run_id
    assert target.recovery_reason == "worker_shutdown"
    assert not repository.heartbeat_run(
        claimed.id,
        source_run_id,
        worker_id="worker-a",
        lease_seconds=60,
    )
    close = getattr(repository, "close", None)
    if callable(close):
        close()


def test_shutdown_preserves_user_cancellation_and_never_requeues(tmp_path: Path) -> None:
    upload = tmp_path / "cancel.wav"
    upload.write_bytes(b"audio")
    repository = InMemoryJobRepository()
    repository.create(_queued_job("cancel-shutdown", upload))
    claimed = repository.claim_next_queued(worker_id="worker-a", lease_seconds=60)
    assert claimed is not None and claimed.active_run_id is not None
    repository.cancel_job(claimed.id)

    cancelled = repository.interrupt_run_for_shutdown(
        claimed.id,
        claimed.active_run_id,
        worker_id="worker-a",
        max_recovery_attempts=2,
    )

    assert cancelled is not None and cancelled.status == "cancelled"
    assert len(repository.list_runs(claimed.id)) == 1


def test_worker_shutdown_kills_active_pipeline_before_queuing_recovery(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = tmp_path / "hang.wav"
    upload.write_bytes(b"audio")
    repository = InMemoryJobRepository()
    repository.create(_queued_job("worker-shutdown", upload))
    worker = LocalTranscriptionWorker(
        base_config=config,
        repository=repository,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        worker_config=WorkerConfig(
            worker_id="isolated-worker",
            poll_interval_seconds=0.01,
            heartbeat_interval_seconds=1.0,
            process_isolation=True,
            process_poll_interval_seconds=0.05,
            cancellation_grace_seconds=0.05,
            terminate_timeout_seconds=0.2,
            shutdown_timeout_seconds=1.0,
            auto_recovery_enabled=True,
            max_recovery_attempts=2,
        ),
        process_executor=_executor(),
    )
    thread = threading.Thread(target=worker.run_forever, daemon=False)
    thread.start()
    deadline = time.monotonic() + 3.0
    while worker.current_job_id is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert worker.current_job_id == "worker-shutdown"

    worker.request_stop()
    thread.join(timeout=3.0)

    assert not thread.is_alive()
    recovered = repository.get("worker-shutdown")
    assert recovered is not None and recovered.status == "queued"
    runs = repository.list_runs(recovered.id)
    source = next(run for run in runs if run.recovery_reason is None)
    target = next(run for run in runs if run.recovery_reason == "worker_shutdown")
    assert source.error_code == "worker_shutdown"
    assert target.resume_from_run_id == source.id


def test_process_shutdown_configuration_is_bounded(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.validate()
    worker_config = WorkerConfig.from_app_config(config)
    assert worker_config.process_isolation is True
    assert worker_config.shutdown_timeout_seconds == 1.0
    with pytest.raises(ValueError, match="WORKER_SHUTDOWN_TIMEOUT_SECONDS"):
        replace(config, worker_shutdown_timeout_seconds=0.5).validate()
    with pytest.raises(ValueError, match="WORKER_PROCESS_POLL_INTERVAL_SECONDS"):
        replace(config, worker_process_poll_interval_seconds=0.01).validate()
