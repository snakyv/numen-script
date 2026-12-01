from __future__ import annotations

import logging
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import psutil
import pytest

from app.core.config import AppConfig
from app.worker.process_executor import (
    ProcessExecutionRequest,
    ProcessTranscriptionExecutor,
    RemotePipelineError,
    process_result_path,
)
from app.worker.stage_deadline import StageDeadlineMonitor


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf"), True])
def test_invalid_deadline_cannot_disable_the_watchdog(seconds: float) -> None:
    with pytest.raises(ValueError):
        StageDeadlineMonitor(seconds, enforced=True)


def test_deadline_uses_typed_boundaries_not_progress_heartbeats() -> None:
    now = [0.0]
    deadline = StageDeadlineMonitor(10, enforced=True, clock=lambda: now[0])
    now[0] = 9
    assert not deadline.expired
    deadline.observe("probe", "started")
    now[0] = 18
    assert not deadline.expired
    now[0] = 19
    assert deadline.expired


def test_finished_boundary_budgets_stalled_finalization() -> None:
    now = [0.0]
    deadline = StageDeadlineMonitor(10, enforced=True, clock=lambda: now[0])
    deadline.observe("probe", "started")
    now[0] = 2
    deadline.observe("probe", "reused")
    now[0] = 12
    assert deadline.expired
    assert deadline.stage_id == "between_stages"


@pytest.mark.parametrize("state", ["started", "finished", "reused", "heartbeat"])
def test_invalid_boundary_cannot_extend_deadline(state: str) -> None:
    deadline = StageDeadlineMonitor(10, enforced=True)
    deadline.observe("probe", "started")
    with pytest.raises(RuntimeError):
        deadline.observe("other", state)


def test_shadow_monitor_does_not_abort_existing_runs() -> None:
    now = [0.0]
    deadline = StageDeadlineMonitor(1, enforced=False, clock=lambda: now[0])
    now[0] = 1000
    assert not deadline.expired


def hanging_child(connection: Any, _cancel_event: Any) -> None:
    command = connection.recv()
    request = command["request"]
    connection.send({
        "type": "stage_boundary", "job_id": request.job_id, "run_id": request.run_id,
        "stage_id": "repair", "state": "started",
    })
    while True:
        # Human progress must not indefinitely renew an execution deadline.
        connection.send({
            "type": "event", "job_id": request.job_id, "run_id": request.run_id,
            "stage": "repair", "message": "still running",
        })
        time.sleep(0.05)


def test_real_spawn_watchdog_stops_uncooperative_stage(tmp_path: Path) -> None:
    config = replace(
        AppConfig.from_env(), output_dir=tmp_path / "run" / "workspace",
        execution_resource_mode="enforce", execution_stage_deadline_seconds=1.0,
    )
    config.validate()
    config.output_dir.parent.mkdir(parents=True)
    request = ProcessExecutionRequest(
        config=config, input_path=tmp_path / "input.wav", job_id="job", run_id="run",
        recovery_source=None, result_path=process_result_path(config),
    )
    executor = ProcessTranscriptionExecutor(
        poll_interval_seconds=0.05, cancellation_grace_seconds=0.05,
        terminate_timeout_seconds=0.2, logger=logging.getLogger("watchdog-test"),
        process_target=hanging_child,
    )
    started = time.monotonic()
    try:
        with pytest.raises(RemotePipelineError) as raised:
            executor.execute(
                request, event_callback=lambda *_: None, plan_callback=lambda *_: None,
                recovery_callback=lambda *_: None, abort_check=lambda: None,
            )
        assert raised.value.error_code == "stage_deadline_exceeded"
        assert not raised.value.resource_fallback_eligible
        assert not executor.process_alive
        assert not request.result_path.exists()
        assert time.monotonic() - started < 8
    finally:
        executor.close()


def child_with_native_descendant(connection: Any, _cancel_event: Any) -> None:
    request = connection.recv()["request"]
    marker = request.input_path
    script = (
        "import pathlib,time; p=pathlib.Path(__import__('sys').argv[1]); "
        "\nwhile True:\n p.write_text(str(time.time_ns())); time.sleep(0.02)"
    )
    child = subprocess.Popen([sys.executable, "-c", script, str(marker)])
    marker.with_suffix(".pid").write_text(str(child.pid))
    connection.send({
        "type": "stage_boundary", "job_id": request.job_id, "run_id": request.run_id,
        "stage_id": "preparation", "state": "started",
    })
    while True:
        time.sleep(60)


def test_deadline_stops_native_descendant_before_returning(tmp_path: Path) -> None:
    config = replace(
        AppConfig.from_env(), output_dir=tmp_path / "run" / "workspace",
        execution_resource_mode="enforce", execution_stage_deadline_seconds=2.0,
    )
    config.output_dir.parent.mkdir(parents=True)
    marker = tmp_path / "native-writing.txt"
    request = ProcessExecutionRequest(
        config=config, input_path=marker, job_id="job", run_id="run",
        recovery_source=None, result_path=process_result_path(config),
    )
    executor = ProcessTranscriptionExecutor(
        poll_interval_seconds=0.05, cancellation_grace_seconds=0,
        terminate_timeout_seconds=0.2, logger=logging.getLogger("descendant-test"),
        process_target=child_with_native_descendant,
    )
    try:
        with pytest.raises(RemotePipelineError):
            executor.execute(
                request, event_callback=lambda *_: None, plan_callback=lambda *_: None,
                recovery_callback=lambda *_: None, abort_check=lambda: None,
            )
        assert marker.is_file()
        recorded = marker.read_text()
        time.sleep(0.15)
        assert marker.read_text() == recorded
        child_pid = int(marker.with_suffix(".pid").read_text())
        try:
            child = psutil.Process(child_pid)
            assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            pass
    finally:
        executor.close()
        if marker.with_suffix(".pid").exists():
            with suppress(psutil.NoSuchProcess):
                psutil.Process(int(marker.with_suffix(".pid").read_text())).kill()