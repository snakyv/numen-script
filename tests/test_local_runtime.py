from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.server import create_app
from app.core.config import AppConfig
from app.storage.repository import SQLiteJobRepository, WebJob, utc_now
from app.ui import cli as cli_module
from app.worker import local_worker as worker_module
from app.worker.local_worker import LocalTranscriptionWorker, WorkerConfig
from app.worker.supervisor import WorkerRuntimeState, WorkerSupervisor


def _config(tmp_path: Path) -> AppConfig:
    return replace(
        AppConfig.from_env(),
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "db" / "jobs.sqlite3",
        job_gc_enabled=False,
        asr_preflight_enabled=False,
        # Embedded-runtime tests install fake workers. Keep their readiness
        # deterministic even when the developer enables preload in .env.
        asr_model_preload=False,
    )


def test_local_runtime_config_disables_environment_model_preload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ASR_MODEL_PRELOAD", "true")

    assert _config(tmp_path).asr_model_preload is False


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


def _wait_until(predicate, *, timeout_seconds: float = 3.0) -> Any:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for runtime condition")


def _install_successful_transcriber(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    started: threading.Event | None = None,
    release: threading.Event | None = None,
) -> None:
    exported = tmp_path / "fake-transcript.txt"
    exported.write_text("hello from embedded worker", encoding="utf-8")

    class FakeResult:
        pipeline_telemetry = None
        profile_name = "balanced"
        detected_language = "en"
        device = "cpu"
        settings = {"engine": "standard"}

        def to_dict(self) -> dict[str, object]:
            return {
                "segments": [{"id": 1, "start": 0.0, "end": 1.0, "text": "hello"}],
                "detected_language": "en",
            }

    class FakeTranscriber:
        def __init__(
            self,
            _config: AppConfig,
            _logger: object,
            *,
            event_callback: object = None,
            plan_callback: object = None,
            execution_id: str | None = None,
            cancellation_check: object = None,
        ) -> None:
            self.event_callback = event_callback
            self.execution_id = execution_id
            self.cancellation_check = cancellation_check

        def transcribe_file(self, _input_path: Path):
            if started is not None:
                started.set()
            if release is not None and not release.wait(timeout=5.0):
                raise TimeoutError("Test did not release the fake transcriber")
            if callable(self.event_callback):
                self.event_callback("transcribing", "Fake transcription completed.")
            return FakeResult(), {"txt": exported}

    monkeypatch.setattr(worker_module, "LocalTranscriber", FakeTranscriber)


def _supervisor_factory(
    *,
    poll_interval_seconds: float = 0.01,
    worker_factory=None,
):
    def factory(config: AppConfig) -> WorkerSupervisor:
        return WorkerSupervisor(
            config,
            worker_config=WorkerConfig(
                worker_id="embedded-test-worker",
                poll_interval_seconds=poll_interval_seconds,
                stale_scan_interval_seconds=0.01,
            ),
            worker_factory=worker_factory,
        )

    return factory


def test_embedded_server_processes_uploaded_job_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import submission as submission_module

    config = _config(tmp_path)
    _install_successful_transcriber(monkeypatch, tmp_path)
    monkeypatch.setattr(submission_module, "get_media_duration_seconds", lambda _path: 1.0)
    app = create_app(
        config,
        embedded_worker=True,
        worker_supervisor_factory=_supervisor_factory(),
    )

    with TestClient(app) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["worker"]["mode"] == "embedded"
        assert ready.json()["worker"]["ready"] is True

        supervisor = app.state.worker_supervisor
        assert supervisor is not None
        assert supervisor.repository is not None
        assert supervisor.repository is not app.state.job_repository

        accepted = client.post(
            "/api/transcribe",
            files={"file": ("sample.wav", b"RIFF-test-audio", "audio/wav")},
        )
        assert accepted.status_code == 202
        job_id = accepted.json()["job_id"]

        completed = _wait_until(
            lambda: (
                response.json()
                if (response := client.get(f"/api/jobs/{job_id}")).json()["status"] == "completed"
                else None
            )
        )
        assert completed["status"] == "completed"
        assert completed["active_run"]["worker_id"] == "embedded-test-worker"
        assert completed["active_run"]["claimed_at"] is not None
        assert completed["result_url"] == f"/api/jobs/{job_id}/result"

        stages = [event["stage"] for event in client.get(f"/api/jobs/{job_id}/events").json()["events"]]
        assert "claimed" in stages
        assert "worker" in stages
        assert "transcribing" in stages
        assert "completed" in stages
        assert client.get(f"/api/jobs/{job_id}/result").json()["segments"][0]["text"] == "hello"

    assert supervisor.snapshot().state == WorkerRuntimeState.STOPPED
    assert supervisor.repository is None


def test_create_app_defaults_to_external_mode_without_background_side_effects(tmp_path: Path) -> None:
    config = _config(tmp_path)
    app = create_app(config)

    with TestClient(app) as client:
        assert app.state.worker_supervisor is None
        assert client.get("/health/live").status_code == 200

        readiness = client.get("/health/ready")
        assert readiness.status_code == 503
        assert readiness.json()["status"] == "unavailable"
        assert readiness.json()["database"] == "ready"
        assert readiness.json()["worker"]["mode"] == "external"
        assert client.get("/health").status_code == 503

        upload = tmp_path / "external.wav"
        upload.write_bytes(b"audio")
        app.state.job_repository.create(_queued_job("external-job", upload))

        page = client.get("/jobs/external-job")
        assert page.status_code == 200
        assert "python main.py worker --profile auto" in page.text

        poll = client.get("/jobs/external-job/poll").json()
        assert poll["worker_runtime"]["mode"] == "external"
        assert "external worker" in poll["worker_hint"]["title"]


def test_embedded_ui_does_not_request_a_second_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _install_successful_transcriber(monkeypatch, tmp_path)
    app = create_app(
        config,
        embedded_worker=True,
        worker_supervisor_factory=_supervisor_factory(poll_interval_seconds=30.0),
    )

    with TestClient(app) as client:
        time.sleep(0.05)
        upload = tmp_path / "embedded.wav"
        upload.write_bytes(b"audio")
        app.state.job_repository.create(_queued_job("embedded-ui-job", upload))

        page = client.get("/jobs/embedded-ui-job")
        assert page.status_code == 200
        assert "python main.py worker --profile auto" not in page.text
        assert "Processing will start automatically" in page.text

        poll = client.get("/jobs/embedded-ui-job/poll").json()
        assert poll["worker_runtime"]["mode"] == "embedded"
        assert "local worker is ready" in poll["worker_hint"]["title"]


def test_supervisor_start_is_idempotent_and_idle_stop_interrupts_long_poll(tmp_path: Path) -> None:
    config = _config(tmp_path)
    supervisor = WorkerSupervisor(
        config,
        worker_config=WorkerConfig(
            worker_id="idle-worker",
            poll_interval_seconds=60.0,
        ),
    )

    first = supervisor.start()
    second = supervisor.start()
    assert first.worker_id == second.worker_id == "idle-worker"
    assert first.ready is True
    assert second.ready is True
    assert sum(thread.name == "numen-embedded-worker-idle-worker" for thread in threading.enumerate()) == 1

    time.sleep(0.05)
    started = time.perf_counter()
    stopped = supervisor.stop(timeout_seconds=1.0)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5
    assert stopped.state == WorkerRuntimeState.STOPPED
    assert stopped.alive is False
    assert supervisor.wait_until_stopped(0.1) is True


def test_supervisor_can_expose_liveness_while_worker_preloads(tmp_path: Path) -> None:
    config = replace(_config(tmp_path), asr_model_preload=True)
    preload_started = threading.Event()
    release_preload = threading.Event()

    class PreloadingWorker:
        def __init__(self, **_kwargs: object) -> None:
            self._stop = threading.Event()

        @property
        def current_job_id(self) -> None:
            return None

        @property
        def stop_requested(self) -> bool:
            return self._stop.is_set()

        def request_stop(self) -> None:
            self._stop.set()

        def prepare_runtime(self) -> None:
            preload_started.set()
            assert release_preload.wait(timeout=3.0)

        def model_runtime_snapshot(self) -> dict[str, object]:
            return {"model": {"state": "loading"}, "preload": {"active": True}}

        def run_forever(self) -> None:
            self._stop.wait(timeout=3.0)

    supervisor = WorkerSupervisor(
        config,
        worker_config=WorkerConfig(worker_id="preloading-worker"),
        worker_factory=PreloadingWorker,
    )

    started = time.perf_counter()
    snapshot = supervisor.start(wait_until_ready=False)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5
    assert snapshot.state == WorkerRuntimeState.STARTING
    assert preload_started.wait(timeout=1.0)
    assert supervisor.snapshot().ready is False

    release_preload.set()
    assert _wait_until(lambda: supervisor.snapshot().ready)
    assert supervisor.stop(timeout_seconds=1.0).state == WorkerRuntimeState.STOPPED


def test_supervisor_drains_active_job_before_closing_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    started = threading.Event()
    release = threading.Event()
    _install_successful_transcriber(
        monkeypatch,
        tmp_path,
        started=started,
        release=release,
    )

    upload = tmp_path / "blocking.wav"
    upload.write_bytes(b"audio")
    creator = SQLiteJobRepository(config.job_db_path)
    creator.create(_queued_job("blocking-job", upload))
    creator.close()

    repositories: list[SQLiteJobRepository] = []
    closed = threading.Event()

    class TrackingRepository(SQLiteJobRepository):
        def close(self) -> None:
            closed.set()
            super().close()

    def repository_factory(path: Path | str) -> SQLiteJobRepository:
        repository = TrackingRepository(path)
        repositories.append(repository)
        return repository

    supervisor = WorkerSupervisor(
        config,
        worker_config=WorkerConfig(
            worker_id="draining-worker",
            poll_interval_seconds=0.01,
        ),
        repository_factory=repository_factory,
    )
    supervisor.start()
    assert started.wait(timeout=2.0)
    assert _wait_until(lambda: supervisor.snapshot().state == WorkerRuntimeState.BUSY)

    draining = supervisor.stop(timeout_seconds=0.05)
    assert draining.state == WorkerRuntimeState.DRAINING
    assert draining.current_job_id == "blocking-job"
    assert draining.alive is True
    assert closed.is_set() is False
    assert supervisor.repository is repositories[0]

    release.set()
    stopped = supervisor.stop(timeout_seconds=2.0)
    assert stopped.state == WorkerRuntimeState.STOPPED
    assert stopped.alive is False
    assert closed.is_set() is True
    assert supervisor.repository is None

    verifier = SQLiteJobRepository(config.job_db_path)
    completed = verifier.get("blocking-job")
    assert completed is not None
    assert completed.status == "completed"
    assert completed.result is not None
    verifier.close()


def test_worker_failure_changes_readiness_to_503(tmp_path: Path) -> None:
    config = _config(tmp_path)
    crash = threading.Event()

    class CrashingWorker:
        def __init__(self, *, worker_config: WorkerConfig, **_kwargs: object) -> None:
            self.worker_config = worker_config
            self._stop = threading.Event()

        @property
        def current_job_id(self) -> None:
            return None

        @property
        def stop_requested(self) -> bool:
            return self._stop.is_set()

        def request_stop(self) -> None:
            self._stop.set()
            crash.set()

        def run_forever(self) -> None:
            if not crash.wait(timeout=5.0):
                raise TimeoutError("Crash trigger was not set")
            if not self._stop.is_set():
                raise RuntimeError("synthetic worker crash")

    app = create_app(
        config,
        embedded_worker=True,
        worker_supervisor_factory=_supervisor_factory(worker_factory=CrashingWorker),
    )

    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 200
        crash.set()

        response = _wait_until(
            lambda: (candidate if (candidate := client.get("/health/ready")).status_code == 503 else None)
        )
        payload = response.json()
        assert payload["database"] == "ready"
        assert payload["worker"]["state"] == "failed"
        assert client.get("/health/live").status_code == 200

        failed = _wait_until(
            lambda: (
                candidate
                if not (candidate := client.get("/health/ready").json())["worker"]["alive"]
                else None
            )
        )
        assert failed["worker"]["state"] == "failed"
        assert "synthetic worker crash" in failed["worker"]["last_error"]


def test_stop_request_prevents_worker_from_claiming_new_job(tmp_path: Path) -> None:
    config = _config(tmp_path)
    upload = tmp_path / "queued.wav"
    upload.write_bytes(b"audio")
    repository = SQLiteJobRepository(config.job_db_path)
    repository.create(_queued_job("never-claimed", upload))
    worker = LocalTranscriptionWorker(
        base_config=config,
        repository=repository,
        worker_config=WorkerConfig(worker_id="stopped-worker"),
    )

    worker.request_stop()
    assert worker.run_once() is False
    stored = repository.get("never-claimed")
    assert stored is not None
    assert stored.status == "queued"
    assert stored.worker_id is None
    repository.close()


def test_server_cli_controls_embedded_worker_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    calls: list[bool] = []

    monkeypatch.setattr(cli_module, "_config_from_args", lambda _args: config)
    monkeypatch.setattr(
        cli_module,
        "run_server",
        lambda _host, _port, _config, *, embedded_worker: calls.append(embedded_worker),
    )

    assert cli_module.main(["server"]) == 0
    assert cli_module.main(["server", "--no-embedded-worker"]) == 0
    assert calls == [True, False]


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("starting", "starting"),
        ("ready", "start automatically"),
        ("busy", "start automatically"),
        ("draining", "shutting down"),
        ("failed", "unavailable"),
        ("stopped", "stopped"),
    ],
)
def test_embedded_worker_hints_are_actionable(state: str, expected: str) -> None:
    from app.web.routes import _worker_hint

    hint = _worker_hint({"mode": "embedded", "state": state})
    assert expected in f"{hint['title']} {hint['message']}".lower()
