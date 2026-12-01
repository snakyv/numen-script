from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from httpx import ProxyError

from app.api.server import create_app
from app.asr.model_lifecycle import ASRRuntimeService, RuntimePreparationError
from app.asr.model_manager import (
    FasterWhisperModelManager,
    ModelManagerState,
    build_asr_engine,
)
from app.asr.model_source import FasterWhisperModelSource
from app.asr.runtime_health import RuntimeHealthProbe
from app.core.config import AppConfig
from app.core.models import HardwareResources, RuntimeSettings


def _config(tmp_path: Path, **updates: object) -> AppConfig:
    values: dict[str, object] = {
        "profile": "balanced",
        "model_size": "medium",
        "device": "cpu",
        "compute_type": "int8",
        "job_db_path": tmp_path / "db" / "jobs.sqlite3",
        "temp_dir": tmp_path / "temp",
        "output_dir": tmp_path / "output",
        "log_dir": tmp_path / "logs",
        "job_gc_enabled": False,
        "asr_preflight_enabled": True,
        "asr_preflight_strict": False,
        "asr_model_preload": False,
        "explicit_overrides": (),
    }
    values.update(updates)
    return replace(AppConfig.from_env(), **values)


def _hardware() -> HardwareResources:
    return HardwareResources(
        cuda_available=False,
        cuda_device_count=0,
        cpu_count=8,
        available_ram_bytes=8 * 1024**3,
        supported_compute_types={"cpu": ["int8", "float32"]},
    )


def _source(model: str) -> FasterWhisperModelSource:
    return FasterWhisperModelSource(
        identifier=model,
        declared_revision="a" * 40,
        loader_revision="a" * 40,
        local_path=None,
    )


def _probe() -> RuntimeHealthProbe:
    return RuntimeHealthProbe(
        binary_probe=lambda name: f"{name} version test",
        module_loader=lambda name: SimpleNamespace(__version__=f"test-{name}"),
        hardware_detector=lambda _logger: _hardware(),
        model_source_resolver=_source,
        database_probe=lambda _path: True,
    )


def _service(
    tmp_path: Path,
    manager: FasterWhisperModelManager,
    **config_updates: object,
) -> ASRRuntimeService:
    return ASRRuntimeService(
        _config(tmp_path, **config_updates),
        logger=logging.getLogger("model-lifecycle-test"),
        health_probe=_probe(),
        model_manager=manager,
        hardware_detector=lambda _logger: _hardware(),
    )


def _runtime() -> RuntimeSettings:
    return RuntimeSettings(
        profile_name="balanced",
        profile_description="test",
        engine="standard",
        model_size="medium",
        language="auto",
        device="cpu",
        compute_type="int8",
        batch_size=1,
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


@pytest.fixture(autouse=True)
def _stable_manager_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.asr.model_manager.resolve_faster_whisper_model_source",
        _source,
    )


def test_prepare_uses_shared_manager_and_second_call_is_cache_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FasterWhisperModelManager(max_items=2)
    loads = 0

    def fake_load(_key, _logger):
        nonlocal loads
        loads += 1
        return object()

    monkeypatch.setattr(manager, "_load_model", fake_load)
    service = _service(tmp_path, manager)

    first = service.prepare()
    second = service.prepare()
    snapshot = service.snapshot()

    assert loads == 1
    assert first.runtime.model_size == second.runtime.model_size == "medium"
    assert snapshot["ready"] is True
    assert snapshot["model"]["state"] == "ready"
    assert snapshot["model"]["cache_misses"] == 1
    assert snapshot["model"]["cache_hits"] == 1
    assert snapshot["model"]["last_source_resolution_seconds"] is not None
    assert snapshot["model"]["last_load_seconds"] is not None


def test_prepare_reports_proxy_failure_as_unavailable_model_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def rejected_download(*args, **kwargs):
        raise ProxyError("403 Forbidden: private proxy details")

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=rejected_download))
    manager = FasterWhisperModelManager(max_items=2)
    service = _service(tmp_path, manager)

    with pytest.raises(RuntimePreparationError) as captured:
        service.prepare()

    assert captured.value.code == "model_source_unavailable"
    assert "proxy settings" in str(captured.value)
    assert "private proxy details" not in str(captured.value)
    assert manager.snapshot().last_error_code == "model_source_unavailable"


def test_prepared_model_is_reused_by_first_production_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FasterWhisperModelManager(max_items=2)
    native_model = object()
    loads = 0

    def fake_load(_key, _logger):
        nonlocal loads
        loads += 1
        return native_model

    monkeypatch.setattr(manager, "_load_model", fake_load)
    monkeypatch.setattr("app.asr.model_manager._GLOBAL_MANAGER", manager)
    service = ASRRuntimeService(
        _config(tmp_path),
        logger=logging.getLogger("prepared-production-engine-test"),
        health_probe=_probe(),
        hardware_detector=lambda _logger: _hardware(),
    )

    prepared = service.prepare()
    engine = build_asr_engine(
        prepared.runtime,
        service.config,
        logging.getLogger("prepared-production-engine-test"),
    )

    assert engine.model is native_model
    assert loads == 1
    assert manager.snapshot().cache_hits == 1


def test_concurrent_prepare_calls_cannot_construct_duplicate_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FasterWhisperModelManager(max_items=2)
    started = threading.Event()
    release = threading.Event()
    loads = 0

    def fake_load(_key, _logger):
        nonlocal loads
        loads += 1
        started.set()
        assert release.wait(timeout=3.0)
        return object()

    monkeypatch.setattr(manager, "_load_model", fake_load)
    service = _service(tmp_path, manager)
    results: list[str] = []

    def prepare() -> None:
        results.append(service.prepare().runtime.model_size)

    first = threading.Thread(target=prepare)
    second = threading.Thread(target=prepare)
    first.start()
    assert started.wait(timeout=2.0)
    second.start()
    release.set()
    first.join(timeout=3.0)
    second.join(timeout=3.0)

    assert not first.is_alive()
    assert not second.is_alive()
    assert results == ["medium", "medium"]
    assert loads == 1


def test_manager_snapshot_does_not_block_behind_native_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FasterWhisperModelManager(max_items=1)
    started = threading.Event()
    release = threading.Event()

    def fake_load(_key, _logger):
        started.set()
        assert release.wait(timeout=3.0)
        return object()

    monkeypatch.setattr(manager, "_load_model", fake_load)
    thread = threading.Thread(
        target=lambda: manager.get_model(
            settings=_runtime(),
            cpu_threads=0,
            num_workers=1,
            logger=logging.getLogger("nonblocking-model-snapshot"),
        )
    )
    thread.start()
    assert started.wait(timeout=2.0)

    before = time.perf_counter()
    snapshot = manager.snapshot()
    elapsed = time.perf_counter() - before

    assert elapsed < 0.1
    assert snapshot.state == ModelManagerState.LOADING
    assert snapshot.active_model is not None
    assert "model_source" not in snapshot.active_model

    release.set()
    thread.join(timeout=3.0)
    assert not thread.is_alive()


def test_failed_model_load_is_sanitized_and_recoverable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FasterWhisperModelManager(max_items=1)
    secret = str(tmp_path / "secret-model.bin")
    attempts = 0

    def fake_load(_key, _logger):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError(f"could not open {secret}")
        return object()

    monkeypatch.setattr(manager, "_load_model", fake_load)
    service = _service(tmp_path, manager)

    with pytest.raises(RuntimePreparationError) as captured:
        service.prepare()
    failed = service.snapshot()

    assert captured.value.code == "model_preparation_failed"
    assert failed["ready"] is False
    assert failed["model"]["state"] == "failed"
    assert secret not in str(failed)

    prepared = service.prepare()
    assert prepared.manager.state == ModelManagerState.READY
    assert service.snapshot()["ready"] is True
    assert attempts == 2


def test_strict_readiness_requires_resident_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FasterWhisperModelManager(max_items=1)
    monkeypatch.setattr(manager, "_load_model", lambda _key, _logger: object())
    service = _service(tmp_path, manager, asr_preflight_strict=True)

    service.refresh()
    before = service.snapshot()
    assert before["status"] == "unavailable"
    assert before["ready"] is False

    service.prepare()
    after = service.snapshot()
    assert after["status"] == "available"
    assert after["ready"] is True


def test_auto_profile_requires_explicit_model_for_preparation(tmp_path: Path) -> None:
    manager = FasterWhisperModelManager(max_items=1)
    service = _service(
        tmp_path,
        manager,
        profile="auto",
        model_size=None,
        device="auto",
        compute_type=None,
    )

    with pytest.raises(RuntimePreparationError) as captured:
        service.prepare()

    assert captured.value.code == "adaptive_model_selection_deferred"
    assert captured.value.exit_code == 2
    assert manager.snapshot().cache_misses == 0


def test_background_preload_is_idempotent_and_has_bounded_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FasterWhisperModelManager(max_items=1)
    started = threading.Event()
    release = threading.Event()

    def fake_load(_key, _logger):
        started.set()
        assert release.wait(timeout=3.0)
        return object()

    monkeypatch.setattr(manager, "_load_model", fake_load)
    service = _service(tmp_path, manager, asr_model_preload=True)

    assert service.start_preload() is True
    assert started.wait(timeout=2.0)
    assert service.start_preload() is False
    assert service.snapshot()["preload"]["active"] is True
    assert service.stop(timeout_seconds=0.01) is False

    release.set()
    assert service.wait_for_preload(timeout_seconds=3.0) is True
    assert service.stop(timeout_seconds=1.0) is True
    assert service.snapshot()["model"]["state"] == "ready"
    assert service.snapshot()["status"] == "stopping"
    assert service.snapshot()["ready"] is False
    assert service.start_preload() is False


def test_isolated_server_never_preloads_model_in_api_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = FasterWhisperModelManager(max_items=1)
    load_started = threading.Event()
    release = threading.Event()

    def fake_load(_key, _logger):
        load_started.set()
        assert release.wait(timeout=3.0)
        return object()

    monkeypatch.setattr(manager, "_load_model", fake_load)
    service = _service(
        tmp_path,
        manager,
        asr_model_preload=True,
        asr_preflight_strict=True,
        worker_process_isolation=True,
    )
    app = create_app(
        service.config,
        embedded_worker=False,
        asr_runtime_service_factory=lambda _config: service,
    )

    started = time.perf_counter()
    with TestClient(app) as client:
        startup_seconds = time.perf_counter() - started
        assert startup_seconds < 1.5
        assert load_started.wait(timeout=0.1) is False
        assert client.get("/health/live").status_code == 200
        runtime = client.get("/api/runtime").json()
        assert runtime["status"] == "unavailable"
        assert runtime["ready"] is False
        assert runtime["model"]["state"] == "empty"
        assert runtime["preload"]["active"] is False

    release.set()
