from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.server import create_app
from app.asr.model_source import FasterWhisperModelSource
from app.asr.runtime_health import RuntimeCheckStatus, RuntimeHealthProbe
from app.core.config import AppConfig
from app.core.models import HardwareResources
from app.media.probe import get_binary_version
from app.ui import cli as cli_module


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
    }
    values.update(updates)
    return replace(AppConfig.from_env(), **values)


def _hardware(*, cuda: bool = False) -> HardwareResources:
    supported = {"cpu": ["int8", "float32"]}
    if cuda:
        supported["cuda"] = ["float16", "int8_float16", "int8"]
    return HardwareResources(
        cuda_available=cuda,
        cuda_device_count=1 if cuda else 0,
        cpu_count=8,
        available_ram_bytes=8 * 1024**3,
        supported_compute_types=supported,
        cuda_name="Test GPU" if cuda else None,
        cuda_vram_total_mb=8192 if cuda else None,
        cuda_vram_free_mb=7168 if cuda else None,
    )


def _source(model: str) -> FasterWhisperModelSource:
    return FasterWhisperModelSource(
        identifier=model,
        declared_revision="a" * 40,
        loader_revision="a" * 40,
        local_path=None,
    )


def _probe(
    *,
    binary_probe=None,
    module_loader=None,
    hardware: HardwareResources | None = None,
    source_resolver=None,
) -> RuntimeHealthProbe:
    return RuntimeHealthProbe(
        binary_probe=binary_probe or (lambda name: f"{name} version test"),
        module_loader=module_loader
        or (lambda name: SimpleNamespace(__version__=f"test-{name}")),
        hardware_detector=lambda _logger: hardware or _hardware(),
        model_source_resolver=source_resolver or _source,
        database_probe=lambda _path: True,
    )


def _checks(report) -> dict[str, Any]:
    return {check.name: check for check in report.checks}


def test_basic_preflight_is_non_invasive_and_resolves_supported_runtime(tmp_path: Path) -> None:
    imported: list[str] = []
    binaries: list[str] = []
    models: list[str] = []

    probe = _probe(
        binary_probe=lambda name: binaries.append(name) or f"{name} version test",
        module_loader=lambda name: imported.append(name)
        or SimpleNamespace(__version__="1.0"),
        source_resolver=lambda model: models.append(model) or _source(model),
    )
    report = probe.run(_config(tmp_path))

    assert report.ready is True
    assert report.exit_code == 0
    assert imported == ["faster_whisper", "ctranslate2"]
    assert binaries == ["ffmpeg", "ffprobe"]
    assert models == ["medium"]
    assert report.effective_runtime == {
        "profile": "balanced",
        "model": "medium",
        "device": "cpu",
        "compute_type": "int8",
        "engine": "standard",
        "batch_size": 1,
    }
    assert report.model_source is not None
    assert report.model_source["source_type"] == "hub"
    assert _checks(report)["model_load"].status == RuntimeCheckStatus.DEFERRED
    assert _checks(report)["model_load"].code == "model_load_deferred"


@pytest.mark.parametrize("missing_binary", ["ffmpeg", "ffprobe"])
def test_missing_media_dependency_is_fail_closed_without_local_paths(
    tmp_path: Path,
    missing_binary: str,
) -> None:
    secret = str(tmp_path / "secret" / f"{missing_binary}.exe")

    def binary_probe(name: str) -> str:
        if name == missing_binary:
            raise OSError(f"could not start {secret}")
        return f"{name} version test"

    report = _probe(binary_probe=binary_probe).run(_config(tmp_path))
    payload = report.to_dict()

    assert report.ready is False
    assert report.exit_code == 3
    assert _checks(report)[missing_binary].code == f"{missing_binary}_unavailable"
    assert secret not in str(payload)


@pytest.mark.parametrize("missing_module", ["faster_whisper", "ctranslate2"])
def test_missing_native_python_dependency_is_detected_before_first_job(
    tmp_path: Path,
    missing_module: str,
) -> None:
    def module_loader(name: str):
        if name == missing_module:
            raise ImportError(f"private import failure for {name}")
        return SimpleNamespace(__version__="test")

    report = _probe(module_loader=module_loader).run(_config(tmp_path))

    assert report.ready is False
    assert report.exit_code == 3
    assert _checks(report)[missing_module].code == f"{missing_module}_unavailable"


def test_disabled_preflight_is_explicit_and_does_not_touch_dependencies(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    probe = _probe(
        binary_probe=lambda name: calls.append(name) or "unexpected",
        module_loader=lambda name: calls.append(name) or SimpleNamespace(),
        source_resolver=lambda model: calls.append(model) or _source(model),
    )

    report = probe.run(_config(tmp_path, asr_preflight_enabled=False))

    assert report.ready is True
    assert report.enabled is False
    assert report.status == "disabled"
    assert calls == []


def test_media_version_probe_has_a_bounded_execution_deadline(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(command, *, timeout_seconds=None):
        captured["command"] = command
        captured["timeout_seconds"] = timeout_seconds
        return SimpleNamespace(
            stdout="ffmpeg version test /private/build/ffmpeg\nmore",
            stderr="",
        )

    monkeypatch.setattr("app.media.probe.ensure_binary_available", lambda _name: None)
    monkeypatch.setattr("app.media.probe.run_command", fake_run)

    assert get_binary_version("ffmpeg") == "ffmpeg version test <path>"
    assert captured == {
        "command": ["ffmpeg", "-version"],
        "timeout_seconds": 5.0,
    }


def test_explicit_cuda_and_unsupported_compute_are_configuration_failures(tmp_path: Path) -> None:
    cuda_report = _probe().run(
        _config(tmp_path, device="cuda", compute_type="float16")
    )
    assert cuda_report.ready is False
    assert _checks(cuda_report)["cuda_runtime"].code == "cuda_runtime_unavailable"

    compute_report = _probe().run(
        _config(tmp_path, device="cpu", compute_type="float16")
    )
    assert compute_report.ready is False
    assert compute_report.exit_code == 2
    assert _checks(compute_report)["compute_type"].code == "compute_type_unsupported"


def test_adaptive_profile_defers_final_model_without_failing_preflight(tmp_path: Path) -> None:
    report = _probe().run(
        _config(
            tmp_path,
            profile="auto",
            model_size=None,
            device="auto",
            compute_type=None,
        )
    )

    selection = _checks(report)["model_selection"]
    assert report.ready is True
    assert selection.status == RuntimeCheckStatus.DEFERRED
    assert selection.code == "adaptive_model_selection_deferred"


def test_ambiguous_auto_preload_is_rejected_before_download(tmp_path: Path) -> None:
    report = _probe().run(
        _config(
            tmp_path,
            profile="auto",
            model_size=None,
            device="auto",
            compute_type=None,
            asr_model_preload=True,
        )
    )

    assert report.ready is False
    assert report.exit_code == 2
    assert _checks(report)["model_preload"].code == "model_preload_ambiguous"


def test_invalid_local_model_diagnostic_never_exposes_resolver_error(tmp_path: Path) -> None:
    secret = str(tmp_path / "private-model")

    def fail_source(_model: str) -> FasterWhisperModelSource:
        raise ValueError(f"invalid local path: {secret}")

    report = _probe(source_resolver=fail_source).run(_config(tmp_path))

    assert report.ready is False
    assert _checks(report)["model_source"].code == "model_source_invalid"
    assert secret not in str(report.to_dict())


def test_local_model_identity_and_api_payload_do_not_expose_private_path(
    tmp_path: Path,
) -> None:
    local_model = tmp_path / "private" / "converted-model"
    local_model.mkdir(parents=True)
    (local_model / "model.bin").write_bytes(b"model")
    (local_model / "config.json").write_text("{}", encoding="utf-8")

    def local_source(model: str) -> FasterWhisperModelSource:
        return FasterWhisperModelSource(
            identifier=str(local_model),
            declared_revision="internal-release-1",
            loader_revision=None,
            local_path=local_model,
        )

    report = _probe(source_resolver=local_source).run(_config(tmp_path))
    payload = report.to_dict()

    assert report.ready is True
    assert payload["model_source"] == {
        "model": "medium",
        "source_type": "local",
        "revision": "internal-release-1",
        "revision_configured": True,
        "revision_pinned": True,
        "local_configured": True,
    }
    assert str(local_model) not in str(payload)


def test_runtime_payload_redacts_path_like_model_values_and_token_like_revisions(
    tmp_path: Path,
) -> None:
    private_model = str(tmp_path / "private-model")
    secret_revision = "hf_private_runtime_token"

    def private_source(_model: str) -> FasterWhisperModelSource:
        return FasterWhisperModelSource(
            identifier=private_model,
            declared_revision=secret_revision,
            loader_revision=secret_revision,
            local_path=None,
        )

    report = _probe(source_resolver=private_source).run(
        _config(tmp_path, model_size=private_model)
    )
    serialized = str(report.to_dict())

    assert report.ready is True
    assert private_model not in serialized
    assert secret_revision not in serialized
    assert report.effective_runtime is not None
    assert report.effective_runtime["model"] == "configured-model"
    assert report.model_source is not None
    assert report.model_source["revision"] is None
    assert report.model_source["revision_configured"] is True


class _UnavailableRuntimeService:
    def __init__(self, _config: AppConfig) -> None:
        self.payload = {
            "status": "unavailable",
            "ready": False,
            "enabled": True,
            "strict": False,
            "checked_at": "2026-08-02T00:00:00+00:00",
            "exit_code": 3,
            "checks": [
                {
                    "name": "ffmpeg",
                    "status": "failed",
                    "code": "ffmpeg_unavailable",
                    "message": "ffmpeg is missing or cannot be executed.",
                    "kind": "dependency",
                    "details": {},
                }
            ],
            "hardware": {},
            "effective_runtime": None,
            "model_source": None,
            "model": {
                "state": "empty",
                "last_error_message": None,
            },
            "preload": {
                "configured": False,
                "active": False,
                "completed": False,
                "last_error_code": None,
                "last_error_message": None,
            },
        }

    def refresh(self) -> None:
        return None

    def snapshot(self) -> dict[str, Any]:
        return self.payload

    def stop(self) -> bool:
        return True


def test_health_and_ui_are_honest_when_asr_runtime_is_unavailable(tmp_path: Path) -> None:
    config = _config(tmp_path)
    app = create_app(
        config,
        embedded_worker=True,
        asr_runtime_service_factory=_UnavailableRuntimeService,
    )

    with TestClient(app) as client:
        started = time.perf_counter()
        readiness = client.get("/health/ready")
        elapsed = time.perf_counter() - started

        assert elapsed < 0.5
        assert readiness.status_code == 503
        assert readiness.json()["database"] == "ready"
        assert readiness.json()["worker"]["ready"] is True
        assert readiness.json()["media"]["ffmpeg"] == "failed"
        assert readiness.json()["asr"]["ready"] is False
        assert client.get("/health/live").status_code == 200

        runtime = client.get("/api/runtime")
        assert runtime.status_code == 200
        assert runtime.json()["checks"][0]["code"] == "ffmpeg_unavailable"
        runtime_schema = app.openapi()["paths"]["/api/runtime"]["get"]["responses"][
            "200"
        ]["content"]["application/json"]["schema"]
        assert runtime_schema["$ref"] == "#/components/schemas/RuntimeHealthResponse"

        upload = client.get("/upload")
        assert upload.status_code == 200
        assert "Transcription runtime unavailable" in upload.text
        assert "ffmpeg is missing or cannot be executed" in upload.text


def test_doctor_cli_preserves_structured_dependency_exit_code(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config = _config(tmp_path)
    service = _UnavailableRuntimeService(config)
    monkeypatch.setattr(cli_module, "_config_from_args", lambda _args: config)
    monkeypatch.setattr(cli_module, "ASRRuntimeService", lambda *_args, **_kwargs: service)

    assert cli_module.main(["doctor", "--json"]) == 3
    output = capsys.readouterr().out
    assert '"status": "unavailable"' in output
    assert '"code": "ffmpeg_unavailable"' in output


def test_server_cli_runtime_flags_map_to_validated_config(tmp_path: Path) -> None:
    args = cli_module.build_parser().parse_args(
        [
            "server",
            "--profile",
            "balanced",
            "--model",
            "medium",
            "--preload-model",
            "--strict-runtime",
        ]
    )
    config = replace(
        AppConfig.from_env().merged_with_namespace(args),
        job_db_path=tmp_path / "jobs.sqlite3",
        asr_preflight_enabled=True,
    )

    config.validate()
    assert config.asr_model_preload is True
    assert config.asr_preflight_strict is True
    assert config.asr_preflight_enabled is True
    assert config.model_size == "medium"
