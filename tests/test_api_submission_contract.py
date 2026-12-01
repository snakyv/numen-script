from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

from app.api.errors import ApiContractError
from app.api.server import create_app
from app.api.submission import SubmissionService, normalize_upload_filename
from app.api.transcription_compat import (
    ensure_sync_worker_available,
    wait_for_completed_transcription,
)
from app.core.config import AppConfig
from app.core.exceptions import MediaDependencyError, MediaError
from app.storage.artifact_store import ArtifactStore
from app.storage.repository import WebJob, utc_now
from app.worker import local_worker as worker_module
from app.worker.local_worker import WorkerConfig
from app.worker.supervisor import WorkerSupervisor


def _config(tmp_path: Path, **updates: Any) -> AppConfig:
    values: dict[str, Any] = {
        "output_dir": tmp_path / "output",
        "log_dir": tmp_path / "logs",
        "temp_dir": tmp_path / "temp",
        "job_db_path": tmp_path / "db" / "jobs.sqlite3",
        "job_gc_enabled": False,
        # API contract tests use fake transcribers and must never inherit a
        # production preload setting from the developer's local .env file.
        "asr_model_preload": False,
        "api_transcription_wait_timeout_seconds": 2.0,
        "api_transcription_poll_interval_seconds": 0.05,
    }
    values.update(updates)
    return replace(AppConfig.from_env(), **values)


def test_api_contract_config_disables_environment_model_preload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ASR_MODEL_PRELOAD", "true")

    assert _config(tmp_path).asr_model_preload is False


def _upload(filename: str | None, payload: bytes = b"RIFF-audio") -> UploadFile:
    return UploadFile(
        BytesIO(payload),
        filename=filename,
        headers=Headers({"content-type": "audio/wav"}),
    )


def _job(job_id: str, *, status: str = "queued", result: dict[str, Any] | None = None) -> WebJob:
    now = utc_now()
    return WebJob(
        id=job_id,
        status=status,
        original_filename="sample.wav",
        uploaded_path="sample.wav",
        created_at=now,
        updated_at=now,
        result=result,
    )


class MemoryRepository:
    def __init__(self, *, fail_create: Exception | None = None) -> None:
        self.jobs: dict[str, WebJob] = {}
        self.fail_create = fail_create
        self._lock = threading.Lock()

    def create(self, job: WebJob) -> WebJob:
        if self.fail_create is not None:
            raise self.fail_create
        with self._lock:
            self.jobs[job.id] = job
        return job

    def get(self, job_id: str) -> WebJob | None:
        with self._lock:
            return self.jobs.get(job_id)


def _service(
    tmp_path: Path,
    repository: MemoryRepository,
    *,
    probe=None,
    max_upload_bytes: int = 1024 * 1024,
    max_duration_seconds: int = 60,
) -> SubmissionService:
    return SubmissionService(
        upload_root=tmp_path / "uploads",
        repository=repository,  # type: ignore[arg-type]
        max_upload_bytes=max_upload_bytes,
        max_media_duration_seconds=max_duration_seconds,
        duration_probe=probe or (lambda _path: 1.0),
        job_id_factory=lambda: "a" * 32,
    )


def _run_submit(
    service: SubmissionService,
    upload: UploadFile | None,
    config: AppConfig,
):
    return asyncio.run(service.submit(upload, config=config))


def _assert_empty_upload_root(tmp_path: Path) -> None:
    root = tmp_path / "uploads"
    assert not root.exists() or not any(root.iterdir())


def test_submission_streams_hashes_and_persists_one_durable_job(tmp_path: Path) -> None:
    repository = MemoryRepository()
    config = _config(tmp_path)
    payload = b"RIFF-contract-audio"
    submitted = _run_submit(_service(tmp_path, repository), _upload("sample.wav", payload), config)

    assert submitted.upload_size_bytes == len(payload)
    assert submitted.upload_sha256 == hashlib.sha256(payload).hexdigest()
    assert submitted.job.settings["upload_sha256"] == submitted.upload_sha256
    assert submitted.job.settings["media_duration_seconds"] == 1.0
    assert submitted.job.settings["config_overrides"]["profile"] == config.profile
    assert Path(submitted.job.uploaded_path).read_bytes() == payload
    assert Path(submitted.job.uploaded_path).is_relative_to((tmp_path / "uploads").resolve())
    assert repository.jobs == {submitted.job.id: submitted.job}


def test_api_wait_configuration_is_loaded_and_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_TRANSCRIPTION_WAIT_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("API_TRANSCRIPTION_POLL_INTERVAL_SECONDS", "0.1")
    config = AppConfig.from_env()
    config.validate()
    assert config.api_transcription_wait_timeout_seconds == 30.0
    assert config.api_transcription_poll_interval_seconds == 0.1

    invalid = replace(
        config,
        api_transcription_wait_timeout_seconds=1.0,
        api_transcription_poll_interval_seconds=1.0,
    )
    with pytest.raises(ValueError, match="must be smaller"):
        invalid.validate()


@pytest.mark.parametrize(
    ("unsafe_name", "expected"),
    [
        ("../../audio.wav", "audio.wav"),
        (r"..\..\audio.wav", "audio.wav"),
        (r"C:\Users\person\audio.wav", "audio.wav"),
        ("/var/tmp/audio.wav", "audio.wav"),
        ("CON.wav", "_CON.wav"),
        ("COM1.recording.wav", "_COM1.recording.wav"),
        ("recording.mpga", "recording.mpga"),
    ],
)
def test_filename_normalization_is_cross_platform_and_portable(
    unsafe_name: str,
    expected: str,
) -> None:
    assert normalize_upload_filename(unsafe_name) == expected


@pytest.mark.parametrize(
    ("filename", "status_code", "code"),
    [
        ("payload.exe", 415, "unsupported_media_type"),
        ("x" * 181 + ".wav", 400, "filename_too_long"),
        ("...", 400, "invalid_filename"),
    ],
)
def test_filename_contract_rejects_invalid_values(
    filename: str,
    status_code: int,
    code: str,
) -> None:
    with pytest.raises(ApiContractError) as raised:
        normalize_upload_filename(filename)
    assert raised.value.status_code == status_code
    assert raised.value.code == code


@pytest.mark.parametrize(
    ("payload", "max_bytes", "status_code", "code"),
    [
        (b"", 16, 422, "empty_file"),
        (b"12345", 4, 413, "payload_too_large"),
    ],
)
def test_failed_stream_validation_removes_partial_job_directory(
    tmp_path: Path,
    payload: bytes,
    max_bytes: int,
    status_code: int,
    code: str,
) -> None:
    service = _service(tmp_path, MemoryRepository(), max_upload_bytes=max_bytes)
    with pytest.raises(ApiContractError) as raised:
        _run_submit(service, _upload("sample.wav", payload), _config(tmp_path))
    assert raised.value.status_code == status_code
    assert raised.value.code == code
    _assert_empty_upload_root(tmp_path)


@pytest.mark.parametrize(
    ("probe_error", "status_code", "code"),
    [
        (MediaError("private invalid media detail"), 422, "invalid_media"),
        (MediaDependencyError("private executable path"), 503, "media_dependency_unavailable"),
    ],
)
def test_probe_failures_are_sanitized_and_cleanup_upload(
    tmp_path: Path,
    probe_error: Exception,
    status_code: int,
    code: str,
) -> None:
    def fail_probe(_path: Path) -> float:
        raise probe_error

    service = _service(tmp_path, MemoryRepository(), probe=fail_probe)
    with pytest.raises(ApiContractError) as raised:
        _run_submit(service, _upload("sample.wav"), _config(tmp_path))
    assert raised.value.status_code == status_code
    assert raised.value.code == code
    assert "private" not in raised.value.message
    _assert_empty_upload_root(tmp_path)


@pytest.mark.parametrize(
    ("duration", "code"),
    [
        (0.0, "invalid_media_duration"),
        (float("nan"), "invalid_media_duration"),
        (61.0, "media_too_long"),
    ],
)
def test_duration_contract_is_fail_closed_and_cleans_up(
    tmp_path: Path,
    duration: float,
    code: str,
) -> None:
    service = _service(tmp_path, MemoryRepository(), probe=lambda _path: duration)
    with pytest.raises(ApiContractError) as raised:
        _run_submit(service, _upload("sample.wav"), _config(tmp_path))
    assert raised.value.status_code == 422
    assert raised.value.code == code
    _assert_empty_upload_root(tmp_path)


def test_repository_failure_returns_generic_500_and_removes_upload(tmp_path: Path) -> None:
    private_path = tmp_path / "private" / "jobs.sqlite3"
    repository = MemoryRepository(fail_create=RuntimeError(f"database failed at {private_path}"))
    service = _service(tmp_path, repository)

    with pytest.raises(ApiContractError) as raised:
        _run_submit(service, _upload("sample.wav"), _config(tmp_path))

    assert raised.value.status_code == 500
    assert raised.value.code == "submission_failed"
    assert str(private_path) not in raised.value.message
    _assert_empty_upload_root(tmp_path)


def test_ffprobe_work_is_offloaded_from_event_loop(tmp_path: Path) -> None:
    def slow_probe(_path: Path) -> float:
        time.sleep(0.15)
        return 1.0

    service = _service(tmp_path, MemoryRepository(), probe=slow_probe)

    async def scenario():
        submission = asyncio.create_task(
            service.submit(_upload("sample.wav"), config=_config(tmp_path))
        )
        await asyncio.sleep(0.03)
        assert submission.done() is False
        return await submission

    submitted = asyncio.run(scenario())
    assert submitted.job.status == "queued"


def test_api_transcribe_has_strict_202_contract_and_recovery_headers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import submission as submission_module

    monkeypatch.setattr(submission_module, "get_media_duration_seconds", lambda _path: 1.0)
    app = create_app(_config(tmp_path))

    with TestClient(app) as client:
        response = client.post(
            "/api/transcribe",
            files={"file": ("sample.wav", b"RIFF-api", "audio/wav")},
        )

        assert response.status_code == 202
        assert set(response.json()) == {
            "job_id",
            "status",
            "status_url",
            "result_url",
            "events_url",
            "job_url",
            "media_url",
        }
        job_id = response.json()["job_id"]
        assert response.headers["location"] == f"/api/jobs/{job_id}"
        assert response.headers["retry-after"] == "1"
        stored = app.state.job_repository.get(job_id)
        assert stored is not None
        assert stored.settings["upload_sha256"] == hashlib.sha256(b"RIFF-api").hexdigest()

    response_schema = app.openapi()["paths"]["/api/transcribe"]["post"]["responses"]["202"]["content"][
        "application/json"
    ]["schema"]
    assert response_schema["$ref"].endswith("/TranscriptionAcceptedResponse")


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://example.test"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "same-site"},
        {"Sec-Fetch-Site": "cross-site"},
    ],
)
def test_browser_request_from_another_origin_cannot_submit_job(
    tmp_path: Path,
    headers: dict[str, str],
) -> None:
    with TestClient(create_app(_config(tmp_path))) as client:
        response = client.post(
            "/api/transcribe",
            headers=headers,
            files={"file": ("sample.wav", b"RIFF-api", "audio/wav")},
        )

        assert response.status_code == 403
        assert response.json()["error"]["code"] == "cross_origin_request"
        assert client.get("/api/jobs").json() == {"jobs": []}


def test_same_origin_browser_can_submit_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.api.submission.get_media_duration_seconds", lambda _path: 1.0)
    with TestClient(create_app(_config(tmp_path)), base_url="http://localhost:8765") as client:
        response = client.post(
            "/api/transcribe",
            headers={"Origin": "http://localhost:8765"},
            files={"file": ("sample.wav", b"RIFF-api", "audio/wav")},
        )

        assert response.status_code == 202
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_async_result_projection_redacts_recursive_filesystem_metadata(
    tmp_path: Path,
) -> None:
    private_windows_root = r"C:\Users\person\Numen\.temp"
    private_posix_root = "/srv/numen/private"
    result = {
        "input_file": rf"{private_windows_root}\browser_preview.mp3",
        "prepared_audio_path": rf"{private_windows_root}\prepared.wav",
        "browser_media_path": rf"{private_windows_root}\browser_preview.mp3",
        "settings": {
            "manifest_path": rf"{private_windows_root}\manifest.json",
            "output_dir": rf"{private_windows_root}\output",
            "nested": {
                "source_file": f"{private_posix_root}/source.wav",
                "output_files": {
                    "json": f"{private_posix_root}/result.json",
                },
            },
            "public_setting": "balanced",
        },
        "audio_preparation": {
            "source_path": f"{private_posix_root}/source.wav",
            "prepared_audio_path": f"{private_posix_root}/prepared.wav",
            "used_for_transcription": True,
        },
        "segments": [{"id": 0, "text": "Visible transcript."}],
    }
    app = create_app(_config(tmp_path))

    with TestClient(app) as client:
        stored = _job("public-result", status="completed", result=result)
        app.state.job_repository.create(stored)
        response = client.get("/api/jobs/public-result/result")

    assert response.status_code == 200
    payload = response.json()
    assert payload["input_file"] == "sample.wav"
    assert payload["media_url"] == "/api/jobs/public-result/media"
    assert payload["prepared_audio_path"] is None
    assert payload["browser_media_path"] is None
    assert payload["settings"]["manifest_path"] is None
    assert payload["settings"]["output_dir"] is None
    assert payload["settings"]["nested"]["source_file"] is None
    assert payload["settings"]["nested"]["output_files"] == {}
    assert payload["audio_preparation"]["source_path"] is None
    assert payload["audio_preparation"]["prepared_audio_path"] is None
    assert payload["settings"]["public_setting"] == "balanced"
    assert payload["segments"][0]["text"] == "Visible transcript."
    serialized = response.text
    assert private_windows_root not in serialized
    assert private_posix_root not in serialized


def test_api_upload_size_limit_returns_413_and_no_orphan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import submission as submission_module

    monkeypatch.setattr(submission_module, "get_media_duration_seconds", lambda _path: 1.0)
    max_bytes = 1024 * 1024
    app = create_app(_config(tmp_path, max_upload_bytes=max_bytes))

    with TestClient(app) as client:
        response = client.post(
            "/api/transcribe",
            files={"file": ("large.wav", b"x" * (max_bytes + 1), "audio/wav")},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
    upload_root = tmp_path / "temp" / "web_uploads"
    assert not upload_root.exists() or not any(upload_root.iterdir())


@pytest.mark.parametrize(
    ("probe_error", "status_code", "code"),
    [
        (MediaDependencyError("private ffprobe detail"), 503, "media_dependency_unavailable"),
        (MediaError("private corrupt-media detail"), 422, "invalid_media"),
    ],
)
def test_api_maps_probe_failures_without_exposing_internal_detail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe_error: Exception,
    status_code: int,
    code: str,
) -> None:
    from app.api import submission as submission_module

    def fail_probe(_path: Path) -> float:
        raise probe_error

    monkeypatch.setattr(submission_module, "get_media_duration_seconds", fail_probe)
    app = create_app(_config(tmp_path))

    with TestClient(app) as client:
        response = client.post(
            "/api/transcribe",
            files={"file": ("sample.wav", b"RIFF-invalid", "audio/wav")},
        )

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code
    assert "private" not in response.text


def test_api_repository_failure_is_generic_and_cleans_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import submission as submission_module

    monkeypatch.setattr(submission_module, "get_media_duration_seconds", lambda _path: 1.0)
    app = create_app(_config(tmp_path))
    private_path = tmp_path / "private" / "jobs.sqlite3"

    def fail_create(_job: WebJob) -> WebJob:
        raise RuntimeError(f"SQLite failed at {private_path}")

    monkeypatch.setattr(app.state.submission_service.repository, "create", fail_create)
    with TestClient(app) as client:
        response = client.post(
            "/api/transcribe",
            files={"file": ("sample.wav", b"RIFF-api", "audio/wav")},
        )

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "submission_failed"
    assert str(private_path) not in response.text
    upload_root = tmp_path / "temp" / "web_uploads"
    assert not upload_root.exists() or not any(upload_root.iterdir())


def test_missing_file_and_unsupported_extension_return_structured_4xx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import submission as submission_module

    monkeypatch.setattr(submission_module, "get_media_duration_seconds", lambda _path: 1.0)
    app = create_app(_config(tmp_path))

    with TestClient(app) as client:
        missing = client.post("/api/transcribe")
        unsupported = client.post(
            "/api/transcribe",
            files={"file": ("malware.exe", b"payload", "application/octet-stream")},
        )

    assert missing.status_code == 400
    assert missing.json()["error"]["code"] == "file_required"
    assert unsupported.status_code == 415
    assert unsupported.json() == {
        "error": {
            "code": "unsupported_media_type",
            "message": "The uploaded file extension is not supported.",
            "type": "invalid_request_error",
            "param": "file",
        }
    }
    assert not (tmp_path / "temp" / "web_uploads").exists()


def test_html_and_json_upload_paths_share_identical_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import submission as submission_module

    monkeypatch.setattr(submission_module, "get_media_duration_seconds", lambda _path: 1.0)
    app = create_app(_config(tmp_path))

    with TestClient(app) as client:
        json_response = client.post(
            "/upload",
            files={"file": ("bad.exe", b"payload", "application/octet-stream")},
            headers={"Accept": "application/json"},
        )
        html_response = client.post(
            "/upload",
            files={"file": ("bad.exe", b"payload", "application/octet-stream")},
            headers={"Accept": "text/html"},
        )

    assert json_response.status_code == 415
    assert json_response.json()["error"]["code"] == "unsupported_media_type"
    assert html_response.status_code == 415
    assert "The uploaded file extension is not supported." in html_response.text


def test_invalid_media_response_never_leaks_ffprobe_or_filesystem_details(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import submission as submission_module

    private_detail = str(tmp_path / "private-recording.wav")

    def invalid(_path: Path) -> float:
        raise MediaError(f"ffprobe failed for {private_detail}")

    monkeypatch.setattr(submission_module, "get_media_duration_seconds", invalid)
    app = create_app(_config(tmp_path))

    with TestClient(app) as client:
        response = client.post(
            "/api/transcribe",
            files={"file": ("sample.wav", b"not-media", "audio/wav")},
        )

    assert response.status_code == 422
    serialized = response.text
    assert private_detail not in serialized
    assert "ffprobe failed" not in serialized
    assert response.json()["error"]["code"] == "invalid_media"
    upload_root = tmp_path / "temp" / "web_uploads"
    assert not upload_root.exists() or not any(upload_root.iterdir())


def _install_compatibility_transcriber(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    captured_configs: list[AppConfig],
) -> None:
    exported = tmp_path / "fake-transcript.txt"
    exported.write_text("Hello world.\nSecond line.", encoding="utf-8")

    class FakeResult:
        pipeline_telemetry = None
        profile_name = "balanced"
        detected_language = "en"
        device = "cpu"
        settings = {"engine": "standard"}

        def to_dict(self) -> dict[str, Any]:
            return {
                "input_file": "sample.wav",
                "source_stem": "sample",
                "total_duration": 2.0,
                "detected_language": "en",
                "language_probability": 0.99,
                "profile_name": "balanced",
                "model_size": "large-v3",
                "device": "cpu",
                "compute_type": "int8",
                "created_at_utc": "2026-07-29T00:00:00+00:00",
                "settings": {"engine": "standard"},
                "segments": [
                    {
                        "id": 0,
                        "start": 0.0,
                        "end": 1.0,
                        "text": "Hello world.",
                        "avg_logprob": -0.1,
                        "compression_ratio": 1.1,
                        "no_speech_prob": 0.01,
                    },
                    {
                        "id": 1,
                        "start": 1.0,
                        "end": 2.0,
                        "text": "Second line.",
                        "avg_logprob": -0.2,
                        "compression_ratio": 1.2,
                        "no_speech_prob": 0.02,
                    },
                ],
            }

    class FakeTranscriber:
        def __init__(
            self,
            config: AppConfig,
            _logger: object,
            *,
            event_callback: object = None,
            plan_callback: object = None,
            execution_id: str | None = None,
            cancellation_check: object = None,
        ) -> None:
            captured_configs.append(config)

        def transcribe_file(self, _input_path: Path):
            return FakeResult(), {"txt": exported}

    monkeypatch.setattr(worker_module, "LocalTranscriber", FakeTranscriber)


def _supervisor_factory(config: AppConfig) -> WorkerSupervisor:
    return WorkerSupervisor(
        config,
        worker_config=WorkerConfig(
            worker_id="api-contract-worker",
            poll_interval_seconds=0.01,
            stale_scan_interval_seconds=0.01,
        ),
    )


def test_v1_transcriptions_returns_completed_results_in_all_supported_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import submission as submission_module

    captured_configs: list[AppConfig] = []
    _install_compatibility_transcriber(monkeypatch, tmp_path, captured_configs)
    monkeypatch.setattr(submission_module, "get_media_duration_seconds", lambda _path: 2.0)
    app = create_app(
        _config(
            tmp_path,
            # This test validates successful response formatting, not timeout
            # behavior. A cold Windows runner can spend more than two seconds
            # starting its first worker/SQLite path even though the fake
            # transcription itself completes successfully. The dedicated
            # timeout test below keeps its explicit one-second deadline.
            api_transcription_wait_timeout_seconds=10.0,
        ),
        embedded_worker=True,
        worker_supervisor_factory=_supervisor_factory,
    )

    with TestClient(app) as client:
        responses = {}
        for response_format in ("json", "text", "verbose_json", "srt", "vtt"):
            responses[response_format] = client.post(
                "/v1/audio/transcriptions",
                files={"file": (f"{response_format}.wav", b"RIFF-audio", "audio/wav")},
                data={
                    "model": "whisper-1",
                    "response_format": response_format,
                    "language": "en",
                    "prompt": "Numen terminology",
                    "temperature": "0.2",
                },
            )

    unexpected_responses = {
        response_format: {
            "status_code": response.status_code,
            "body": response.text[:500],
        }
        for response_format, response in responses.items()
        if response.status_code != 200
    }
    assert not unexpected_responses, unexpected_responses
    assert responses["json"].json() == {"text": "Hello world. Second line."}
    assert responses["text"].text == "Hello world. Second line."
    assert responses["verbose_json"].json()["duration"] == 2.0
    assert responses["verbose_json"].json()["segments"][1]["text"] == "Second line."
    assert "00:00:00,000 --> 00:00:01,000" in responses["srt"].text
    assert responses["vtt"].text.startswith("WEBVTT")
    assert all(
        response.headers["x-numen-compatibility-mode"] == "whisper-1-subset"
        for response in responses.values()
    )
    assert all(response.headers["x-numen-job-id"] for response in responses.values())
    assert len(captured_configs) == 5
    assert all(config.language == "en" for config in captured_configs)
    assert all(config.initial_prompt == "Numen terminology" for config in captured_configs)
    assert all(config.temperature == 0.2 for config in captured_configs)


@pytest.mark.parametrize(
    ("data", "code"),
    [
        ({}, "model_required"),
        ({"model": "unknown"}, "model_not_supported"),
        ({"model": "whisper-1", "response_format": "xml"}, "response_format_not_supported"),
        ({"model": "whisper-1", "language": "english"}, "invalid_language"),
        ({"model": "whisper-1", "temperature": "2"}, "invalid_temperature"),
    ],
)
def test_v1_rejects_unsupported_contract_values_before_creating_job(
    tmp_path: Path,
    data: dict[str, str],
    code: str,
) -> None:
    app = create_app(_config(tmp_path))
    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"RIFF-audio", "audio/wav")},
            data=data,
        )
        assert app.state.job_repository.list() == []

    assert response.status_code == 400
    assert response.json()["error"]["code"] == code


def test_v1_timeout_keeps_durable_job_and_returns_recovery_location(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import submission as submission_module

    monkeypatch.setattr(submission_module, "get_media_duration_seconds", lambda _path: 1.0)
    config = _config(
        tmp_path,
        api_transcription_wait_timeout_seconds=1.0,
        api_transcription_poll_interval_seconds=0.05,
    )
    app = create_app(config)

    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"RIFF-timeout", "audio/wav")},
            data={"model": "whisper-1"},
        )
        payload = response.json()
        job = app.state.job_repository.get(payload["job_id"])

    assert response.status_code == 504
    assert payload["error"]["code"] == "transcription_timeout"
    assert payload["status_url"] == f"/api/jobs/{payload['job_id']}"
    assert response.headers["location"] == payload["status_url"]
    assert response.headers["x-numen-job-id"] == payload["job_id"]
    assert response.headers["retry-after"] == "1"
    assert job is not None
    assert job.status == "queued"
    assert Path(job.uploaded_path).exists()


@pytest.mark.parametrize(
    ("status", "http_status", "code"),
    [
        ("failed", 500, "transcription_failed"),
        ("cancelled", 409, "transcription_cancelled"),
    ],
)
def test_terminal_worker_outcomes_map_to_stable_public_errors(
    tmp_path: Path,
    status: str,
    http_status: int,
    code: str,
) -> None:
    repository = MemoryRepository()
    repository.jobs["b" * 32] = _job("b" * 32, status=status)

    with pytest.raises(ApiContractError) as raised:
        asyncio.run(
            wait_for_completed_transcription(
                repository=repository,  # type: ignore[arg-type]
                artifact_store=ArtifactStore(tmp_path / "artifacts"),
                job_id="b" * 32,
                timeout_seconds=0.1,
                poll_interval_seconds=0.01,
            )
        )

    assert raised.value.status_code == http_status
    assert raised.value.code == code
    assert raised.value.job_id == "b" * 32


def test_status_repository_failure_is_wrapped_without_private_details(tmp_path: Path) -> None:
    class FailingRepository:
        def get(self, _job_id: str) -> WebJob | None:
            raise RuntimeError(f"database unavailable at {tmp_path / 'private.sqlite3'}")

    with pytest.raises(ApiContractError) as raised:
        asyncio.run(
            wait_for_completed_transcription(
                repository=FailingRepository(),  # type: ignore[arg-type]
                artifact_store=ArtifactStore(tmp_path / "artifacts"),
                job_id="c" * 32,
                timeout_seconds=0.1,
                poll_interval_seconds=0.01,
            )
        )

    assert raised.value.status_code == 500
    assert raised.value.code == "transcription_status_unavailable"
    assert str(tmp_path) not in raised.value.message
    assert raised.value.status_url == f"/api/jobs/{'c' * 32}"


def test_sync_worker_guard_rejects_failed_embedded_runtime_but_not_external_mode() -> None:
    with pytest.raises(ApiContractError) as raised:
        ensure_sync_worker_available(
            {
                "mode": "embedded",
                "state": "failed",
                "alive": False,
            }
        )
    assert raised.value.status_code == 503
    assert raised.value.code == "worker_unavailable"

    ensure_sync_worker_available(
        {
            "mode": "external",
            "state": "stopped",
            "alive": False,
        }
    )


def test_upload_javascript_reads_structured_error_message() -> None:
    javascript = (
        Path(__file__).resolve().parents[1] / "static" / "js" / "upload.js"
    ).read_text(encoding="utf-8")
    assert 'typeof payload.error === "string"' in javascript
    assert "payload.error?.message" in javascript
