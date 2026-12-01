from __future__ import annotations

import json
import logging
import wave
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.core.config import AppConfig
from app.core.exceptions import MediaError
from app.core.models import AudioQualityReport, HardwareResources
from app.core.pipeline import LocalTranscriber
from app.core.resource_contract import ResourceUnavailableError
from app.ml.residency import ModelAdmissionError
from app.pipeline import PipelineContext, PipelineExecutor
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError
from app.pipeline.lifecycle import PipelineRunLifecycle
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages import ProbeStage
from app.pipeline.stages.artifacts import ProbeArtifact
from app.storage.manifest import ManifestStore, write_json


class _FaultStage(JsonPipelineStage[Exception, int]):
    stage_id = "fault"
    stage_version = "1"
    stage_label = "Fault injection"

    def fingerprint_payload(self, context, stage_input):
        return {"error": type(stage_input).__name__}

    def execute(self, context, stage_input):
        raise stage_input

    def encode(self, value):
        return {"value": value}

    def decode(self, payload):
        return payload["value"]


def _lifecycle(tmp_path, monkeypatch, ownership=lambda: True):
    closed = []
    monkeypatch.setattr("app.pipeline.lifecycle.release_torch_memory", lambda *_a, **_k: None)
    transcriber = SimpleNamespace(logger=logging.getLogger("test.finalization"), close=lambda: closed.append(True))
    lifecycle = PipelineRunLifecycle(transcriber)
    lifecycle.executor = PipelineExecutor(
        context=PipelineContext(
            execution_id="run", job_id=None, run_id=None,
            input_path=tmp_path / "source.wav", output_directory=tmp_path,
            logger=transcriber.logger, ownership_check=ownership,
        ),
        manifest_path=tmp_path / "pipeline_manifest.json",
        artifacts_directory=tmp_path / "pipeline_artifacts", input_fingerprint="source",
    )
    legacy = {"status": "running", "last_error": None, "chunks": [{"status": "running"}, {"status": "done"}], "final_files": {"old": "old.txt"}}
    store = ManifestStore(tmp_path / "manifest.json")
    store.save(legacy)
    lifecycle.bind_manifest(store, legacy)
    return lifecycle, closed


@pytest.mark.parametrize("error", [
    ModelAdmissionError("required=2458 MB, available=2432 MB"),
    ResourceUnavailableError("deadline"), ValueError("invalid output"),
    PipelineCancelledError("cancel"),
])
def test_stage_failure_is_terminal_in_both_manifests_and_progress(tmp_path, monkeypatch, error):
    lifecycle, closed = _lifecycle(tmp_path, monkeypatch)
    expected = "cancelled" if isinstance(error, PipelineCancelledError) else "failed"
    with pytest.raises(type(error)) as caught, lifecycle:
        lifecycle.executor.run(_FaultStage(), error)
    assert caught.value is error
    typed = json.loads((tmp_path / "pipeline_manifest.json").read_bytes())
    legacy = json.loads((tmp_path / "manifest.json").read_bytes())
    assert typed["status"] == typed["progress"]["state"] == legacy["status"] == expected
    assert typed["last_error"] == legacy["last_error"]
    assert typed["stages"]["fault"]["status"] == expected
    assert legacy["chunks"][0]["status"] == expected
    assert legacy["chunks"][1]["status"] == "done"
    assert "final_files" not in legacy
    assert list((tmp_path / "pipeline_artifacts").iterdir()) == []
    assert closed == [True]


def test_keyboard_interrupt_records_cancelled_without_masking_interrupt(tmp_path, monkeypatch):
    lifecycle, closed = _lifecycle(tmp_path, monkeypatch)
    with pytest.raises(KeyboardInterrupt), lifecycle:
        raise KeyboardInterrupt()
    typed = json.loads((tmp_path / "pipeline_manifest.json").read_bytes())
    legacy = json.loads((tmp_path / "manifest.json").read_bytes())
    assert typed["status"] == typed["progress"]["state"] == legacy["status"] == "cancelled"
    assert closed == [True]


@pytest.mark.parametrize("original", [PipelineOwnershipLostError("revoked"), ValueError("late error")])
def test_revoked_owner_never_rewrites_either_manifest(tmp_path, monkeypatch, original):
    owned = [True]
    lifecycle, closed = _lifecycle(tmp_path, monkeypatch, lambda: owned[0])
    files = [tmp_path / "pipeline_manifest.json", tmp_path / "manifest.json"]
    before = [p.read_bytes() for p in files]
    with pytest.raises(PipelineOwnershipLostError), lifecycle:
        owned[0] = False
        raise original
    assert [p.read_bytes() for p in files] == before
    assert closed == [True]


@pytest.mark.parametrize("broken", ["typed", "legacy", "cleanup"])
def test_secondary_failure_never_replaces_original_error(tmp_path, monkeypatch, broken, caplog):
    lifecycle, _ = _lifecycle(tmp_path, monkeypatch)
    def fail(*_args):
        raise OSError("secondary failure")
    if broken == "typed":
        monkeypatch.setattr(lifecycle.executor, "fail_run", fail)
    elif broken == "legacy":
        monkeypatch.setattr(lifecycle.store, "save", fail)
    else:
        lifecycle.transcriber.close = fail
    primary = ModelAdmissionError("primary denial")
    with pytest.raises(ModelAdmissionError) as caught, lifecycle:
        raise primary
    assert caught.value is primary
    assert "secondary failure" in caplog.text


def _pipeline_fixture(tmp_path, monkeypatch):
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 32000)
    config = replace(
        AppConfig.from_env(), profile="balanced", model_size="tiny", device="cpu",
        compute_type="int8", execution_resource_mode="enforce", smart_audio_prep=False,
        vad_filter=False, resume=False, output_dir=tmp_path / "output", log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp", job_db_path=tmp_path / "jobs.sqlite3", explicit_overrides=(),
    )
    monkeypatch.setattr("app.pipeline.runner.check_ffmpeg", lambda: None)
    monkeypatch.setattr("app.pipeline.runner.get_media_duration_seconds", lambda _path: 2.0)
    monkeypatch.setattr("app.pipeline.lifecycle.release_torch_memory", lambda *_a, **_k: None)
    monkeypatch.setattr("app.core.pipeline.detect_runtime_resources", lambda _logger: HardwareResources(
        cpu_count=4, available_ram_bytes=8 * 1024**3, cuda_available=False,
        cuda_device_count=0, supported_compute_types={"cpu": ["int8"]},
    ))
    monkeypatch.setattr("app.core.pipeline.get_global_model_manager", lambda: SimpleNamespace(configure_from_app=lambda *_a: None))
    monkeypatch.setattr(LocalTranscriber, "_assess_resources", lambda *_a, **_k: None)
    def probe(_self, _context, stage_input):
        return ProbeArtifact(media_kind="audio", duration_seconds=2.0, audio_quality=AudioQualityReport(duration_seconds=2.0).to_dict(), output_directory=str(stage_input.output_directory))
    monkeypatch.setattr(ProbeStage, "execute", probe)
    transcriber = LocalTranscriber(config, logging.getLogger("test.pipeline-terminal"))
    return source, transcriber


@pytest.mark.parametrize("error", [ModelAdmissionError("RAM budget"), PipelineCancelledError("cancel before model"), ValueError("model corrupt")])
def test_real_runner_records_failure_before_first_chunk(tmp_path, monkeypatch, error):
    source, transcriber = _pipeline_fixture(tmp_path, monkeypatch)
    def deny(*_a, **_k):
        raise error
    monkeypatch.setattr("app.core.pipeline.build_asr_engine", deny)
    with pytest.raises(type(error)) as caught:
        transcriber.transcribe_file(source)
    assert caught.value is error
    directory = next(transcriber.config.output_dir.iterdir())
    typed = json.loads((directory / "pipeline_manifest.json").read_bytes())
    legacy = json.loads((directory / "manifest.json").read_bytes())
    expected = "cancelled" if isinstance(error, PipelineCancelledError) else "failed"
    assert typed["status"] == typed["progress"]["state"] == legacy["status"] == expected
    assert typed["last_error"] == legacy["last_error"]
    assert not (directory / "final_transcript.json").exists()
    assert not (directory / "source.txt").exists()
    assert transcriber.engine is None


def test_early_probe_failure_finalizes_typed_state_and_preserves_old_legacy(tmp_path, monkeypatch):
    source, transcriber = _pipeline_fixture(tmp_path, monkeypatch)
    from app.media.file_utils import build_output_paths
    paths = build_output_paths(transcriber.config.output_dir, source)
    write_json(paths.manifest_path, {"status": "done", "execution_id": "old"})
    old = paths.manifest_path.read_bytes()
    def fail(*_a):
        raise MediaError("probe refused")
    monkeypatch.setattr(ProbeStage, "execute", fail)
    with pytest.raises(MediaError, match="probe refused"):
        transcriber.transcribe_file(source)
    typed = json.loads((paths.base_dir / "pipeline_manifest.json").read_bytes())
    assert typed["status"] == typed["progress"]["state"] == "failed"
    assert paths.manifest_path.read_bytes() == old


def test_pre_workspace_failure_still_releases_transcriber(monkeypatch, tmp_path):
    from app.pipeline.runner import TypedPipelineRunner
    closed = []
    transcriber = SimpleNamespace(logger=logging.getLogger("test.early"), close=lambda: closed.append(True), _emit_event=lambda *_a: None)
    monkeypatch.setattr("app.pipeline.lifecycle.release_torch_memory", lambda *_a, **_k: None)
    def fail():
        raise MediaError("ffmpeg missing")
    monkeypatch.setattr("app.pipeline.runner.check_ffmpeg", fail)
    with pytest.raises(MediaError, match="ffmpeg missing"):
        TypedPipelineRunner(transcriber).run(tmp_path / "source.wav")
    assert closed == [True]


def test_retry_resets_terminal_progress_and_timestamp_before_any_stage(tmp_path, monkeypatch):
    lifecycle, _ = _lifecycle(tmp_path, monkeypatch)
    lifecycle.executor.fail_run(ModelAdmissionError("old refusal"))
    again = PipelineExecutor(
        context=replace(lifecycle.executor.context, execution_id="retry"),
        manifest_path=tmp_path / "pipeline_manifest.json",
        artifacts_directory=tmp_path / "pipeline_artifacts", input_fingerprint="source",
    )
    assert again.manifest["status"] == again.manifest["progress"]["state"] == "running"
    assert again.manifest["last_error"] is None
    assert "completed_at_utc" not in again.manifest


def test_cleanup_failure_after_completion_is_not_left_as_success(tmp_path, monkeypatch):
    lifecycle, _ = _lifecycle(tmp_path, monkeypatch)
    def fail():
        raise RuntimeError("lease release failed")
    lifecycle.transcriber.close = fail
    with pytest.raises(RuntimeError, match="lease release failed"), lifecycle:
        lifecycle.executor.complete_run()
        lifecycle.manifest["status"] = "done"
        lifecycle.store.save(lifecycle.manifest)
    typed = json.loads((tmp_path / "pipeline_manifest.json").read_bytes())
    legacy = json.loads((tmp_path / "manifest.json").read_bytes())
    assert typed["status"] == typed["progress"]["state"] == legacy["status"] == "failed"
    assert "lease release failed" in typed["last_error"]
