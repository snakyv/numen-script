from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from app.alignment.whisperx_aligner import WhisperXAligner
from app.core.exceptions import MediaDependencyError, MediaError
from app.core.models import TranscriptSegment
from app.core.resource_contract import ResourceUnavailableError
from app.diarization.pyannote_diarizer import PyannoteDiarizer
from app.media import probe
from app.ml.residency import ModelAdmissionError, ModelResidencyManager
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError


@pytest.mark.parametrize(
    "error_type", [ResourceUnavailableError, PipelineCancelledError, PipelineOwnershipLostError],
)
def test_alignment_checks_after_model_load_before_waveform_and_releases_lease(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error_type: type[Exception],
) -> None:
    module = ModuleType("whisperx")
    calls: list[str] = []
    module.load_align_model = lambda **_: (object(), {})  # type: ignore[attr-defined]
    module.align = lambda *_a, **_k: calls.append("align")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whisperx", module)
    manager = ModelResidencyManager()

    def deny() -> None:
        assert len(manager.snapshot().resident_models) == 1
        raise error_type("denied")

    aligner = WhisperXAligner(residency_manager=manager, allocation_check=deny)
    with pytest.raises(error_type, match="denied"):
        aligner.align(
            tmp_path / "audio.wav",
            [TranscriptSegment(id=1, start=0, end=1, text="hello")], "en",
        )
    assert not calls
    manager.clear()
    assert not manager.snapshot().resident_models


def test_diarization_denial_does_not_load_full_waveform(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    package = ModuleType("pyannote")
    module = ModuleType("pyannote.audio")
    module.Pipeline = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyannote", package)
    monkeypatch.setitem(sys.modules, "pyannote.audio", module)
    manager = ModelResidencyManager()

    def deny() -> None:
        assert len(manager.snapshot().resident_models) == 1
        raise ResourceUnavailableError("denied")

    diarizer = PyannoteDiarizer(
        "hf_test_only", residency_manager=manager, allocation_check=deny,
    )
    monkeypatch.setattr(diarizer, "_load_resident_pipeline", object)
    calls: list[str] = []
    monkeypatch.setattr(diarizer, "_run_pipeline", lambda *_: calls.append("waveform"))
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture")
    with pytest.raises(ResourceUnavailableError):
        diarizer.diarize(audio)
    assert not calls
    manager.clear()
    assert not manager.snapshot().resident_models


@pytest.mark.parametrize("strict", [False, True])
def test_alignment_model_denial_preserves_legacy_optional_behavior_unless_enforced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, strict: bool,
) -> None:
    module = ModuleType("whisperx")
    loaded: list[bool] = []
    module.load_align_model = lambda **_: loaded.append(True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whisperx", module)
    manager = ModelResidencyManager(cpu_reserve_mb=0, host_memory_probe=lambda: 0)
    aligner = WhisperXAligner(residency_manager=manager, strict_resource_admission=strict)
    segments = [TranscriptSegment(id=1, start=0, end=1, text="hello")]
    if strict:
        with pytest.raises(ModelAdmissionError):
            aligner.align(tmp_path / "audio.wav", segments, "en")
    else:
        _, report = aligner.align(tmp_path / "audio.wav", segments, "en")
        assert report.status == "failed"
    assert not loaded


@pytest.mark.parametrize("value", ["NaN", "inf", "-inf", "-1", "0", "invalid"])
def test_duration_probe_rejects_invalid_values_with_finite_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str,
) -> None:
    timeouts: list[float | None] = []

    def run(_command: list[str], *, timeout_seconds: float | None = None):
        timeouts.append(timeout_seconds)
        return SimpleNamespace(stdout='{"format":{"duration":"' + value + '"}}')

    monkeypatch.setattr(probe, "run_command", run)
    with pytest.raises(MediaError):
        probe.get_media_duration_seconds(tmp_path / "audio.wav")
    assert timeouts == [30.0]


def test_real_subprocess_probe_timeout_is_bounded() -> None:
    started = time.monotonic()
    with pytest.raises(MediaDependencyError) as raised:
        probe.run_command(
            [sys.executable, "-c", "import time; time.sleep(60)"], timeout_seconds=0.1,
        )
    assert isinstance(raised.value.__cause__, subprocess.TimeoutExpired)
    assert time.monotonic() - started < 5