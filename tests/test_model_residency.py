from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from app.alignment.whisperx_aligner import WhisperXAligner
from app.core.models import TranscriptSegment
from app.diarization.pyannote_diarizer import PyannoteDiarizer
from app.ml.residency import (
    CudaProcessGuard,
    GpuSlotUnavailableError,
    ModelAdmissionError,
    ModelResidencyManager,
    ModelSpec,
)


def _spec(backend: str, identity: str) -> ModelSpec:
    return ModelSpec(
        backend=backend,
        identity=identity,
        device="cuda",
        estimated_mb=1_000,
        public_identity={"model": identity, "device": "cuda"},
    )


def test_cuda_lru_evicts_idle_model_before_next_backend_load() -> None:
    disposed: list[str] = []
    manager = ModelResidencyManager(
        max_cuda_items=1,
        reserve_mb=0,
        memory_probe=lambda _device: 8_000,
    )

    first = manager.acquire(
        _spec("faster-whisper", "medium"),
        loader=lambda: "asr-model",
        disposer=disposed.append,
    )
    first.release()
    second = manager.acquire(
        _spec("whisperx-alignment", "ru"),
        loader=lambda: "align-model",
        disposer=disposed.append,
    )

    snapshot = manager.snapshot()
    assert second.value == "align-model"
    assert disposed == ["asr-model"]
    assert [item.backend for item in snapshot.resident_models] == ["whisperx-alignment"]
    assert snapshot.evictions == 1
    assert snapshot.owner_pid is not None
    second.release()


def test_active_lease_cannot_be_evicted_by_another_cuda_stage() -> None:
    manager = ModelResidencyManager(
        max_cuda_items=1,
        reserve_mb=0,
        memory_probe=lambda _device: 8_000,
    )
    active = manager.acquire(_spec("faster-whisper", "medium"), loader=object)
    attempted = False

    def forbidden_loader() -> object:
        nonlocal attempted
        attempted = True
        return object()

    with pytest.raises(ModelAdmissionError, match="lease"):
        manager.acquire(
            _spec("pyannote-diarization", "community-1"),
            loader=forbidden_loader,
        )

    assert attempted is False
    assert manager.snapshot().admission_failures == 1
    active.release()


def test_gpu_slot_lock_serializes_independent_runtime_owners(tmp_path: Path) -> None:
    first = CudaProcessGuard(
        timeout_seconds=0.1,
        poll_interval_seconds=0.01,
        lock_directory=tmp_path,
    )
    second = CudaProcessGuard(
        timeout_seconds=0.05,
        poll_interval_seconds=0.01,
        lock_directory=tmp_path,
    )

    first.acquire("cuda")
    try:
        with pytest.raises(GpuSlotUnavailableError):
            second.acquire("cuda")
    finally:
        first.release()

    second.acquire("cuda")
    second.release()


def test_whisperx_languages_use_bounded_shared_residency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loaded_languages: list[str] = []
    whisperx = ModuleType("whisperx")

    def load_align_model(*, language_code: str, device: str):
        loaded_languages.append(language_code)
        return f"model-{language_code}", {"language": language_code, "device": device}

    whisperx.load_align_model = load_align_model  # type: ignore[attr-defined]
    whisperx.align = lambda *_args, **_kwargs: {  # type: ignore[attr-defined]
        "word_segments": [{"start": 0.0, "end": 0.4, "word": "hello", "score": 0.9}]
    }
    monkeypatch.setitem(sys.modules, "whisperx", whisperx)

    manager = ModelResidencyManager(
        max_cuda_items=1,
        reserve_mb=0,
        memory_probe=lambda _device: 8_000,
    )
    aligner = WhisperXAligner(device="cuda", residency_manager=manager)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")

    languages = ("ru", "en", "uk", "de", "fr")
    for language in languages:
        segments = [TranscriptSegment(id=1, start=0.0, end=1.0, text="hello")]
        aligned, report = aligner.align(audio, segments, language)
        assert report.status == "done"
        assert aligned[0].words[0].word == "hello"

    snapshot = manager.snapshot()
    assert loaded_languages == list(languages)
    assert len(snapshot.resident_models) == 1
    assert snapshot.resident_models[0].public_identity["language"] == "fr"
    assert snapshot.evictions == 4


def test_pyannote_pipeline_is_leased_and_token_never_enters_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loads = 0

    class FakeAnnotation:
        def itertracks(self, *, yield_label: bool):
            assert yield_label is True
            segment = SimpleNamespace(start=0.0, end=1.0)
            return iter(((segment, "track", "SPEAKER_00"),))

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, _model_id: str, **_kwargs: object):
            nonlocal loads
            loads += 1
            return cls()

        def to(self, _device: object) -> None:
            return

        def __call__(self, _audio: object, **_kwargs: object) -> FakeAnnotation:
            return FakeAnnotation()

    pyannote = ModuleType("pyannote")
    pyannote_audio = ModuleType("pyannote.audio")
    pyannote_audio.Pipeline = FakePipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyannote", pyannote)
    monkeypatch.setitem(sys.modules, "pyannote.audio", pyannote_audio)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(device=lambda value: value),
    )

    manager = ModelResidencyManager(
        max_cuda_items=1,
        reserve_mb=0,
        memory_probe=lambda _device: 8_000,
        logger=logging.getLogger("test.pyannote-residency"),
    )
    token = "hf_private_test_token"
    diarizer = PyannoteDiarizer(
        token,
        device="cuda",
        residency_manager=manager,
    )
    monkeypatch.setattr(
        diarizer,
        "_load_waveform_without_torchcodec",
        lambda _path: (object(), 16_000),
    )
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")

    first = diarizer.diarize(audio)
    second = diarizer.diarize(audio)
    payload = manager.snapshot().to_dict()

    assert [turn.speaker for turn in first] == ["SPEAKER_00"]
    assert [turn.speaker for turn in second] == ["SPEAKER_00"]
    assert loads == 1
    assert token not in str(payload)
    assert payload["resident_models"][0]["backend"] == "pyannote-diarization"
