from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import pytest

from app.asr.model_manager import FasterWhisperModelKey, FasterWhisperModelManager
from app.asr.model_source import (
    is_immutable_model_revision,
    is_model_content_digest,
    resolve_faster_whisper_model_source,
)
from app.evaluation.environment import calculate_model_identity


def test_hub_model_revision_is_forwarded_to_faster_whisper() -> None:
    revision = "0123456789abcdef0123456789abcdef01234567"

    source = resolve_faster_whisper_model_source(
        "large-v3",
        environ={"NUMEN_MODEL_REVISION": revision},
    )

    assert source.identifier == "large-v3"
    assert source.loader_revision == revision
    assert source.declared_revision == revision
    assert source.local_path is None
    assert is_immutable_model_revision(revision, local_model=False)
    assert not is_immutable_model_revision("main", local_model=False)
    assert not is_immutable_model_revision("release-tag", local_model=False)
    assert is_model_content_digest("a" * 64)
    assert not is_model_content_digest("not-a-content-digest")


def test_local_model_is_content_addressed_and_not_redownloaded(tmp_path) -> None:
    model = tmp_path / "converted-model"
    model.mkdir()

    source = resolve_faster_whisper_model_source(
        "large-v3",
        environ={
            "NUMEN_MODEL_PATH": str(model),
            "NUMEN_MODEL_REVISION": "internal-release-7",
        },
    )

    assert source.identifier == str(model.resolve())
    assert source.loader_revision is None
    assert source.declared_revision == "internal-release-7"
    assert source.local_path == model.resolve()
    assert is_immutable_model_revision("internal-release-7", local_model=True)

    alias = tmp_path / "model-alias"
    try:
        alias.symlink_to(model, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks are unavailable on this platform: {exc}")
    try:
        resolve_faster_whisper_model_source(
            "large-v3",
            environ={
                "NUMEN_MODEL_PATH": str(alias),
                "NUMEN_MODEL_REVISION": "internal-release-7",
            },
        )
    except ValueError as exc:
        assert "regular local CTranslate2 model directory" in str(exc)
    else:
        raise AssertionError("A symlinked model directory must fail closed.")


def test_model_manager_passes_exact_revision_to_library(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_model(identifier: str, **kwargs):
        captured["identifier"] = identifier
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=fake_model))
    revision = "0123456789abcdef0123456789abcdef01234567"
    key = FasterWhisperModelKey(
        model_size="large-v3",
        model_source="large-v3",
        model_revision=revision,
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        num_workers=1,
    )

    FasterWhisperModelManager._load_model(key, logging.getLogger("model-revision-test"))

    assert captured["identifier"] == "large-v3"
    assert captured["kwargs"] == {
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 2,
        "num_workers": 1,
        "revision": revision,
    }


def test_model_identity_includes_identifier_revision_and_local_content() -> None:
    packages = {"faster-whisper": "1.2.1", "ctranslate2": "4.8.0"}
    revision = "0123456789abcdef0123456789abcdef01234567"
    first = calculate_model_identity(
        packages,
        model_identifier="large-v3",
        model_revision=revision,
        model_files_sha256=None,
    )
    different_model = calculate_model_identity(
        packages,
        model_identifier="distil-large-v3",
        model_revision=revision,
        model_files_sha256=None,
    )
    different_revision = calculate_model_identity(
        packages,
        model_identifier="large-v3",
        model_revision="f" * 40,
        model_files_sha256=None,
    )
    local_content = calculate_model_identity(
        packages,
        model_identifier="local-ctranslate2",
        model_revision="internal-release-7",
        model_files_sha256="a" * 64,
    )

    assert len({first, different_model, different_revision, local_content}) == 4
