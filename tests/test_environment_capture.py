from __future__ import annotations

import subprocess
from pathlib import Path

from app.evaluation import environment
from app.evaluation.identity import sha256_bytes


def test_git_capture_preserves_non_text_bytes_without_locale_decoding(
    tmp_path: Path,
    monkeypatch,
) -> None:
    raw_diff = b"diff --git a/file b/file\n" + bytes((0x98, 0xFF, 0x00))
    invocation: dict[str, object] = {}

    def fake_run(command, **kwargs):
        invocation["command"] = command
        invocation.update(kwargs)
        return subprocess.CompletedProcess(command, 0, stdout=raw_diff, stderr=b"")

    monkeypatch.setattr(environment.subprocess, "run", fake_run)

    captured = environment._git_bytes(tmp_path, "diff", "--binary", "HEAD")

    assert captured == raw_diff
    assert invocation["text"] is False
    assert invocation["capture_output"] is True
    assert invocation["command"] == ["git", "diff", "--binary", "HEAD"]


def test_git_capture_normalizes_missing_stdout(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fake_run(command, **_kwargs):
        return subprocess.CompletedProcess(command, 0, stdout=None, stderr=None)

    monkeypatch.setattr(environment.subprocess, "run", fake_run)

    assert environment._git_bytes(tmp_path, "status", "--porcelain") == b""


def test_capture_environment_hashes_binary_git_diff(
    tmp_path: Path,
    monkeypatch,
) -> None:
    raw_diff = b"diff --git a/file b/file\n" + bytes((0x98, 0xFF, 0x00))
    outputs = {
        ("rev-parse", "HEAD"): b"a" * 40 + b"\n",
        ("status", "--porcelain"): b" M app/evaluation/environment.py\n",
        ("diff", "--binary", "HEAD"): raw_diff,
    }

    monkeypatch.setattr(environment, "_git_bytes", lambda _root, *args: outputs[args])
    monkeypatch.setattr(environment, "_source_tree_identity", lambda _root: "b" * 64)
    monkeypatch.setattr(environment, "_dependency_lock", lambda _root: (None, {}))
    monkeypatch.setattr(environment.importlib.metadata, "distributions", lambda: ())

    def missing_version(package: str) -> str:
        raise environment.importlib.metadata.PackageNotFoundError(package)

    monkeypatch.setattr(environment.importlib.metadata, "version", missing_version)

    snapshot = environment.capture_environment(tmp_path)

    assert snapshot.git_commit == "a" * 40
    assert snapshot.git_dirty is True
    assert snapshot.source_kind == "git_dirty"
    assert snapshot.source_clean is False
    assert snapshot.metadata["git_diff_sha256"] == sha256_bytes(raw_diff)
    assert snapshot.source_identity is not None
