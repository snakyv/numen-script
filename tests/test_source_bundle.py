from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.verify_source_bundle import MANIFEST_NAME, verify_bundle


def manifest(root: Path, *, name: str = "app/source.py", content: bytes = b"source"):
    path = root / "app" / "source.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    entry = {"path": name, "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    (root / MANIFEST_NAME).write_text(json.dumps({"version": 1, "files": [entry]}))
    return path


def test_valid_bundle_and_user_env_do_not_conflict(tmp_path):
    manifest(tmp_path)
    (tmp_path / ".env").write_text("USER_CONFIG=true")
    assert verify_bundle(tmp_path) == {"valid": True, "verified_files": 1, "errors": []}


def test_modified_file_is_detected(tmp_path):
    path = manifest(tmp_path)
    path.write_bytes(b"tamper")
    assert not verify_bundle(tmp_path)["valid"]


def test_missing_file_is_detected(tmp_path):
    manifest(tmp_path).unlink()
    assert not verify_bundle(tmp_path)["valid"]


@pytest.mark.parametrize("name", ["../outside", "/absolute", "app/../source.py", "app\\source.py", "C:/path", "./app/source.py"])
def test_manifest_paths_cannot_escape_or_alias(tmp_path, name):
    manifest(tmp_path, name=name)
    assert not verify_bundle(tmp_path)["valid"]


def test_duplicate_entry_is_rejected(tmp_path):
    manifest(tmp_path)
    file = tmp_path / MANIFEST_NAME
    payload = json.loads(file.read_text())
    payload["files"].append(payload["files"][0])
    file.write_text(json.dumps(payload))
    assert not verify_bundle(tmp_path)["valid"]


def test_directory_symlink_is_rejected(tmp_path):
    manifest(tmp_path)
    (tmp_path / "app" / "source.py").unlink()
    (tmp_path / "app").rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "source.py").write_bytes(b"source")
    try:
        (tmp_path / "app").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlink permission is unavailable: {exc}")
    assert not verify_bundle(tmp_path)["valid"]


@pytest.mark.parametrize("payload", [{"version": True, "files": []}, {"version": 1, "files": []}, [], "invalid"])
def test_invalid_manifest_is_not_success(tmp_path, payload):
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(payload))
    assert not verify_bundle(tmp_path)["valid"]
