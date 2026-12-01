from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import install_source_bundle as installer


def _bundle(tmp_path, *, extra=None):
    project = tmp_path / "project"
    project.mkdir()
    (project / "app").mkdir()
    (project / "main.py").write_text("old-main")
    (project / "app" / "existing.py").write_text("old-source")
    (project / ".env").write_text("PRIVATE=true")
    (project / "output").mkdir()
    (project / "output" / "recording.txt").write_text("private recording")
    (project / ".venv").mkdir()
    (project / ".venv" / "marker").write_text("environment")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    contents = {"main.py": "new-main", "app/existing.py": "new-source", "app/new.py": "new-file", ".env.example": "EXAMPLE=true"}
    contents.update(extra or {})
    files = []
    for name, content in contents.items():
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        data = path.read_bytes()
        files.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    (bundle / "RELEASE_MANIFEST.json").write_text(json.dumps({"version": 1, "files": files}))
    return project, bundle


def test_install_verifies_and_preserves_private_runtime_files(tmp_path):
    project, bundle = _bundle(tmp_path)
    report = installer.install_bundle(project, bundle)
    assert report["valid"]
    assert installer.verify_bundle(project)["valid"]
    assert (project / ".env").read_text() == "PRIVATE=true"
    assert (project / "output" / "recording.txt").read_text() == "private recording"
    assert (project / ".venv" / "marker").read_text() == "environment"
    backup = Path(report["backup_directory"])
    assert (backup / "main.py").read_text() == "old-main"
    assert (backup / "app/existing.py").read_text() == "old-source"
    assert not (backup / "app/new.py").exists()


@pytest.mark.parametrize("name", [".env", ".env.local", ".git/config", ".venv/private", "output/private", "logs/private", ".temp/private"])
def test_install_rejects_runtime_paths_before_any_changes(tmp_path, name):
    project, bundle = _bundle(tmp_path, extra={name: "must-not-install"})
    with pytest.raises(installer.InstallError, match="private/runtime"):
        installer.install_bundle(project, bundle)
    assert (project / "main.py").read_text() == "old-main"
    assert not list(tmp_path.glob("numen-backup-*"))


def test_install_rejects_case_collision_before_changes(tmp_path):
    project, bundle = _bundle(tmp_path, extra={"MAIN.py": "collision"})
    with pytest.raises(installer.InstallError, match="collision"):
        installer.install_bundle(project, bundle)
    assert (project / "main.py").read_text() == "old-main"


def test_corrupt_bundle_is_rejected_without_backup_or_changes(tmp_path):
    project, bundle = _bundle(tmp_path)
    (bundle / "main.py").write_text("tampered")
    with pytest.raises(installer.InstallError, match="integrity"):
        installer.install_bundle(project, bundle)
    assert (project / "main.py").read_text() == "old-main"
    assert not list(tmp_path.glob("numen-backup-*"))


@pytest.mark.parametrize("failure_point", [2, 4, 5])
def test_mid_install_failure_rolls_back_overwrites_and_new_files(tmp_path, monkeypatch, failure_point):
    project, bundle = _bundle(tmp_path)
    before = {p.relative_to(project).as_posix(): p.read_bytes() for p in project.rglob("*") if p.is_file()}
    real_copy = installer._atomic_copy
    calls = [0]
    def interrupted(source, target):
        calls[0] += 1
        if calls[0] == failure_point:
            raise PermissionError("simulated locked Windows file")
        real_copy(source, target)
    monkeypatch.setattr(installer, "_atomic_copy", interrupted)
    with pytest.raises(installer.InstallError, match="Original files restored"):
        installer.install_bundle(project, bundle)
    after = {p.relative_to(project).as_posix(): p.read_bytes() for p in project.rglob("*") if p.is_file()}
    assert after == before
    assert not list(project.rglob(".numen-install-*"))


def test_destination_directory_conflict_is_rejected_before_changes(tmp_path):
    project, bundle = _bundle(tmp_path)
    (project / "app/new.py").mkdir()
    with pytest.raises(installer.InstallError, match="conflicts"):
        installer.install_bundle(project, bundle)
    assert (project / "main.py").read_text() == "old-main"


def test_source_inside_project_is_rejected(tmp_path):
    project, _ = _bundle(tmp_path)
    with pytest.raises(installer.InstallError, match="outside"):
        installer.install_bundle(project, project)


def test_destination_symlink_is_not_followed(tmp_path):
    project, bundle = _bundle(tmp_path)
    outside = tmp_path / "outside"
    outside.write_text("do not touch")
    (project / "app/existing.py").unlink()
    try:
        (project / "app/existing.py").symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"Symlink privilege unavailable: {exc}")
    with pytest.raises(installer.InstallError, match="links"):
        installer.install_bundle(project, bundle)
    assert outside.read_text() == "do not touch"
    assert (project / "main.py").read_text() == "old-main"


def test_backup_failure_does_not_change_project(tmp_path, monkeypatch):
    project, bundle = _bundle(tmp_path)
    def fail(*_a, **_k):
        raise PermissionError("backup denied")
    monkeypatch.setattr(installer.shutil, "copy2", fail)
    with pytest.raises(installer.InstallError, match="project files were not changed"):
        installer.install_bundle(project, bundle)
    assert (project / "main.py").read_text() == "old-main"
    assert (project / "app/existing.py").read_text() == "old-source"


def test_persistent_rollback_failure_is_reported_not_claimed_successful(tmp_path, monkeypatch):
    project, bundle = _bundle(tmp_path)
    original_copy = installer._atomic_copy
    calls = [0]
    def fail_after_first(source, target):
        calls[0] += 1
        if calls[0] > 1:
            raise PermissionError("persistent lock")
        original_copy(source, target)
    monkeypatch.setattr(installer, "_atomic_copy", fail_after_first)
    with pytest.raises(installer.InstallError, match="Rollback incomplete"):
        installer.install_bundle(project, bundle)
    backup = next(tmp_path.glob("numen-backup-*"))
    assert (backup / "main.py").read_text() == "old-main"


def test_post_install_integrity_failure_restores_original_manifest(tmp_path, monkeypatch):
    project, bundle = _bundle(tmp_path)
    (project / "RELEASE_MANIFEST.json").write_text("old-manifest")
    verify = installer.verify_bundle
    def fail_target(root):
        if root == project:
            return {"valid": False, "errors": ["injected checksum mismatch"]}
        return verify(root)
    monkeypatch.setattr(installer, "verify_bundle", fail_target)
    with pytest.raises(installer.InstallError, match="Original files restored"):
        installer.install_bundle(project, bundle)
    assert (project / "RELEASE_MANIFEST.json").read_text() == "old-manifest"
    assert (project / "main.py").read_text() == "old-main"
    assert not (project / "app/new.py").exists()


def test_atomic_copy_syncs_a_writable_descriptor(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_bytes(b"payload" * 1000)
    real_fsync = installer.os.fsync

    def writable_only(descriptor):
        # A zero-byte write rejects read-only descriptors even on Linux.
        installer.os.write(descriptor, b"")
        real_fsync(descriptor)

    monkeypatch.setattr(installer.os, "fsync", writable_only)
    installer._atomic_copy(source, target)
    assert target.read_bytes() == source.read_bytes()
    assert not list(tmp_path.glob(".numen-install-*"))


def test_atomic_copy_sync_failure_preserves_existing_target(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_bytes(b"new")
    target.write_bytes(b"old")

    def fail_sync(descriptor):
        raise OSError("injected disk sync failure")

    monkeypatch.setattr(installer.os, "fsync", fail_sync)
    with pytest.raises(OSError, match="injected disk sync failure"):
        installer._atomic_copy(source, target)
    assert target.read_bytes() == b"old"
    assert not list(tmp_path.glob(".numen-install-*"))


def test_case_collision_is_rejected_before_hashing_on_case_insensitive_fs(tmp_path, monkeypatch):
    project, bundle = _bundle(tmp_path)
    manifest_path = bundle / "RELEASE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    duplicate = dict(manifest["files"][0], path="MAIN.py")
    manifest["files"].append(duplicate)
    manifest_path.write_text(json.dumps(manifest))

    def unexpected_hashing(root):
        raise AssertionError("Collision must be rejected before hashing")

    monkeypatch.setattr(installer, "verify_bundle", unexpected_hashing)
    with pytest.raises(installer.InstallError, match="collision"):
        installer.install_bundle(project, bundle)
    assert (project / "main.py").read_text() == "old-main"
    assert not list(tmp_path.glob("numen-backup-*"))


def test_install_error_preserves_primary_cause_in_message(tmp_path, monkeypatch):
    project, bundle = _bundle(tmp_path)

    def fail_copy(source, target):
        raise OSError("primary filesystem failure")

    monkeypatch.setattr(installer, "_atomic_copy", fail_copy)
    with pytest.raises(installer.InstallError, match="OSError: primary filesystem failure"):
        installer.install_bundle(project, bundle)
    assert (project / "main.py").read_text() == "old-main"
