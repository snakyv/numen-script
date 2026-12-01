from __future__ import annotations

from pathlib import Path

import pytest

from app.core.memory_capacity import MemoryCapacity, probe_memory_capacity


def hierarchy(tmp_path: Path, *, version: str = "v2", member: str = "/job", mount_root: str = "/"):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    mount = tmp_path / "cgroup memory"
    mount.mkdir()
    (proc / "self" / "cgroup").write_text(
        f"0::{member}\n" if version == "v2" else f"5:memory,cpu:{member}\n"
    )
    encoded = str(mount).replace(" ", r"\040")
    fs = "cgroup2 cgroup rw" if version == "v2" else "cgroup cgroup rw,memory"
    (proc / "self" / "mountinfo").write_text(f"1 0 0:1 {mount_root} {encoded} rw - {fs}\n")
    return proc, mount


def counters(node: Path, limit: str | int, usage: str | int, *, version: str = "v2"):
    node.mkdir(parents=True, exist_ok=True)
    (node / ("memory.max" if version == "v2" else "memory.limit_in_bytes")).write_text(str(limit))
    (node / ("memory.current" if version == "v2" else "memory.usage_in_bytes")).write_text(str(usage))


def probe(proc: Path, host: int = 10000) -> MemoryCapacity:
    return probe_memory_capacity(platform="linux", proc_root=proc, host_probe=lambda: host)


def test_visible_parent_can_have_less_headroom_than_the_child(tmp_path: Path):
    proc, mount = hierarchy(tmp_path, member="/parent/job")
    counters(mount, "max", 0)
    counters(mount / "parent", 5000, 4500)
    counters(mount / "parent" / "job", 4000, 1000)
    result = probe(proc)
    assert result.available_bytes == 500
    assert result.cgroup_status == "limited"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_current_group_and_host_both_bound_capacity(tmp_path: Path, version: str):
    proc, mount = hierarchy(tmp_path, version=version)
    counters(mount, 10000, 0, version=version)
    counters(mount / "job", 4000, 1000, version=version)
    assert probe(proc).available_bytes == 3000
    assert probe(proc, host=2000).available_bytes == 2000


def test_namespace_root_maps_to_delegated_mount(tmp_path: Path):
    proc, mount = hierarchy(tmp_path, member="/", mount_root="/docker/delegated")
    counters(mount, 4000, 3500)
    assert probe(proc).available_bytes == 500


def test_relative_membership_uses_the_mount_root(tmp_path: Path):
    proc, mount = hierarchy(tmp_path, member="/delegated/job", mount_root="/delegated")
    counters(mount, "max", 0)
    counters(mount / "job", 2000, 500)
    assert probe(proc).available_bytes == 1500


def test_unrelated_mount_never_grants_host_capacity(tmp_path: Path):
    proc, mount = hierarchy(tmp_path, member="/elsewhere/job", mount_root="/delegated")
    counters(mount, "max", 0)
    assert probe(proc).available_bytes is None


def test_unlimited_group_preserves_host_capacity(tmp_path: Path):
    proc, mount = hierarchy(tmp_path, member="/")
    counters(mount, "max", 0)
    result = probe(proc)
    assert result.available_bytes == 10000
    assert result.cgroup_status == "unlimited"


def test_host_root_without_memory_max_is_not_an_unknown_limit(tmp_path: Path):
    proc, mount = hierarchy(tmp_path, member="/")
    (mount / "memory.current").write_text("1000")
    assert probe(proc).available_bytes == 10000


def test_exhausted_group_returns_zero_not_negative(tmp_path: Path):
    proc, mount = hierarchy(tmp_path, member="/")
    counters(mount, 1000, 1200)
    assert probe(proc).available_bytes == 0


@pytest.mark.parametrize("limit,usage", [("invalid", "0"), ("-1", "0"), ("100", "-1")])
def test_invalid_counter_is_unknown_not_permission(tmp_path: Path, limit: str, usage: str):
    proc, mount = hierarchy(tmp_path, member="/")
    counters(mount, limit, usage)
    assert probe(proc).available_bytes is None
    assert probe(proc).cgroup_status == "unknown"


def test_missing_usage_is_unknown(tmp_path: Path):
    proc, mount = hierarchy(tmp_path, member="/")
    (mount / "memory.max").write_text("1000")
    assert probe(proc).available_bytes is None


def test_missing_membership_node_is_unknown(tmp_path: Path):
    proc, mount = hierarchy(tmp_path)
    counters(mount, "max", 0)
    assert probe(proc).available_bytes is None


@pytest.mark.parametrize("member", ["/../escape", "not-absolute"])
def test_membership_cannot_escape_the_mount(tmp_path: Path, member: str):
    proc, mount = hierarchy(tmp_path, member=member)
    counters(mount, "max", 0)
    assert probe(proc).available_bytes is None


def test_non_linux_does_not_require_procfs(tmp_path: Path):
    result = probe_memory_capacity(platform="win32", proc_root=tmp_path, host_probe=lambda: 2000)
    assert result.available_bytes == 2000
    assert result.cgroup_status == "not_applicable"


@pytest.mark.parametrize("value", [None, True, -1, float("nan")])
def test_invalid_host_probe_is_unknown(value):
    assert probe_memory_capacity(platform="win32", host_probe=lambda: value).available_bytes is None


def test_live_memory_probe_is_bounded_by_host_and_group():
    result = probe_memory_capacity()
    if result.available_bytes is not None:
        assert result.host_available_bytes is not None
        assert 0 <= result.available_bytes <= result.host_available_bytes
        if result.cgroup_available_bytes is not None:
            assert result.available_bytes <= result.cgroup_available_bytes


def test_doctor_reports_effective_capacity_without_mutating_cached_snapshot(monkeypatch, capsys):
    import json

    from app.ui.cli import _emit_runtime_payload

    monkeypatch.setattr(
        "app.core.memory_capacity.probe_memory_capacity",
        lambda: MemoryCapacity(10000, 1000, "limited"),
    )
    cached = {"status": "ready"}
    _emit_runtime_payload(cached, as_json=True)
    payload = json.loads(capsys.readouterr().out)
    assert payload["memory_capacity"]["effective_available_bytes"] == 1000
    assert payload["memory_capacity"]["host_available_bytes"] == 10000
    assert cached == {"status": "ready"}


def test_unresponsive_gpu_metadata_probe_is_bounded_and_reports_unknown(monkeypatch):
    import subprocess

    from app.core.runtime import _cuda_memory_from_nvidia_smi

    def timeout(command, **kwargs):
        assert command[0] == "nvidia-smi"
        assert kwargs["timeout"] == 5.0
        raise subprocess.TimeoutExpired(command, 5.0)

    monkeypatch.setattr("app.core.runtime.subprocess.run", timeout)
    assert _cuda_memory_from_nvidia_smi() == (None, None, None)
