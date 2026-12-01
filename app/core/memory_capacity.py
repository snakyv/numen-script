"""A live RAM view shared by planning, decoding and model admission.

Intersect host availability with readable Linux cgroup memory headroom, including
visible ancestors. Charged file cache is not assumed reclaimable. This is a
forecast, not an OS reservation; invisible ancestor limits cannot be read here.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True, slots=True)
class MemoryCapacity:
    host_available_bytes: int | None
    cgroup_available_bytes: int | None
    cgroup_status: str

    @property
    def available_bytes(self) -> int | None:
        if self.host_available_bytes is None or self.cgroup_status == "unknown":
            return None
        if self.cgroup_available_bytes is None:
            return self.host_available_bytes
        return min(self.host_available_bytes, self.cgroup_available_bytes)


def _host_available_bytes() -> int | None:
    try:
        import psutil
        value = psutil.virtual_memory().available
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value
    except Exception:
        return None


def _unescape_mount(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def _safe_membership(value: str) -> PurePosixPath:
    if not value.startswith("/") or ".." in value.split("/"):
        raise ValueError("Invalid cgroup membership")
    return PurePosixPath(value)


def _cgroup_headroom(proc_root: Path) -> tuple[int | None, str]:
    try:
        membership_lines = (proc_root / "self" / "cgroup").read_text().splitlines()
        mounts = (proc_root / "self" / "mountinfo").read_text().splitlines()
    except OSError:
        return None, "unknown"
    memberships: dict[str, PurePosixPath] = {}
    try:
        for line in membership_lines:
            _hierarchy, controllers, path = line.split(":", 2)
            if controllers == "":
                memberships["v2"] = _safe_membership(path)
            elif "memory" in controllers.split(","):
                memberships["v1"] = _safe_membership(path)
    except ValueError:
        return None, "unknown"
    if not memberships:
        return None, "not_applicable"

    capacities: list[int] = []
    applicable = False
    try:
        for line in mounts:
            before, after = line.split(" - ", 1)
            fields, fs = before.split(), after.split()
            if len(fields) < 6 or len(fs) < 3:
                raise ValueError("Malformed mount metadata")
            version = (
                "v2" if fs[0] == "cgroup2"
                else "v1" if fs[0] == "cgroup" and "memory" in fs[2].split(",")
                else None
            )
            if version is None or version not in memberships:
                continue
            membership = memberships[version]
            root = _safe_membership(_unescape_mount(fields[3]))
            mount = Path(_unescape_mount(fields[4]))
            if not mount.is_absolute():
                raise ValueError("Cgroup mount is not absolute")
            try:
                relative = membership.relative_to(root)
            except ValueError:
                if membership != PurePosixPath("/"):
                    continue
                relative = PurePosixPath(".")
            node = mount.joinpath(*relative.parts)
            limit_name = "memory.max" if version == "v2" else "memory.limit_in_bytes"
            usage_name = "memory.current" if version == "v2" else "memory.usage_in_bytes"
            while True:
                limit_path = node / limit_name
                if limit_path.is_file():
                    applicable = True
                    limit_text = limit_path.read_text().strip()
                    if limit_text != "max":
                        limit = int(limit_text)
                        usage = int((node / usage_name).read_text().strip())
                        if limit < 0 or usage < 0:
                            raise ValueError("Negative cgroup memory counter")
                        capacities.append(max(0, limit - usage))
                elif node != mount:
                    raise ValueError("Cgroup membership memory accounting is unavailable")
                elif (node / usage_name).is_file():
                    # The v2 host root accounts memory but has no memory.max.
                    applicable = True
                if node == mount:
                    break
                node = node.parent
    except (OSError, ValueError, IndexError):
        return None, "unknown"
    if capacities:
        return min(capacities), "limited"
    return (None, "unlimited") if applicable else (None, "unknown")


def probe_memory_capacity(
    *, platform: str | None = None, proc_root: Path = Path("/proc"),
    host_probe: Callable[[], int | None] | None = None,
) -> MemoryCapacity:
    try:
        host = (host_probe or _host_available_bytes)()
    except Exception:
        host = None
    if isinstance(host, bool) or not isinstance(host, int) or host < 0:
        host = None
    if not (platform or sys.platform).startswith("linux"):
        return MemoryCapacity(host, None, "not_applicable")
    cgroup, status = _cgroup_headroom(proc_root)
    return MemoryCapacity(host, cgroup, status)
