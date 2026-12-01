"""Dependency-light resource contracts for execution-stage admission.

These declarations deliberately do not select a model or change segmentation.
Admission is a forecast, not an OS reservation or a hard process-memory limit.
Live snapshots must be stored as execution evidence, not silently incorporated
into the semantic identity of an existing execution plan.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.core.exceptions import TranscriberError
from app.core.memory_capacity import probe_memory_capacity

RESOURCE_CONTRACT_VERSION = "execution-resource-contract-v1"


def capture_resource_snapshot(directory: Path) -> ResourceSnapshot:
    """Probe the actual target filesystem; missing telemetry stays unknown."""

    ram = probe_memory_capacity().available_bytes
    disk = None
    try:
        directory = Path(directory).expanduser().resolve()
        while not directory.exists() and directory != directory.parent:
            directory = directory.parent
        disk = int(shutil.disk_usage(directory).free)
    except Exception:
        pass
    return ResourceSnapshot(ram, disk)


def _nonnegative_bytes(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


class ResourceUnavailableError(TranscriberError):
    """Execution must stop/defer explicitly, never silently downgrade quality."""

    code = "resource_unavailable"


class AdmissionStatus(StrEnum):
    ADMITTED = "admitted"
    DENIED = "denied"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    """Available capacity now; already-resident allocations are excluded."""

    available_ram_bytes: int | None
    free_disk_bytes: int | None

    def __post_init__(self) -> None:
        for name in ("available_ram_bytes", "free_disk_bytes"):
            value = getattr(self, name)
            if value is not None:
                _nonnegative_bytes(name, value)


@dataclass(frozen=True, slots=True)
class StageRequirements:
    stage_id: str
    incremental_ram_peak_bytes: int
    additional_disk_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.stage_id, str) or not self.stage_id.strip():
            raise ValueError("stage_id must be a non-empty string")
        _nonnegative_bytes("incremental_ram_peak_bytes", self.incremental_ram_peak_bytes)
        _nonnegative_bytes("additional_disk_bytes", self.additional_disk_bytes)


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    stage_id: str
    status: AdmissionStatus
    required_ram_bytes: int
    required_disk_bytes: int
    snapshot: ResourceSnapshot
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def require_admitted(self) -> None:
        if self.status is not AdmissionStatus.ADMITTED:
            raise ResourceUnavailableError(
                f"Resource admission {self.status.value} for {self.stage_id}: "
                + "; ".join(self.reasons)
            )


@dataclass(frozen=True, slots=True)
class ExecutionResourceContract:
    """Versioned policy values; memory estimates are supplied per stage.

    RAM estimates must include cold model loads when required, native workspace,
    audio buffers and copies that overlap in time. Do not count a resident model
    twice relative to available RAM. Disk requirements must be assessed for the
    filesystem containing the actual temporary/output directory.
    """

    reserve_ram_bytes: int
    reserve_disk_bytes: int
    max_audio_slice_samples: int
    stage_deadline_seconds: float
    mode: str = "shadow"

    def __post_init__(self) -> None:
        if self.mode not in {"off", "shadow", "enforce"}:
            raise ValueError("Resource contract mode must be off, shadow or enforce")
        _nonnegative_bytes("reserve_ram_bytes", self.reserve_ram_bytes)
        _nonnegative_bytes("reserve_disk_bytes", self.reserve_disk_bytes)
        _nonnegative_bytes("max_audio_slice_samples", self.max_audio_slice_samples)
        if self.max_audio_slice_samples == 0:
            raise ValueError("max_audio_slice_samples must be positive")
        if (
            isinstance(self.stage_deadline_seconds, bool)
            or not isinstance(self.stage_deadline_seconds, int | float)
            or not math.isfinite(self.stage_deadline_seconds)
            or self.stage_deadline_seconds <= 0
        ):
            raise ValueError("stage_deadline_seconds must be positive and finite")

    def to_dict(self) -> dict[str, Any]:
        return {"version": RESOURCE_CONTRACT_VERSION, **asdict(self)}

    @property
    def enforced(self) -> bool:
        return self.mode == "enforce"

    def assess(
        self,
        requirements: StageRequirements,
        snapshot: ResourceSnapshot,
    ) -> AdmissionDecision:
        required_ram = self.reserve_ram_bytes + requirements.incremental_ram_peak_bytes
        required_disk = self.reserve_disk_bytes + requirements.additional_disk_bytes
        denied: list[str] = []
        unknown: list[str] = []
        for resource, available, required in (
            ("RAM", snapshot.available_ram_bytes, required_ram),
            ("disk", snapshot.free_disk_bytes, required_disk),
        ):
            if available is None:
                unknown.append(f"{resource} capacity is unknown")
            elif available < required:
                denied.append(f"{resource}: available={available}, required={required}")
        status = (
            AdmissionStatus.DENIED
            if denied
            else AdmissionStatus.UNKNOWN
            if unknown
            else AdmissionStatus.ADMITTED
        )
        return AdmissionDecision(
            stage_id=requirements.stage_id,
            status=status,
            required_ram_bytes=required_ram,
            required_disk_bytes=required_disk,
            snapshot=snapshot,
            reasons=tuple((*denied, *unknown)) or ("Stage fits within the resource contract.",),
        )