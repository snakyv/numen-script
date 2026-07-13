from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Generic, TypeVar

OutputT = TypeVar("OutputT")


class StageStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class ArtifactDescriptor:
    key: str
    path: str
    sha256: str
    size_bytes: int
    media_type: str = "application/json"
    schema_version: str = "1"

    @classmethod
    def from_path(
        cls,
        *,
        key: str,
        path: Path,
        root: Path,
        sha256: str,
        media_type: str = "application/json",
        schema_version: str = "1",
    ) -> ArtifactDescriptor:
        return cls(
            key=key,
            path=path.relative_to(root).as_posix(),
            sha256=sha256,
            size_bytes=path.stat().st_size,
            media_type=media_type,
            schema_version=schema_version,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "media_type": self.media_type,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArtifactDescriptor:
        return cls(
            key=str(payload["key"]),
            path=str(payload["path"]),
            sha256=str(payload["sha256"]),
            size_bytes=int(payload["size_bytes"]),
            media_type=str(payload.get("media_type", "application/json")),
            schema_version=str(payload.get("schema_version", "1")),
        )


@dataclass(frozen=True, slots=True)
class StageExecution(Generic[OutputT]):
    value: OutputT
    stage_id: str
    stage_version: str
    fingerprint: str
    reused: bool
    wall_seconds: float
    artifacts: tuple[ArtifactDescriptor, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StageProgress:
    stage_id: str
    stage_label: str
    state: str
    stage_progress: float | None = None
    overall_progress: float | None = None
    reused: bool = False
    message: str = ""
