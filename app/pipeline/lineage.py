from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class LineageEdge:
    parent_stage: str
    parent_artifact: str
    child_stage: str
    child_artifact: str
    parent_sha256: str | None = None
    child_sha256: str | None = None
    parent_path: str | None = None
    child_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_stage": self.parent_stage,
            "parent_artifact": self.parent_artifact,
            "child_stage": self.child_stage,
            "child_artifact": self.child_artifact,
            "parent_sha256": self.parent_sha256,
            "child_sha256": self.child_sha256,
            "parent_path": self.parent_path,
            "child_path": self.child_path,
        }
