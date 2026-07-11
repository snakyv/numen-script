from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from app.storage.manifest import read_json, write_json


class EvaluationArtifactStore:
    """Atomic, run-scoped storage for quality-lab artifacts."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def sample_dir(self, sample_id: str) -> Path:
        if not sample_id or any(part in {"", ".", ".."} for part in Path(sample_id).parts):
            raise ValueError("Unsafe sample_id.")
        path = (self.root / "samples" / sample_id).resolve()
        if self.root not in path.parents:
            raise ValueError("Sample path escapes evaluation root.")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_json(self, relative_path: str | Path, payload: dict[str, Any]) -> Path:
        destination = (self.root / relative_path).resolve()
        if self.root not in destination.parents:
            raise ValueError("Artifact path escapes evaluation root.")
        write_json(destination, payload)
        return destination

    def read_json(self, relative_path: str | Path) -> dict[str, Any]:
        path = (self.root / relative_path).resolve()
        if self.root not in path.parents:
            raise ValueError("Artifact path escapes evaluation root.")
        return read_json(path)

    def copy_file(self, source: Path, relative_path: str | Path) -> Path:
        destination = (self.root / relative_path).resolve()
        if self.root not in destination.parents:
            raise ValueError("Artifact path escapes evaluation root.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copy2(source, temporary)
        temporary.replace(destination)
        return destination
