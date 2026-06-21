from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class ManifestStore:
    VERSION = 2

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path

    def create(self, *, input_file: Path, total_duration: float, runtime: dict, chunks: list[dict]) -> dict[str, Any]:
        created = now_utc_iso()
        payload = {
            "version": self.VERSION,
            "status": "running",
            "created_at_utc": created,
            "updated_at_utc": created,
            "input_file": str(input_file),
            "input_name": input_file.name,
            "total_duration": total_duration,
            "runtime": runtime,
            "chunks": chunks,
            "last_error": None,
        }
        self.save(payload)
        return payload

    def load(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"manifest не найден: {self.manifest_path}")
        return read_json(self.manifest_path)

    def save(self, manifest: dict[str, Any]) -> None:
        manifest["updated_at_utc"] = now_utc_iso()
        write_json(self.manifest_path, manifest)
