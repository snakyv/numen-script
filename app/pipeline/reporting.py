from __future__ import annotations

from pathlib import Path
from typing import Any

from app.storage.manifest import read_json


def load_pipeline_stage_metrics(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {}
    payload = read_json(manifest_path)
    return {
        stage_id: {
            "status": record.get("status"),
            "wall_seconds": float(record.get("wall_seconds", 0.0) or 0.0),
            "reused": bool(record.get("reused", False)),
            "stage_version": record.get("stage_version"),
            "fingerprint": record.get("fingerprint"),
        }
        for stage_id, record in payload.get("stages", {}).items()
    }
