from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.storage.manifest import read_json, write_json

PIPELINE_MANIFEST_VERSION = 1
PIPELINE_VERSION = "typed-stage-pipeline-v1"


def _now() -> str:
    return datetime.now(UTC).isoformat()


class PipelineManifestStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load_or_create(
        self,
        *,
        execution_id: str,
        input_fingerprint: str,
        plan_hash: str | None,
    ) -> dict[str, Any]:
        payload = self._new(execution_id, input_fingerprint, plan_hash)
        recovery: dict[str, Any] | None = None
        if self.path.exists():
            try:
                existing = read_json(self.path)
            except Exception as exc:
                quarantined = self._quarantine_corrupt_manifest()
                recovery = {
                    "reason": "corrupt_manifest",
                    "error": f"{type(exc).__name__}: {exc}",
                    "quarantined_path": None if quarantined is None else quarantined.name,
                    "recovered_at_utc": _now(),
                }
            else:
                compatible = (
                    int(existing.get("version", 0) or 0) == PIPELINE_MANIFEST_VERSION
                    and existing.get("pipeline_version") == PIPELINE_VERSION
                    and existing.get("input_fingerprint") == input_fingerprint
                )
                if compatible:
                    existing["execution_id"] = execution_id
                    existing["plan_hash"] = plan_hash
                    existing["status"] = "running"
                    existing["run_started_at_utc"] = _now()
                    existing["run_sequence"] = int(existing.get("run_sequence", 0) or 0) + 1
                    existing["last_error"] = None
                    existing.pop("completed_at_utc", None)
                    existing["progress"] = payload["progress"]
                    self.save(existing)
                    return existing
                recovery = {
                    "reason": "incompatible_manifest",
                    "previous_version": existing.get("version"),
                    "previous_pipeline_version": existing.get("pipeline_version"),
                    "previous_input_fingerprint": existing.get("input_fingerprint"),
                    "recovered_at_utc": _now(),
                }
        if recovery is not None:
            payload["recovery"] = recovery
        self.save(payload)
        return payload

    def _quarantine_corrupt_manifest(self) -> Path | None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        quarantine = self.path.with_name(f"{self.path.stem}.corrupt.{stamp}{self.path.suffix}")
        try:
            os.replace(self.path, quarantine)
        except OSError:
            return None
        return quarantine

    def _new(self, execution_id: str, input_fingerprint: str, plan_hash: str | None) -> dict[str, Any]:
        now = _now()
        return {
            "version": PIPELINE_MANIFEST_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "execution_id": execution_id,
            "input_fingerprint": input_fingerprint,
            "plan_hash": plan_hash,
            "status": "running",
            "created_at_utc": now,
            "updated_at_utc": now,
            "run_started_at_utc": now,
            "run_sequence": 1,
            "stages": {},
            "lineage": [],
            "last_error": None,
            "progress": {
                "current_stage": "preparing", "stage_label": "Preparing",
                "state": "running", "stage_progress": 0.0,
                "overall_progress": 0.0, "reused": False,
            },
        }

    def save(self, payload: dict[str, Any]) -> None:
        payload["updated_at_utc"] = _now()
        write_json(self.path, payload)


PIPELINE_STAGE_WEIGHTS: dict[str, float] = {
    "probe": 0.03,
    "planning": 0.03,
    "preparation": 0.08,
    "segmentation": 0.08,
    "repair": 0.55,
    "transcription": 0.0,
    "reconciliation": 0.0,
    "diarization": 0.07,
    "alignment": 0.06,
    "assembly": 0.03,
    "postprocessing": 0.03,
    "export": 0.04,
}
