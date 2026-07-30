from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def now_utc_iso() -> str:
    return datetime.now(UTC).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist JSON and flush file contents before publication."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _fsync_directory(directory: Path) -> None:
    """Best-effort directory flush; unsupported by some Windows filesystems."""

    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


class ManifestStore:
    VERSION = 9

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path

    def create(
        self,
        *,
        input_file: Path,
        total_duration: float,
        runtime: dict[str, Any],
        chunks: list[dict[str, Any]],
        execution_plan: dict[str, Any],
        prepared_audio_fingerprint: str,
        model_identity: str,
        execution_id: str | None,
        job_id: str | None = None,
        resume_from_run_id: str | None = None,
        recovery_lineage: list[str] | None = None,
        segmentation_owner: str,
        speech_window_plan_hash: str,
        chunk_plan_hash: str,
        repair_policy_version: str = "",
        repair_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        created = now_utc_iso()
        payload = {
            "version": self.VERSION,
            "status": "running",
            "created_at_utc": created,
            "updated_at_utc": created,
            "job_id": job_id,
            "execution_id": execution_id,
            "resume_from_run_id": resume_from_run_id,
            "recovery_lineage": list(recovery_lineage or []),
            "input_file": str(input_file),
            "input_name": input_file.name,
            "input_fingerprint": execution_plan["input_fingerprint"],
            "prepared_audio_fingerprint": prepared_audio_fingerprint,
            "model_identity": model_identity,
            "segmentation_owner": segmentation_owner,
            "speech_window_plan_hash": speech_window_plan_hash,
            "chunk_plan_hash": chunk_plan_hash,
            "repair_policy_version": repair_policy_version,
            "repair_ledger_hash": (repair_state or {}).get("ledger_hash", ""),
            "repair_state_hash": (repair_state or {}).get("state_hash", ""),
            "repair_state": repair_state or {},
            "plan_version": execution_plan["plan_version"],
            "planner_version": execution_plan["planner_version"],
            "plan_hash": execution_plan["plan_hash"],
            "execution_plan": execution_plan,
            "total_duration": total_duration,
            "runtime": runtime,
            "chunks": chunks,
            "last_error": None,
            "benchmark_report_path": None,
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

    @property
    def benchmark_report_path(self) -> Path:
        """Default location for benchmark reports next to the manifest."""

        return self.manifest_path.with_name("benchmark_report.json")

    def save_benchmark_report(self, report: dict[str, Any], output_path: Path | None = None) -> Path:
        """Save a benchmark report and link it from the manifest when possible."""

        report_path = output_path or self.benchmark_report_path
        write_json(report_path, report)

        if self.manifest_path.exists():
            manifest = self.load()
            manifest["benchmark_report_path"] = str(report_path)
            manifest["benchmark_updated_at_utc"] = now_utc_iso()
            self.save(manifest)

        return report_path
