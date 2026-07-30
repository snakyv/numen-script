from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.core.models import TranscriptSegment
from app.storage.manifest import read_json, write_json

CHECKPOINT_VERSION = 7


def checkpoint_path(checkpoints_dir: Path, index: int) -> Path:
    return checkpoints_dir / f"chunk_{index:04d}.json"


def save_checkpoint(
    path: Path,
    *,
    job_id: str,
    chunk_index: int,
    status: str,
    segments: list[TranscriptSegment],
    detected_language: str | None,
    language_probability: float | None,
    speech_windows_count: int,
    speech_duration: float,
    plan_version: str,
    plan_hash: str,
    input_fingerprint: str,
    prepared_audio_fingerprint: str,
    model_identity: str,
    execution_id: str | None,
    segmentation_owner: str,
    speech_window_plan_hash: str,
    chunk_plan_hash: str,
    repair_policy_version: str = "",
    repair_ledger_hash: str = "",
    repair_state_hash: str = "",
    repair_state: dict[str, Any] | None = None,
) -> str:
    write_json(
        path,
        {
            "version": CHECKPOINT_VERSION,
            "job_id": job_id,
            "chunk_index": int(chunk_index),
            "status": status,
            "plan_version": plan_version,
            "plan_hash": plan_hash,
            "input_fingerprint": input_fingerprint,
            "prepared_audio_fingerprint": prepared_audio_fingerprint,
            "model_identity": model_identity,
            "execution_id": execution_id,
            "segmentation_owner": segmentation_owner,
            "speech_window_plan_hash": speech_window_plan_hash,
            "chunk_plan_hash": chunk_plan_hash,
            "repair_policy_version": repair_policy_version,
            "repair_ledger_hash": repair_ledger_hash,
            "repair_state_hash": repair_state_hash,
            "repair_state": repair_state or {},
            "detected_language": detected_language,
            "language_probability": language_probability,
            "speech_windows_count": speech_windows_count,
            "speech_duration": speech_duration,
            "segments": [segment.to_dict() for segment in segments],
        },
    )
    return _sha256(path)


def load_checkpoint(
    path: Path,
    *,
    expected_job_id: str | None = None,
    expected_chunk_index: int | None = None,
    expected_plan_version: str | None = None,
    expected_plan_hash: str | None = None,
    expected_input_fingerprint: str | None = None,
    expected_prepared_audio_fingerprint: str | None = None,
    expected_model_identity: str | None = None,
    expected_execution_id: str | None = None,
    expected_segmentation_owner: str | None = None,
    expected_speech_window_plan_hash: str | None = None,
    expected_chunk_plan_hash: str | None = None,
    expected_repair_policy_version: str | None = None,
    expected_repair_ledger_hash: str | None = None,
    expected_repair_state_hash: str | None = None,
) -> dict[str, Any]:
    payload = read_json(path)
    if int(payload.get("version", 0) or 0) != CHECKPOINT_VERSION:
        raise RuntimeError(f"Unsupported checkpoint version: {path}")
    if expected_job_id is not None and payload.get("job_id") != expected_job_id:
        raise RuntimeError(f"Checkpoint job identity mismatch: {path}")
    if expected_chunk_index is not None and payload.get("chunk_index") != expected_chunk_index:
        raise RuntimeError(f"Checkpoint chunk index mismatch: {path}")
    if expected_plan_version is not None and payload.get("plan_version") != expected_plan_version:
        raise RuntimeError(f"Checkpoint plan version mismatch: {path}")
    if expected_plan_hash is not None and payload.get("plan_hash") != expected_plan_hash:
        raise RuntimeError(f"Checkpoint plan hash mismatch: {path}")
    if (
        expected_input_fingerprint is not None
        and payload.get("input_fingerprint") != expected_input_fingerprint
    ):
        raise RuntimeError(f"Checkpoint input fingerprint mismatch: {path}")
    if (
        expected_prepared_audio_fingerprint is not None
        and payload.get("prepared_audio_fingerprint") != expected_prepared_audio_fingerprint
    ):
        raise RuntimeError(f"Checkpoint prepared-audio fingerprint mismatch: {path}")
    if expected_model_identity is not None and payload.get("model_identity") != expected_model_identity:
        raise RuntimeError(f"Checkpoint model identity mismatch: {path}")
    if expected_execution_id is not None and payload.get("execution_id") != expected_execution_id:
        raise RuntimeError(f"Checkpoint belongs to another execution attempt: {path}")
    if (
        expected_segmentation_owner is not None
        and payload.get("segmentation_owner") != expected_segmentation_owner
    ):
        raise RuntimeError(f"Checkpoint segmentation owner mismatch: {path}")
    if (
        expected_speech_window_plan_hash is not None
        and payload.get("speech_window_plan_hash") != expected_speech_window_plan_hash
    ):
        raise RuntimeError(f"Checkpoint speech-window plan mismatch: {path}")
    if expected_chunk_plan_hash is not None and payload.get("chunk_plan_hash") != expected_chunk_plan_hash:
        raise RuntimeError(f"Checkpoint chunk plan mismatch: {path}")
    if (
        expected_repair_policy_version is not None
        and payload.get("repair_policy_version") != expected_repair_policy_version
    ):
        raise RuntimeError(f"Checkpoint repair policy mismatch: {path}")
    if (
        expected_repair_ledger_hash is not None
        and payload.get("repair_ledger_hash") != expected_repair_ledger_hash
    ):
        raise RuntimeError(f"Checkpoint repair ledger mismatch: {path}")
    repair_state = dict(payload.get("repair_state", {}))
    embedded_state_hash = repair_state.get("state_hash", "")
    if payload.get("repair_state_hash", "") != embedded_state_hash:
        raise RuntimeError(f"Checkpoint repair state hash mismatch: {path}")
    if (
        expected_repair_state_hash is not None
        and payload.get("repair_state_hash") != expected_repair_state_hash
    ):
        raise RuntimeError(f"Checkpoint repair state identity mismatch: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
