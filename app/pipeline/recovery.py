from __future__ import annotations

import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.pipeline.serialization import segment_from_dict
from app.pipeline.validation import validate_segments
from app.storage.checkpoints import checkpoint_path, load_checkpoint
from app.storage.manifest import ManifestStore, read_json

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_RECOVERABLE_INTERRUPTION_CODES = frozenset({"worker_lease_expired", "worker_shutdown"})


@dataclass(frozen=True, slots=True)
class RecoverySource:
    """Read-only checkpoint source belonging to an interrupted run."""

    job_id: str
    run_id: str
    manifest_path: Path
    checkpoints_dir: Path
    interrupted_at_utc: str
    interrupted_status: str
    interruption_error_code: str | None


@dataclass(frozen=True, slots=True)
class RecoveryExpectations:
    """Current-run identities that a source checkpoint must match exactly."""

    job_id: str
    plan_version: str
    plan_hash: str
    input_fingerprint: str
    prepared_audio_fingerprint: str
    model_identity: str
    segmentation_owner: str
    speech_window_plan_hash: str
    chunk_plan_hash: str
    repair_policy_version: str
    audio_duration_seconds: float


@dataclass(frozen=True, slots=True)
class RecoveredChunk:
    """One verified committed checkpoint imported into the new run."""

    index: int
    producer_run_id: str
    checkpoint_sha256: str
    checkpoint_payload: dict[str, Any]
    manifest_entry: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RecoveryImport:
    """Verified contiguous checkpoint prefix available to a new attempt."""

    source_run_id: str
    lineage_run_ids: tuple[str, ...]
    chunks: tuple[RecoveredChunk, ...]
    reused_audio_seconds: float

    @property
    def reused_chunks(self) -> int:
        return len(self.chunks)


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    """Frontend-safe outcome of one cross-run resume decision."""

    source_run_id: str
    reused_chunks: int
    reused_audio_seconds: float
    resumed_from_chunk: int | None
    fresh_start_reason: str | None


class RecoveryRejectedError(RuntimeError):
    """Raised when no bytes from a recovery source may be trusted."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}")


def import_recovery_prefix(
    source: RecoverySource,
    *,
    target_checkpoints_dir: Path,
    expectations: RecoveryExpectations,
) -> RecoveryImport:
    """Validate and copy a source run's committed checkpoint prefix.

    The source directory is never modified. A checkpoint is reusable only when
    its exact SHA-256 is committed in the source manifest and every immutable
    execution identity matches the current run.
    """

    if source.job_id != expectations.job_id:
        raise RecoveryRejectedError("source_job_mismatch", "Recovery source belongs to another job.")
    if (
        source.interrupted_status != "failed"
        or source.interruption_error_code not in _RECOVERABLE_INTERRUPTION_CODES
    ):
        raise RecoveryRejectedError(
            "source_interruption_not_recoverable",
            "Recovery source was not fenced by lease expiry or controlled worker shutdown.",
        )
    if not source.manifest_path.is_file():
        raise RecoveryRejectedError("source_manifest_missing", "Recovery manifest does not exist.")
    if not source.checkpoints_dir.is_dir():
        raise RecoveryRejectedError("source_checkpoints_missing", "Recovery checkpoint directory is missing.")

    interrupted_at = _parse_utc_timestamp(
        source.interrupted_at_utc,
        reason="source_interruption_time_invalid",
        detail="The interrupted run has no valid fencing timestamp.",
    )
    manifest_signature = _file_signature(source.manifest_path)
    _reject_post_fence_file(
        source.manifest_path,
        interrupted_at=interrupted_at,
        reason="source_manifest_modified_after_fence",
        detail="Recovery manifest was modified after the source run lost ownership.",
    )
    try:
        manifest = read_json(source.manifest_path)
    except Exception as exc:
        raise RecoveryRejectedError(
            "source_manifest_invalid",
            f"{type(exc).__name__}: {exc}",
        ) from exc

    _validate_manifest_identity(manifest, source=source, expectations=expectations)
    lineage = _validated_lineage(manifest, source.run_id)
    allowed_producers = set(lineage) | {source.run_id}
    imported: list[RecoveredChunk] = []
    reused_audio_seconds = 0.0
    previous_segment_start = -1.0
    segment_signatures: set[tuple[float, float, str, str | None]] = set()

    entries = manifest.get("chunks")
    if not isinstance(entries, list):
        raise RecoveryRejectedError("source_chunk_manifest_invalid", "Manifest chunks must be a list.")

    target_checkpoints_dir.mkdir(parents=True, exist_ok=True)
    for expected_index, raw_entry in enumerate(entries):
        if not isinstance(raw_entry, dict):
            raise RecoveryRejectedError(
                "source_chunk_manifest_invalid",
                f"Chunk entry {expected_index} is not an object.",
            )
        if raw_entry.get("status") != "done":
            break

        try:
            entry_index = int(raw_entry["index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RecoveryRejectedError(
                "source_chunk_sequence_invalid",
                f"Chunk entry {expected_index} has no valid index.",
            ) from exc
        if entry_index != expected_index:
            raise RecoveryRejectedError(
                "source_chunk_sequence_invalid",
                f"Expected committed chunk {expected_index}, received {entry_index}.",
            )

        producer_run_id = str(raw_entry.get("producer_execution_id") or "")
        if producer_run_id not in allowed_producers:
            raise RecoveryRejectedError(
                "source_lineage_invalid",
                f"Chunk {entry_index} has an untrusted producer run.",
            )

        committed_at = _parse_utc_timestamp(
            raw_entry.get("committed_at_utc"),
            reason="source_checkpoint_commit_time_invalid",
            detail=f"Chunk {entry_index} has no valid commit timestamp.",
        )
        if committed_at > interrupted_at:
            raise RecoveryRejectedError(
                "source_checkpoint_committed_after_fence",
                f"Chunk {entry_index} was committed after the source run lost ownership.",
            )

        expected_digest = str(raw_entry.get("checkpoint_sha256") or "").lower()
        if not _SHA256_PATTERN.fullmatch(expected_digest):
            raise RecoveryRejectedError(
                "source_checkpoint_digest_missing",
                f"Chunk {entry_index} has no committed checkpoint SHA-256.",
            )

        source_checkpoint = checkpoint_path(source.checkpoints_dir, entry_index)
        if not source_checkpoint.is_file():
            raise RecoveryRejectedError(
                "source_checkpoint_missing",
                f"Committed checkpoint {entry_index} does not exist.",
            )
        _reject_post_fence_file(
            source_checkpoint,
            interrupted_at=interrupted_at,
            reason="source_checkpoint_modified_after_fence",
            detail=f"Checkpoint {entry_index} was modified after the source run lost ownership.",
        )
        actual_digest = _sha256(source_checkpoint)
        if actual_digest != expected_digest:
            raise RecoveryRejectedError(
                "source_checkpoint_digest_mismatch",
                f"Committed checkpoint {entry_index} failed SHA-256 validation.",
            )

        try:
            payload = load_checkpoint(
                source_checkpoint,
                expected_job_id=expectations.job_id,
                expected_chunk_index=entry_index,
                expected_plan_version=expectations.plan_version,
                expected_plan_hash=expectations.plan_hash,
                expected_input_fingerprint=expectations.input_fingerprint,
                expected_prepared_audio_fingerprint=expectations.prepared_audio_fingerprint,
                expected_model_identity=expectations.model_identity,
                expected_execution_id=producer_run_id,
                expected_segmentation_owner=expectations.segmentation_owner,
                expected_speech_window_plan_hash=expectations.speech_window_plan_hash,
                expected_chunk_plan_hash=expectations.chunk_plan_hash,
                expected_repair_policy_version=expectations.repair_policy_version,
            )
        except Exception as exc:
            raise RecoveryRejectedError(
                "source_checkpoint_identity_mismatch",
                f"Checkpoint {entry_index} was rejected: {type(exc).__name__}: {exc}",
            ) from exc

        if payload.get("status") != "done":
            raise RecoveryRejectedError(
                "source_checkpoint_not_committed",
                f"Checkpoint {entry_index} is not marked done.",
            )
        repair_state = dict(payload.get("repair_state", {}))
        if payload.get("repair_ledger_hash", "") != repair_state.get("ledger_hash", ""):
            raise RecoveryRejectedError(
                "source_repair_state_mismatch",
                f"Checkpoint {entry_index} repair ledger identity is inconsistent.",
            )
        try:
            checkpoint_segments = [
                segment_from_dict(dict(item)) for item in payload.get("segments", [])
            ]
            validate_segments(
                checkpoint_segments,
                audio_duration_seconds=expectations.audio_duration_seconds,
            )
        except Exception as exc:
            raise RecoveryRejectedError(
                "source_checkpoint_timeline_invalid",
                f"Checkpoint {entry_index} has invalid segments: {type(exc).__name__}: {exc}",
            ) from exc
        for segment in checkpoint_segments:
            if segment.start + 1e-6 < previous_segment_start:
                raise RecoveryRejectedError(
                    "source_checkpoint_timeline_invalid",
                    f"Checkpoint {entry_index} moves backwards across a chunk boundary.",
                )
            signature = (
                round(segment.start, 6),
                round(segment.end, 6),
                segment.text.strip(),
                segment.speaker,
            )
            if signature in segment_signatures:
                raise RecoveryRejectedError(
                    "source_checkpoint_duplicate_segment",
                    f"Checkpoint {entry_index} repeats a previously committed segment.",
                )
            segment_signatures.add(signature)
            previous_segment_start = segment.start

        target_checkpoint = checkpoint_path(target_checkpoints_dir, entry_index)
        _atomic_copy(source_checkpoint, target_checkpoint)
        if _sha256(target_checkpoint) != expected_digest:
            raise RecoveryRejectedError(
                "checkpoint_import_failed",
                f"Imported checkpoint {entry_index} failed post-copy verification.",
            )

        try:
            duration = float(raw_entry.get("duration", 0.0) or 0.0)
        except (TypeError, ValueError) as exc:
            raise RecoveryRejectedError(
                "source_chunk_manifest_invalid",
                f"Chunk {entry_index} has an invalid duration.",
            ) from exc
        if duration < 0:
            raise RecoveryRejectedError(
                "source_chunk_manifest_invalid",
                f"Chunk {entry_index} has a negative duration.",
            )

        imported.append(
            RecoveredChunk(
                index=entry_index,
                producer_run_id=producer_run_id,
                checkpoint_sha256=expected_digest,
                checkpoint_payload=payload,
                manifest_entry=dict(raw_entry),
            )
        )
        reused_audio_seconds += duration

    if _file_signature(source.manifest_path) != manifest_signature:
        raise RecoveryRejectedError(
            "source_manifest_changed_during_import",
            "Recovery manifest changed while checkpoints were being imported.",
        )

    return RecoveryImport(
        source_run_id=source.run_id,
        lineage_run_ids=(*lineage, source.run_id),
        chunks=tuple(imported),
        reused_audio_seconds=round(reused_audio_seconds, 3),
    )


def _validate_manifest_identity(
    manifest: dict[str, Any],
    *,
    source: RecoverySource,
    expectations: RecoveryExpectations,
) -> None:
    checks = (
        ("version", ManifestStore.VERSION, "source_manifest_version_mismatch"),
        ("job_id", expectations.job_id, "source_job_mismatch"),
        ("execution_id", source.run_id, "source_run_mismatch"),
        ("plan_version", expectations.plan_version, "source_plan_version_mismatch"),
        ("plan_hash", expectations.plan_hash, "source_plan_mismatch"),
        ("input_fingerprint", expectations.input_fingerprint, "source_input_mismatch"),
        (
            "prepared_audio_fingerprint",
            expectations.prepared_audio_fingerprint,
            "source_prepared_audio_mismatch",
        ),
        ("model_identity", expectations.model_identity, "source_model_mismatch"),
        ("segmentation_owner", expectations.segmentation_owner, "source_segmentation_mismatch"),
        (
            "speech_window_plan_hash",
            expectations.speech_window_plan_hash,
            "source_speech_plan_mismatch",
        ),
        ("chunk_plan_hash", expectations.chunk_plan_hash, "source_chunk_plan_mismatch"),
        (
            "repair_policy_version",
            expectations.repair_policy_version,
            "source_repair_policy_mismatch",
        ),
    )
    for key, expected, reason in checks:
        if manifest.get(key) != expected:
            raise RecoveryRejectedError(reason, f"Recovery manifest field {key!r} differs.")


def _validated_lineage(manifest: dict[str, Any], source_run_id: str) -> tuple[str, ...]:
    raw_lineage = manifest.get("recovery_lineage", [])
    if not isinstance(raw_lineage, list):
        raise RecoveryRejectedError("source_lineage_invalid", "Recovery lineage must be a list.")
    lineage = tuple(str(item) for item in raw_lineage)
    if any(not item or len(item) > 64 for item in lineage):
        raise RecoveryRejectedError("source_lineage_invalid", "Recovery lineage contains an invalid run ID.")
    if len(set(lineage)) != len(lineage) or source_run_id in lineage:
        raise RecoveryRejectedError("source_lineage_invalid", "Recovery lineage contains a cycle.")
    return lineage


def _atomic_copy(source: Path, target: Path) -> None:
    temporary = target.with_suffix(f"{target.suffix}.importing")
    try:
        with source.open("rb") as source_stream, temporary.open("wb") as target_stream:
            shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)
            target_stream.flush()
            os.fsync(target_stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_utc_timestamp(value: object, *, reason: str, detail: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise RecoveryRejectedError(reason, detail)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise RecoveryRejectedError(reason, detail) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _file_signature(path: Path) -> tuple[int, int, int, int]:
    try:
        stat = path.stat()
    except OSError as exc:
        raise RecoveryRejectedError(
            "source_file_unavailable",
            f"Recovery source file could not be inspected: {type(exc).__name__}.",
        ) from exc
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _reject_post_fence_file(
    path: Path,
    *,
    interrupted_at: datetime,
    reason: str,
    detail: str,
) -> None:
    modified_at_ns = _file_signature(path)[3]
    interrupted_at_ns = int(interrupted_at.timestamp() * 1_000_000_000)
    if modified_at_ns > interrupted_at_ns:
        raise RecoveryRejectedError(reason, detail)


__all__ = [
    "RecoveryExpectations",
    "RecoveryImport",
    "RecoveryRejectedError",
    "RecoveryReport",
    "RecoverySource",
    "import_recovery_prefix",
]
