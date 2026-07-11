from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from app.repair.contracts import (
    RepairAction,
    RepairBudgetSnapshot,
    RepairLedgerEntry,
    RepairOutcome,
    RepairReason,
)


class RepairLedger:
    """Append-only audit ledger for every repair authorization and decision."""

    def __init__(self) -> None:
        self._entries: list[RepairLedgerEntry] = []

    @property
    def entries(self) -> tuple[RepairLedgerEntry, ...]:
        return tuple(self._entries)

    def append(
        self,
        *,
        chunk_id: str,
        action: RepairAction,
        reason: RepairReason,
        candidate_id: str | None,
        parent_candidate_id: str | None,
        budget_before: RepairBudgetSnapshot,
        budget_after: RepairBudgetSnapshot,
        accepted: bool,
        outcome: RepairOutcome,
        explanation: str,
    ) -> RepairLedgerEntry:
        entry = RepairLedgerEntry(
            sequence=len(self._entries) + 1,
            chunk_id=chunk_id,
            action=action,
            reason=reason,
            candidate_id=candidate_id,
            parent_candidate_id=parent_candidate_id,
            budget_before=budget_before,
            budget_after=budget_after,
            accepted=accepted,
            outcome=outcome,
            explanation=explanation,
            timestamp_utc=datetime.now(UTC).isoformat(),
        )
        self._entries.append(entry)
        return entry

    @property
    def hash(self) -> str:
        payload = json.dumps(
            [entry.to_dict() for entry in self._entries],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "hash": self.hash,
            "entries": [entry.to_dict() for entry in self._entries],
        }

    def restore(self, payload: dict[str, Any]) -> None:
        self._entries.clear()
        for expected_sequence, raw in enumerate(payload.get("entries", []), start=1):
            sequence = int(raw["sequence"])
            if sequence != expected_sequence:
                self._entries.clear()
                raise RuntimeError(
                    "Repair ledger sequence is not contiguous; resume state may be corrupted."
                )
            before = _snapshot_from_dict(raw.get("budget_before", {}))
            after = _snapshot_from_dict(raw.get("budget_after", {}))
            self._entries.append(
                RepairLedgerEntry(
                    sequence=sequence,
                    chunk_id=str(raw["chunk_id"]),
                    action=RepairAction(str(raw["action"])),
                    reason=RepairReason(str(raw["reason"])),
                    candidate_id=raw.get("candidate_id"),
                    parent_candidate_id=raw.get("parent_candidate_id"),
                    budget_before=before,
                    budget_after=after,
                    accepted=bool(raw.get("accepted", False)),
                    outcome=RepairOutcome(str(raw["outcome"])),
                    explanation=str(raw.get("explanation", "")),
                    timestamp_utc=str(raw.get("timestamp_utc", "")),
                )
            )
        expected = payload.get("hash")
        if expected is not None and expected != self.hash:
            self._entries.clear()
            raise RuntimeError("Repair ledger hash mismatch; resume state may be corrupted.")


def _snapshot_from_dict(payload: dict[str, Any]) -> RepairBudgetSnapshot:
    attempts = dict(payload.get("attempts_per_chunk", {}))
    return RepairBudgetSnapshot(
        attempts_used=int(payload.get("attempts_used", 0) or 0),
        chunk_repairs_used=int(payload.get("chunk_repairs_used", 0) or 0),
        slice_repairs_used=int(payload.get("slice_repairs_used", 0) or 0),
        language_retries_used=int(payload.get("language_retries_used", 0) or 0),
        extra_audio_seconds_used=float(payload.get("extra_audio_seconds_used", 0.0) or 0.0),
        wall_seconds_used=float(payload.get("wall_seconds_used", 0.0) or 0.0),
        reservations_active=int(payload.get("reservations_active", 0) or 0),
        attempts_per_chunk=tuple(sorted((str(key), int(value)) for key, value in attempts.items())),
    )
