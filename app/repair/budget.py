from __future__ import annotations

import threading
import uuid
from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.repair.contracts import (
    RepairAction,
    RepairAuthorization,
    RepairBudgetLimits,
    RepairBudgetSnapshot,
    RepairReason,
    RepairReservation,
)
from app.repair.validation import validate_repair_limits


@dataclass(slots=True)
class _PendingReservation:
    reservation: RepairReservation


class UnifiedRepairBudget:
    """One reservation-based compute budget for an entire durable job run."""

    def __init__(self, limits: RepairBudgetLimits) -> None:
        validate_repair_limits(limits)
        self.limits = limits
        self._attempts_used = 0
        self._chunk_repairs_used = 0
        self._slice_repairs_used = 0
        self._language_retries_used = 0
        self._extra_audio_seconds_used = 0.0
        self._wall_seconds_used = 0.0
        self._attempts_per_chunk: Counter[str] = Counter()
        self._pending: dict[str, _PendingReservation] = {}
        self._lock = threading.RLock()

    @property
    def max_chunk_retries(self) -> int:
        return self.limits.max_attempts_per_chunk

    @property
    def max_job_retries(self) -> int:
        # Compatibility view: historical orchestrator telemetry exposed only
        # chunk-retry capacity, while the unified budget also includes slice and
        # language actions.
        return self.limits.max_chunk_repairs

    @property
    def used_job_retries(self) -> int:
        return self._attempts_used

    @property
    def remaining_job_retries(self) -> int:
        return max(0, self.limits.max_attempts_per_job - self._attempts_used - len(self._pending))

    @property
    def exhausted(self) -> bool:
        with self._lock:
            if self.remaining_job_retries <= 0:
                return True
            if self._wall_seconds_used >= self.limits.max_wall_seconds:
                return True
            if self._extra_audio_seconds_used >= self.limits.max_extra_audio_seconds:
                return True
            component_capacity = (
                max(0, self.limits.max_chunk_repairs - self._chunk_repairs_used)
                + max(0, self.limits.max_slice_repairs - self._slice_repairs_used)
                + max(0, self.limits.max_language_retries - self._language_retries_used)
            )
            return component_capacity <= 0

    def is_pending(self, reservation: RepairReservation) -> bool:
        with self._lock:
            return reservation.reservation_id in self._pending

    def snapshot(self) -> RepairBudgetSnapshot:
        with self._lock:
            return RepairBudgetSnapshot(
                attempts_used=self._attempts_used,
                chunk_repairs_used=self._chunk_repairs_used,
                slice_repairs_used=self._slice_repairs_used,
                language_retries_used=self._language_retries_used,
                extra_audio_seconds_used=self._extra_audio_seconds_used,
                wall_seconds_used=self._wall_seconds_used,
                reservations_active=len(self._pending),
                attempts_per_chunk=tuple(sorted(self._attempts_per_chunk.items())),
            )

    def try_reserve(
        self,
        *,
        chunk_id: str,
        action: RepairAction,
        reason: RepairReason,
        audio_seconds: float,
        expected_wall_seconds: float = 0.0,
    ) -> RepairAuthorization:
        if action not in {
            RepairAction.CHUNK_RETRY,
            RepairAction.SLICE_REPAIR,
            RepairAction.LANGUAGE_RETRY,
        }:
            raise ValueError(f"Action {action.value!r} does not spend repair budget.")
        with self._lock:
            blocked_reason = self._blocked_reason(
                chunk_id=chunk_id,
                action=action,
                audio_seconds=audio_seconds,
                expected_wall_seconds=expected_wall_seconds,
            )
            if blocked_reason is not None:
                return RepairAuthorization(allowed=False, blocked_reason=blocked_reason)
            reservation = RepairReservation(
                reservation_id=uuid.uuid4().hex,
                chunk_id=chunk_id,
                action=action,
                reason=reason,
                audio_seconds=max(0.0, float(audio_seconds)),
                budget_before=self.snapshot(),
            )
            self._pending[reservation.reservation_id] = _PendingReservation(reservation)
            return RepairAuthorization(allowed=True, reservation=reservation)

    def commit(self, reservation: RepairReservation, *, wall_seconds: float) -> RepairBudgetSnapshot:
        with self._lock:
            pending = self._pending.pop(reservation.reservation_id, None)
            if pending is None:
                raise RuntimeError(f"Unknown or already finalized repair reservation: {reservation.reservation_id}")
            self._attempts_used += 1
            self._attempts_per_chunk[reservation.chunk_id] += 1
            if reservation.action is RepairAction.CHUNK_RETRY:
                self._chunk_repairs_used += 1
            elif reservation.action is RepairAction.SLICE_REPAIR:
                self._slice_repairs_used += 1
            elif reservation.action is RepairAction.LANGUAGE_RETRY:
                self._language_retries_used += 1
            self._extra_audio_seconds_used += max(0.0, reservation.audio_seconds)
            self._wall_seconds_used += max(0.0, float(wall_seconds))
            return self.snapshot()

    def rollback(self, reservation: RepairReservation) -> RepairBudgetSnapshot:
        with self._lock:
            pending = self._pending.pop(reservation.reservation_id, None)
            if pending is None:
                raise RuntimeError(
                    f"Unknown or already finalized repair reservation: {reservation.reservation_id}"
                )
            return self.snapshot()

    def restore(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._attempts_used = max(0, int(payload.get("attempts_used", 0) or 0))
            self._chunk_repairs_used = max(0, int(payload.get("chunk_repairs_used", 0) or 0))
            self._slice_repairs_used = max(0, int(payload.get("slice_repairs_used", 0) or 0))
            self._language_retries_used = max(0, int(payload.get("language_retries_used", 0) or 0))
            self._extra_audio_seconds_used = max(
                0.0, float(payload.get("extra_audio_seconds_used", 0.0) or 0.0)
            )
            self._wall_seconds_used = max(0.0, float(payload.get("wall_seconds_used", 0.0) or 0.0))
            self._attempts_per_chunk = Counter(
                {
                    str(key): max(0, int(value))
                    for key, value in dict(payload.get("attempts_per_chunk", {})).items()
                }
            )
            self._pending.clear()
            self._validate_restored_state()

    def to_dict(self) -> dict[str, Any]:
        snapshot = self.snapshot().to_dict()
        snapshot.update(
            {
                "limits": self.limits.to_dict(),
                "remaining_job_retries": self.remaining_job_retries,
                "exhausted": self.exhausted,
            }
        )
        return snapshot

    def _blocked_reason(
        self,
        *,
        chunk_id: str,
        action: RepairAction,
        audio_seconds: float,
        expected_wall_seconds: float,
    ) -> str | None:
        pending_count = len(self._pending)
        if self._attempts_used + pending_count >= self.limits.max_attempts_per_job:
            return "max_attempts_per_job"
        chunk_pending = sum(
            1 for item in self._pending.values() if item.reservation.chunk_id == chunk_id
        )
        if self._attempts_per_chunk[chunk_id] + chunk_pending >= self.limits.max_attempts_per_chunk:
            return "max_attempts_per_chunk"
        if action is RepairAction.CHUNK_RETRY:
            pending = sum(
                1 for item in self._pending.values() if item.reservation.action is RepairAction.CHUNK_RETRY
            )
            if self._chunk_repairs_used + pending >= self.limits.max_chunk_repairs:
                return "max_chunk_repairs"
        elif action is RepairAction.SLICE_REPAIR:
            pending = sum(
                1 for item in self._pending.values() if item.reservation.action is RepairAction.SLICE_REPAIR
            )
            if self._slice_repairs_used + pending >= self.limits.max_slice_repairs:
                return "max_slice_repairs"
        elif action is RepairAction.LANGUAGE_RETRY:
            pending = sum(
                1
                for item in self._pending.values()
                if item.reservation.action is RepairAction.LANGUAGE_RETRY
            )
            if self._language_retries_used + pending >= self.limits.max_language_retries:
                return "max_language_retries"
        reserved_audio = sum(item.reservation.audio_seconds for item in self._pending.values())
        if self._extra_audio_seconds_used + reserved_audio + max(0.0, audio_seconds) > self.limits.max_extra_audio_seconds:
            return "max_extra_audio_seconds"
        if self._wall_seconds_used + max(0.0, expected_wall_seconds) >= self.limits.max_wall_seconds:
            return "max_wall_seconds"
        return None

    def _validate_restored_state(self) -> None:
        if self._attempts_used > self.limits.max_attempts_per_job:
            raise RuntimeError("Restored repair state exceeds max_attempts_per_job.")
        if self._chunk_repairs_used > self.limits.max_chunk_repairs:
            raise RuntimeError("Restored repair state exceeds max_chunk_repairs.")
        if self._slice_repairs_used > self.limits.max_slice_repairs:
            raise RuntimeError("Restored repair state exceeds max_slice_repairs.")
        if self._language_retries_used > self.limits.max_language_retries:
            raise RuntimeError("Restored repair state exceeds max_language_retries.")
        if self._extra_audio_seconds_used > self.limits.max_extra_audio_seconds + 1e-6:
            raise RuntimeError("Restored repair state exceeds max_extra_audio_seconds.")
        if self._wall_seconds_used > self.limits.max_wall_seconds + 1e-6:
            raise RuntimeError("Restored repair state exceeds max_wall_seconds.")
        if any(value > self.limits.max_attempts_per_chunk for value in self._attempts_per_chunk.values()):
            raise RuntimeError("Restored repair state exceeds max_attempts_per_chunk.")
