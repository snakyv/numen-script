from __future__ import annotations

import math
import time
from collections.abc import Callable


class StageDeadlineMonitor:
    """Per-request watchdog driven only by typed, run-fenced boundaries."""

    def __init__(
        self, seconds: float, *, enforced: bool,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, int | float)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError("Stage deadline must be positive and finite.")
        self.seconds = seconds
        self.enforced = enforced
        self._clock = clock
        self._started = clock()
        self.stage_id = "process_startup"
        self._active_stage: str | None = None

    def observe(self, stage_id: object, state: object) -> None:
        if not isinstance(stage_id, str) or not stage_id or len(stage_id) > 128:
            raise RuntimeError("Invalid stage boundary identity.")
        if state == "started":
            if self._active_stage is not None:
                raise RuntimeError("Stage started before the previous boundary completed.")
            self._active_stage = stage_id
            self.stage_id = stage_id
        elif state in {"finished", "reused"}:
            if self._active_stage != stage_id:
                raise RuntimeError("Stage boundary does not match the active stage.")
            self._active_stage = None
            self.stage_id = "between_stages"
        else:
            raise RuntimeError("Invalid stage boundary state.")
        self._started = self._clock()

    @property
    def expired(self) -> bool:
        return self.enforced and self._clock() - self._started >= self.seconds