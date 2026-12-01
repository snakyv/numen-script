from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError

if TYPE_CHECKING:
    from app.planning import ResolvedExecutionPlan


@dataclass(frozen=True, slots=True)
class PipelineContext:
    execution_id: str
    job_id: str | None
    run_id: str | None
    input_path: Path
    output_directory: Path
    logger: logging.Logger
    execution_plan: ResolvedExecutionPlan | None = None
    cancellation_check: Callable[[], bool] | None = None
    ownership_check: Callable[[], bool] | None = None
    event_callback: Callable[[str, str], None] | None = None
    stage_callback: Callable[[str, str], None] | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def with_plan(self, plan: ResolvedExecutionPlan) -> PipelineContext:
        return replace(self, execution_plan=plan)

    def check_ownership(self, *, boundary: str) -> None:
        """Fail closed when the durable run lease is no longer owned."""

        if self.ownership_check is not None and not self.ownership_check():
            raise PipelineOwnershipLostError(
                f"Pipeline run ownership was lost at stage boundary: {boundary}"
            )

    def check_cancelled(self, *, boundary: str) -> None:
        self.check_ownership(boundary=boundary)
        if self.cancellation_check is not None and self.cancellation_check():
            raise PipelineCancelledError(f"Pipeline cancelled at stage boundary: {boundary}")

    def emit(self, stage: str, message: str) -> None:
        if self.event_callback is None:
            return
        try:
            self.event_callback(stage, message)
        except Exception:
            self.logger.debug("Pipeline stage event callback failed", exc_info=True)

    def stage_boundary(self, stage_id: str, state: str) -> None:
        # Unlike human-readable progress events, this is a control-plane signal.
        # Failure to deliver it must not silently disable the supervisor.
        if self.stage_callback is not None:
            self.stage_callback(stage_id, state)
