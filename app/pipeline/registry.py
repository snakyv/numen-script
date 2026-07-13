from __future__ import annotations

from typing import Any

from app.pipeline.errors import StageDependencyError
from app.pipeline.stage import JsonPipelineStage


class StageRegistry:
    def __init__(self) -> None:
        self._stages: dict[str, JsonPipelineStage[Any, Any]] = {}

    def register(self, stage: JsonPipelineStage[Any, Any]) -> None:
        if stage.stage_id in self._stages:
            raise StageDependencyError(f"Stage already registered: {stage.stage_id}")
        self._stages[stage.stage_id] = stage

    def get(self, stage_id: str) -> JsonPipelineStage[Any, Any]:
        try:
            return self._stages[stage_id]
        except KeyError as exc:
            raise StageDependencyError(f"Unknown pipeline stage: {stage_id}") from exc

    def values(self) -> tuple[JsonPipelineStage[Any, Any], ...]:
        return tuple(self._stages.values())
