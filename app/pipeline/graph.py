from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from typing import Any

from app.pipeline.errors import StageDependencyError
from app.pipeline.stage import JsonPipelineStage


class PipelineGraph:
    def __init__(self, stages: Iterable[JsonPipelineStage[Any, Any]]) -> None:
        stage_list = tuple(stages)
        self._stages = {stage.stage_id: stage for stage in stage_list}
        if len(self._stages) != len(stage_list):
            raise StageDependencyError("Duplicate stage IDs are not allowed.")
        self._validate()

    def _validate(self) -> None:
        indegree = {stage_id: 0 for stage_id in self._stages}
        outgoing: dict[str, list[str]] = defaultdict(list)
        for stage_id, stage in self._stages.items():
            for dependency in stage.dependencies:
                if dependency not in self._stages:
                    raise StageDependencyError(
                        f"Stage {stage_id!r} depends on unknown stage {dependency!r}."
                    )
                indegree[stage_id] += 1
                outgoing[dependency].append(stage_id)
        queue = deque(sorted(stage_id for stage_id, degree in indegree.items() if degree == 0))
        visited: list[str] = []
        while queue:
            current = queue.popleft()
            visited.append(current)
            for downstream in sorted(outgoing[current]):
                indegree[downstream] -= 1
                if indegree[downstream] == 0:
                    queue.append(downstream)
        if len(visited) != len(self._stages):
            raise StageDependencyError("Pipeline stage graph contains a dependency cycle.")

    def topological_order(self) -> tuple[str, ...]:
        indegree = {stage_id: 0 for stage_id in self._stages}
        outgoing: dict[str, list[str]] = defaultdict(list)
        for stage_id, stage in self._stages.items():
            for dependency in stage.dependencies:
                indegree[stage_id] += 1
                outgoing[dependency].append(stage_id)
        queue = deque(sorted(stage_id for stage_id, degree in indegree.items() if degree == 0))
        result: list[str] = []
        while queue:
            current = queue.popleft()
            result.append(current)
            for downstream in sorted(outgoing[current]):
                indegree[downstream] -= 1
                if indegree[downstream] == 0:
                    queue.append(downstream)
        return tuple(result)

    def downstream_of(self, stage_id: str) -> tuple[str, ...]:
        if stage_id not in self._stages:
            return ()
        result: set[str] = set()
        queue = deque([stage_id])
        while queue:
            current = queue.popleft()
            for candidate, stage in self._stages.items():
                if current in stage.dependencies and candidate not in result:
                    result.add(candidate)
                    queue.append(candidate)
        return tuple(item for item in self.topological_order() if item in result)
