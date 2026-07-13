from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Generic, TypeVar

from app.pipeline.context import PipelineContext
from app.pipeline.fingerprints import hash_file

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class JsonPipelineStage(ABC, Generic[InputT, OutputT]):
    stage_id: str
    stage_version: str = "1"
    stage_label: str = "Pipeline stage"
    dependencies: tuple[str, ...] = ()
    cacheable: bool = True
    artifact_schema_version: str = "1"

    @abstractmethod
    def fingerprint_payload(self, context: PipelineContext, stage_input: InputT) -> Any:
        """Return only the inputs that can change this stage's semantic output."""

    @abstractmethod
    def execute(self, context: PipelineContext, stage_input: InputT) -> OutputT:
        """Execute the stage without publishing its cache artifact."""

    @abstractmethod
    def encode(self, value: OutputT) -> dict[str, Any]:
        """Serialize the immutable output to a deterministic JSON payload."""

    @abstractmethod
    def decode(self, payload: dict[str, Any]) -> OutputT:
        """Restore a typed stage output from its JSON cache artifact."""

    def validate(self, value: OutputT) -> None:
        """Raise StageValidationError when the output violates stage invariants."""


    def code_fingerprint_payload(self) -> Any:
        source = inspect.getsourcefile(type(self))
        if source is None:
            return {"class": f"{type(self).__module__}.{type(self).__qualname__}"}
        path = Path(source)
        return {
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "source_sha256": hash_file(path) if path.is_file() else None,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        plan = context.execution_plan
        if plan is None:
            return None
        return {
            "plan_version": plan.plan_version,
            "plan_hash": plan.plan_hash,
        }
