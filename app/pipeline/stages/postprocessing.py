from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.core.models import TranscriptSegment
from app.pipeline.context import PipelineContext
from app.pipeline.errors import StageValidationError
from app.pipeline.serialization import clone_segments, segments_from_payload, segments_to_payload
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import PostprocessingArtifact
from app.pipeline.validation import validate_segments

_WORD_RE = re.compile(r"[\w']+", flags=re.UNICODE)


@dataclass(frozen=True, slots=True)
class PostprocessingInput:
    segments: tuple[TranscriptSegment, ...]
    audio_duration_seconds: float
    correction_identity: str
    implementation_identity: str


class TranscriptPostprocessingStage(JsonPipelineStage[PostprocessingInput, PostprocessingArtifact]):
    stage_id = "postprocessing"
    stage_version = "2"
    stage_label = "Applying deterministic transcript postprocessing"
    dependencies = ("assembly",)

    def __init__(self, processor: Callable[[list[TranscriptSegment]], list[TranscriptSegment]]) -> None:
        self._processor = processor

    def fingerprint_payload(self, context: PipelineContext, stage_input: PostprocessingInput) -> Any:
        return {
            "segments": [segment.to_dict() for segment in stage_input.segments],
            "audio_duration_seconds": stage_input.audio_duration_seconds,
            "correction_identity": stage_input.correction_identity,
            "implementation_identity": stage_input.implementation_identity,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(self, context: PipelineContext, stage_input: PostprocessingInput) -> PostprocessingArtifact:
        source = clone_segments(list(stage_input.segments))
        processed = self._processor(source)
        return PostprocessingArtifact(
            segments=processed,
            source_token_count=_token_count(source),
            output_token_count=_token_count(processed),
        )

    def validate(self, value: PostprocessingArtifact) -> None:
        validate_segments(value.segments)
        if value.output_token_count < 0 or value.source_token_count < 0:
            raise StageValidationError("Postprocessing token counters cannot be negative.")
        if value.source_token_count > 0 and value.output_token_count == 0:
            raise StageValidationError("Postprocessing removed all spoken tokens.")

    def encode(self, value: PostprocessingArtifact) -> dict[str, Any]:
        return {
            "segments": segments_to_payload(value.segments),
            "source_token_count": value.source_token_count,
            "output_token_count": value.output_token_count,
            "warnings": list(value.warnings),
        }

    def decode(self, payload: dict[str, Any]) -> PostprocessingArtifact:
        return PostprocessingArtifact(
            segments=segments_from_payload(list(payload.get("segments", []))),
            source_token_count=int(payload.get("source_token_count", 0) or 0),
            output_token_count=int(payload.get("output_token_count", 0) or 0),
            warnings=list(payload.get("warnings", [])),
        )


def _token_count(segments: list[TranscriptSegment]) -> int:
    return sum(len(_WORD_RE.findall(segment.text)) for segment in segments)
