from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from app.segmentation.contracts import AudioChunk, SegmentationOwner


@dataclass(slots=True)
class SegmentationReport:
    """Auditable runtime report for segmentation ownership and boundaries."""

    planned_owner: SegmentationOwner
    effective_owner: SegmentationOwner
    audio_duration_seconds: float
    speech_window_count: int
    raw_speech_window_count: int
    speech_duration_seconds: float
    speech_ratio: float | None
    chunk_count: int
    padding_seconds: float
    configured_overlap_seconds: float
    max_chunk_duration_seconds: float
    average_chunk_duration_seconds: float
    speech_window_plan_hash: str
    chunk_plan_hash: str
    fallback_used: bool = False
    fallback_reason: str | None = None
    internal_vad_calls: int = 0
    boundary_duplicates_removed: int = 0
    boundary_prefix_words_removed: int = 0
    timestamp_repairs: int = 0
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        *,
        planned_owner: SegmentationOwner,
        effective_owner: SegmentationOwner,
        audio_duration_seconds: float,
        speech_plan: Any,
        chunks: list[AudioChunk],
        padding_seconds: float,
        configured_overlap_seconds: float,
        speech_window_plan_hash: str,
        chunk_plan_hash: str,
        fallback_used: bool,
        fallback_reason: str | None,
        warnings: list[str] | None = None,
    ) -> SegmentationReport:
        durations = [chunk.duration for chunk in chunks]
        return cls(
            planned_owner=planned_owner,
            effective_owner=effective_owner,
            audio_duration_seconds=round(float(audio_duration_seconds), 6),
            speech_window_count=int(getattr(speech_plan, "count", 0) or 0),
            raw_speech_window_count=int(getattr(speech_plan, "raw_window_count", 0) or 0),
            speech_duration_seconds=round(
                float(getattr(speech_plan, "speech_duration_seconds", 0.0) or 0.0), 6
            ),
            speech_ratio=getattr(speech_plan, "speech_ratio", None),
            chunk_count=len(chunks),
            padding_seconds=round(float(padding_seconds), 6),
            configured_overlap_seconds=round(float(configured_overlap_seconds), 6),
            max_chunk_duration_seconds=round(max(durations), 6) if durations else 0.0,
            average_chunk_duration_seconds=(round(sum(durations) / len(durations), 6) if durations else 0.0),
            speech_window_plan_hash=speech_window_plan_hash,
            chunk_plan_hash=chunk_plan_hash,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            warnings=list(warnings or []),
        )

    def register_chunk_stats(self, stats: dict[str, Any]) -> None:
        orchestrator = stats.get("orchestrator")
        if isinstance(orchestrator, dict):
            attempts = orchestrator.get("attempts")
            if isinstance(attempts, list):
                self.internal_vad_calls += sum(
                    1
                    for attempt in attempts
                    if isinstance(attempt, dict)
                    and isinstance(attempt.get("stats"), dict)
                    and bool(attempt["stats"].get("vad_filter"))
                )
                return
        if bool(stats.get("vad_filter")):
            self.internal_vad_calls += 1

    def validate_runtime_invariants(self) -> None:
        if self.effective_owner is SegmentationOwner.EXTERNAL_VAD and self.internal_vad_calls > 0:
            raise RuntimeError(
                "Segmentation invariant violated: external VAD owned the chunks "
                f"but internal ASR VAD ran {self.internal_vad_calls} time(s)."
            )
        if self.effective_owner is SegmentationOwner.INTERNAL_ASR_VAD and self.speech_window_count > 0:
            raise RuntimeError(
                "Segmentation invariant violated: internal ASR VAD owned the chunks "
                "but external speech windows were used."
            )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["planned_owner"] = self.planned_owner.value
        payload["effective_owner"] = self.effective_owner.value
        return payload
