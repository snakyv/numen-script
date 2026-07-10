from __future__ import annotations

from dataclasses import dataclass

from app.core.models import SpeechWindowPlan
from app.segmentation.contracts import SegmentationOwner


@dataclass(frozen=True, slots=True)
class OwnershipResolution:
    planned_owner: SegmentationOwner
    effective_owner: SegmentationOwner
    fallback_used: bool
    fallback_reason: str | None = None


def resolve_segmentation_owner(
    *,
    planned_owner: SegmentationOwner,
    fallback_owner: SegmentationOwner,
    speech_plan: SpeechWindowPlan,
) -> OwnershipResolution:
    """Resolve one exclusive runtime owner without mutating the execution plan."""

    if planned_owner is not SegmentationOwner.EXTERNAL_VAD:
        return OwnershipResolution(
            planned_owner=planned_owner,
            effective_owner=planned_owner,
            fallback_used=False,
        )

    if speech_plan.enabled and speech_plan.windows:
        return OwnershipResolution(
            planned_owner=planned_owner,
            effective_owner=SegmentationOwner.EXTERNAL_VAD,
            fallback_used=False,
        )

    reason = speech_plan.error or "external_vad_returned_no_speech_windows"
    return OwnershipResolution(
        planned_owner=planned_owner,
        effective_owner=fallback_owner,
        fallback_used=True,
        fallback_reason=reason,
    )
