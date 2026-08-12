from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.evaluation.reference_schema import (
    LEGACY_REFERENCE_SCHEMA_VERSION,
    BenchmarkReference,
    ReferenceRegion,
    ReferenceWord,
)


@dataclass(frozen=True, slots=True)
class ReferenceEvidenceTrust:
    """Release eligibility for reference evidence, independent of its presence."""

    release_silence_regions: tuple[ReferenceRegion, ...]
    diagnostic_silence_regions: tuple[ReferenceRegion, ...]
    timed_words: tuple[ReferenceWord, ...]
    timed_words_release_eligible: bool
    silence_release_reason: str
    timed_words_release_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "release_silence_region_count": len(self.release_silence_regions),
            "diagnostic_silence_region_count": len(self.diagnostic_silence_regions),
            "silence_release_reason": self.silence_release_reason,
            "timed_word_count": len(self.timed_words),
            "timed_words_release_eligible": self.timed_words_release_eligible,
            "timed_words_release_reason": self.timed_words_release_reason,
        }


def classify_reference_evidence(reference: BenchmarkReference) -> ReferenceEvidenceTrust:
    release_regions, diagnostic_regions, silence_reason = _classify_silence_regions(reference)
    timed_words = tuple(reference.all_words)
    timed_words_eligible, timed_words_reason = _classify_timed_words(reference)
    return ReferenceEvidenceTrust(
        release_silence_regions=release_regions,
        diagnostic_silence_regions=diagnostic_regions,
        timed_words=timed_words,
        timed_words_release_eligible=timed_words_eligible,
        silence_release_reason=silence_reason,
        timed_words_release_reason=timed_words_reason,
    )


def _classify_silence_regions(
    reference: BenchmarkReference,
) -> tuple[tuple[ReferenceRegion, ...], tuple[ReferenceRegion, ...], str]:
    regions = tuple(reference.silence_regions)
    if not regions:
        return (), (), "no_structured_silence_regions"

    explicit_regions = tuple(region for region in regions if not _is_candidate_region(region))
    if reference.schema_version == LEGACY_REFERENCE_SCHEMA_VERSION:
        if explicit_regions:
            diagnostic = tuple(region for region in regions if region not in explicit_regions)
            return explicit_regions, diagnostic, "legacy_explicit_silence_regions"
        return (), regions, "legacy_regions_are_only_unverified_candidates"

    provenance = reference.provenance
    human_reviewed = bool(
        provenance is not None
        and provenance.annotation_state in {"reviewed", "frozen"}
        and provenance.annotator_id
        and provenance.reviewer_id
        and provenance.annotator_id != provenance.reviewer_id
        and "silence" in provenance.reviewed_components
    )
    provenance_metadata = {} if provenance is None else provenance.metadata
    automatic_candidates = bool(provenance_metadata.get("silence_regions_are_automatic_candidates"))
    reference_requires_review = bool(
        reference.metadata.get("silence_review_required") or reference.metadata.get("scaffolded")
    )
    if human_reviewed and not automatic_candidates and not reference_requires_review:
        if explicit_regions:
            diagnostic = tuple(region for region in regions if region not in explicit_regions)
            return explicit_regions, diagnostic, "human_reviewed_silence_component"
        return (), regions, "reviewed_reference_has_no_explicit_silence_regions"
    if automatic_candidates:
        reason = "silence_regions_are_automatic_candidates"
    elif reference_requires_review:
        reason = "silence_component_requires_human_review"
    else:
        reason = "silence_component_is_not_human_reviewed"
    return (), regions, reason


def _classify_timed_words(reference: BenchmarkReference) -> tuple[bool, str]:
    if not reference.all_words:
        return False, "no_timed_reference_words"
    if reference.schema_version == LEGACY_REFERENCE_SCHEMA_VERSION:
        return True, "legacy_explicit_timed_words"

    provenance = reference.provenance
    reviewed_words = bool(
        provenance is not None
        and provenance.annotation_state in {"reviewed", "frozen"}
        and provenance.annotator_id
        and provenance.reviewer_id
        and provenance.annotator_id != provenance.reviewer_id
        and "words" in provenance.reviewed_components
        and not provenance.automated_transcript_used
    )
    upstream_manual_words = bool(
        reference.metadata.get("upstream_manual_annotations")
        and provenance is not None
        and provenance.source_revision
        and not provenance.automated_transcript_used
    )
    if reviewed_words:
        return True, "human_reviewed_timed_words"
    if upstream_manual_words:
        return True, "upstream_manual_timed_words"
    return False, "timed_words_are_not_verified_human_annotations"


def _is_candidate_region(region: ReferenceRegion) -> bool:
    label = region.label.strip().casefold()
    return any(marker in label for marker in ("candidate", "automatic", "unverified"))
