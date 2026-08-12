from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.evaluation.reference_schema import ReferenceRegion, ReferenceWord, reference_from_dict
from app.evaluation.reference_trust import classify_reference_evidence


@dataclass(frozen=True, slots=True)
class ReferenceTranscript:
    """Ground-truth transcript used for WER/CER evaluation."""

    text: str
    source_path: str
    metadata: dict[str, Any] = field(default_factory=dict)
    silence_regions: tuple[ReferenceRegion, ...] = ()
    release_silence_regions: tuple[ReferenceRegion, ...] = ()
    diagnostic_silence_regions: tuple[ReferenceRegion, ...] = ()
    timed_words: tuple[ReferenceWord, ...] = ()
    timed_words_release_eligible: bool = False
    silence_release_reason: str = "no_structured_silence_regions"
    timed_words_release_reason: str = "no_timed_reference_words"
    schema_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _join_segment_text(payload: dict[str, Any]) -> str | None:
    segments = payload.get("segments")

    if not isinstance(segments, list):
        return None

    lines: list[str] = []

    for item in segments:
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("text", "")).strip()
        else:
            text = ""

        if text:
            lines.append(text)

    return "\n".join(lines).strip()


def _extract_text_from_json(payload: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(payload, str):
        return payload.strip(), {}

    if not isinstance(payload, dict):
        raise ValueError("Reference JSON must be an object, string, or contain a segments list.")

    for key in ("text", "reference_text", "transcript", "ground_truth"):
        value = payload.get(key)

        if isinstance(value, str) and value.strip():
            metadata = {k: v for k, v in payload.items() if k != key}
            return value.strip(), metadata

    segment_text = _join_segment_text(payload)

    if segment_text:
        metadata = {k: v for k, v in payload.items() if k != "segments"}
        return segment_text, metadata

    raise ValueError(
        "Reference JSON does not contain usable text. Expected one of: "
        "text, reference_text, transcript, ground_truth, or segments[].text."
    )


def load_reference(path: Path | str | None) -> ReferenceTranscript | None:
    """Load a ground-truth transcript from TXT or JSON.

    Args:
        path: Path to a .txt or .json file. If None, evaluation works in
            performance-only mode and returns None.

    Returns:
        ReferenceTranscript or None.
    """

    if path is None:
        return None

    reference_path = Path(path)

    if not reference_path.exists():
        raise FileNotFoundError(f"Reference transcript not found: {reference_path}")

    suffix = reference_path.suffix.lower()

    if suffix == ".txt":
        return ReferenceTranscript(
            text=reference_path.read_text(encoding="utf-8").strip(),
            source_path=str(reference_path),
            metadata={"format": "txt"},
        )

    if suffix == ".json":
        payload = json.loads(reference_path.read_text(encoding="utf-8"))
        text, metadata = _extract_text_from_json(payload)
        metadata.setdefault("format", "json")
        silence_regions: tuple[ReferenceRegion, ...] = ()
        release_silence_regions: tuple[ReferenceRegion, ...] = ()
        diagnostic_silence_regions: tuple[ReferenceRegion, ...] = ()
        timed_words: tuple[ReferenceWord, ...] = ()
        timed_words_release_eligible = False
        silence_release_reason = "no_structured_silence_regions"
        timed_words_release_reason = "no_timed_reference_words"
        schema_version: int | None = None
        if isinstance(payload, dict) and any(
            key in payload
            for key in ("schema_version", "silence_regions", "boundary_events", "words")
        ):
            structured = reference_from_dict(payload)
            text = structured.text
            silence_regions = structured.silence_regions
            trust = classify_reference_evidence(structured)
            release_silence_regions = trust.release_silence_regions
            diagnostic_silence_regions = trust.diagnostic_silence_regions
            silence_release_reason = trust.silence_release_reason
            timed_words = trust.timed_words
            timed_words_release_eligible = trust.timed_words_release_eligible
            timed_words_release_reason = trust.timed_words_release_reason
            schema_version = structured.schema_version
            metadata["structured_reference"] = True
            metadata["silence_region_count"] = len(silence_regions)
            metadata["reference_evidence_trust"] = trust.to_dict()
            if structured.provenance is not None:
                metadata["reference_provenance"] = structured.provenance.to_dict()
        return ReferenceTranscript(
            text=text,
            source_path=str(reference_path),
            metadata=metadata,
            silence_regions=silence_regions,
            release_silence_regions=release_silence_regions,
            diagnostic_silence_regions=diagnostic_silence_regions,
            timed_words=timed_words,
            timed_words_release_eligible=timed_words_release_eligible,
            silence_release_reason=silence_release_reason,
            timed_words_release_reason=timed_words_release_reason,
            schema_version=schema_version,
        )

    raise ValueError(f"Unsupported reference format: {suffix}. Use .txt or .json.")
