from __future__ import annotations

import hashlib
import json
import math
import re
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

TRANSCRIPT_SCHEMA_VERSION = 1
MAX_TRANSCRIPT_SEGMENTS = 100_000
MAX_SEGMENT_TEXT_CHARS = 50_000
MAX_TRANSCRIPT_TEXT_CHARS = 5_000_000
MAX_TRANSCRIPT_PAYLOAD_BYTES = 16 * 1024 * 1024
MAX_SEGMENT_ID_CHARS = 128
MAX_SPEAKER_NAME_CHARS = 128
MAX_QUALITY_FLAGS = 32
MAX_QUALITY_FLAG_CHARS = 128

_SPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_QUALITY_LEVELS = frozenset({"normal", "warning", "danger"})
_DANGER_FLAGS = frozenset(
    {
        "possible_no_speech_hallucination",
        "high_compression_ratio",
        "too_much_text_for_duration",
        "repetition_risk",
    }
)


class TranscriptValidationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class EditableTranscriptSegment:
    id: str
    start: float
    end: float
    text: str
    speaker: str | None
    source_speaker: str | None
    quality: str
    review_priority: str
    retry_state: str
    quality_flags: tuple[str, ...]
    avg_logprob: float | None
    no_speech_prob: float | None
    compression_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "speaker": self.speaker,
            "source_speaker": self.source_speaker,
            "quality": self.quality,
            "review_priority": self.review_priority,
            "retry_state": self.retry_state,
            "quality_flags": list(self.quality_flags),
            "avg_logprob": self.avg_logprob,
            "no_speech_prob": self.no_speech_prob,
            "compression_ratio": self.compression_ratio,
        }


@dataclass(frozen=True, slots=True)
class TranscriptPayload:
    schema_version: int
    duration_seconds: float
    detected_language: str
    segments: tuple[EditableTranscriptSegment, ...]

    @property
    def speakers(self) -> tuple[str, ...]:
        return tuple(sorted({item.speaker for item in self.segments if item.speaker}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "duration_seconds": self.duration_seconds,
            "detected_language": self.detected_language,
            "segments": [item.to_dict() for item in self.segments],
        }


@dataclass(frozen=True, slots=True)
class EncodedTranscriptPayload:
    payload: TranscriptPayload
    compressed: bytes
    size_bytes: int
    sha256: str


def payload_from_result(result: Mapping[str, Any]) -> TranscriptPayload:
    raw_segments = result.get("segments")
    if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, str | bytes):
        raw_segments = []

    segments: list[EditableTranscriptSegment] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_segments):
        if not isinstance(raw, Mapping):
            raise TranscriptValidationError(f"Source segment {index} is not an object.")
        candidate = _segment_from_mapping(raw, index=index, source=True)
        identifier = candidate.id
        if identifier in seen_ids:
            identifier = f"{identifier}-{index + 1}"
            while identifier in seen_ids:
                identifier += "x"
            candidate = EditableTranscriptSegment(
                id=identifier,
                start=candidate.start,
                end=candidate.end,
                text=candidate.text,
                speaker=candidate.speaker,
                source_speaker=candidate.source_speaker,
                quality=candidate.quality,
                review_priority=candidate.review_priority,
                retry_state=candidate.retry_state,
                quality_flags=candidate.quality_flags,
                avg_logprob=candidate.avg_logprob,
                no_speech_prob=candidate.no_speech_prob,
                compression_ratio=candidate.compression_ratio,
            )
        seen_ids.add(identifier)
        segments.append(candidate)

    duration_value = result.get("total_duration")
    if duration_value is None:
        duration_value = result.get("duration_seconds")
    if duration_value is None:
        duration_value = 0.0
    duration = _finite_non_negative(duration_value, field="duration_seconds")
    duration = max(duration, max((item.end for item in segments), default=0.0))
    language = _clean_text(
        result.get("detected_language") or result.get("language") or "unknown",
        field="detected_language",
        maximum=32,
        allow_empty=False,
    )
    return validate_payload(
        TranscriptPayload(
            schema_version=TRANSCRIPT_SCHEMA_VERSION,
            duration_seconds=duration,
            detected_language=language,
            segments=tuple(segments),
        )
    )


def payload_with_segments(
    current: TranscriptPayload,
    segments: Sequence[Mapping[str, Any]],
) -> TranscriptPayload:
    if len(segments) > MAX_TRANSCRIPT_SEGMENTS:
        raise TranscriptValidationError(f"Transcript contains more than {MAX_TRANSCRIPT_SEGMENTS} segments.")
    normalized = tuple(
        _segment_from_mapping(raw, index=index, source=False) for index, raw in enumerate(segments)
    )
    return validate_payload(
        TranscriptPayload(
            schema_version=TRANSCRIPT_SCHEMA_VERSION,
            duration_seconds=current.duration_seconds,
            detected_language=current.detected_language,
            segments=normalized,
        )
    )


def validate_payload(payload: TranscriptPayload) -> TranscriptPayload:
    if payload.schema_version != TRANSCRIPT_SCHEMA_VERSION:
        raise TranscriptValidationError(f"Unsupported transcript schema version: {payload.schema_version}.")
    if len(payload.segments) > MAX_TRANSCRIPT_SEGMENTS:
        raise TranscriptValidationError(f"Transcript contains more than {MAX_TRANSCRIPT_SEGMENTS} segments.")

    total_characters = 0
    identifiers: set[str] = set()
    previous_start = -1.0
    for segment in payload.segments:
        if segment.id in identifiers:
            raise TranscriptValidationError(f"Duplicate segment id: {segment.id!r}.")
        identifiers.add(segment.id)
        if segment.start + 1e-6 < previous_start:
            raise TranscriptValidationError(f"Segment {segment.id!r} is outside chronological order.")
        if segment.end <= segment.start:
            raise TranscriptValidationError(f"Segment {segment.id!r} must have end greater than start.")
        if payload.duration_seconds > 0 and segment.end > payload.duration_seconds + 1.0:
            raise TranscriptValidationError(f"Segment {segment.id!r} exceeds the source media duration.")
        previous_start = segment.start
        total_characters += len(segment.text)
        if total_characters > MAX_TRANSCRIPT_TEXT_CHARS:
            raise TranscriptValidationError(
                f"Transcript text exceeds {MAX_TRANSCRIPT_TEXT_CHARS} characters."
            )

    raw = canonical_payload_bytes(payload)
    if len(raw) > MAX_TRANSCRIPT_PAYLOAD_BYTES:
        raise TranscriptValidationError(f"Transcript payload exceeds {MAX_TRANSCRIPT_PAYLOAD_BYTES} bytes.")
    return payload


def encode_payload(payload: TranscriptPayload) -> EncodedTranscriptPayload:
    validated = validate_payload(payload)
    raw = canonical_payload_bytes(validated)
    return EncodedTranscriptPayload(
        payload=validated,
        compressed=zlib.compress(raw, level=6),
        size_bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def decode_payload(compressed: bytes, *, expected_size: int, expected_sha256: str) -> TranscriptPayload:
    if expected_size < 0 or expected_size > MAX_TRANSCRIPT_PAYLOAD_BYTES:
        raise TranscriptValidationError("Stored transcript payload size is invalid.")
    decompressor = zlib.decompressobj()
    raw = decompressor.decompress(compressed, expected_size + 1)
    if (
        len(raw) > expected_size
        or not decompressor.eof
        or decompressor.unconsumed_tail
        or decompressor.unused_data
    ):
        raise TranscriptValidationError("Stored transcript payload is invalid or too large.")
    if len(raw) != expected_size:
        raise TranscriptValidationError("Stored transcript payload size does not match metadata.")
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_sha256 != expected_sha256:
        raise TranscriptValidationError("Stored transcript payload checksum mismatch.")
    try:
        decoded = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TranscriptValidationError("Stored transcript payload is not valid JSON.") from exc
    if not isinstance(decoded, Mapping):
        raise TranscriptValidationError("Stored transcript payload is not an object.")
    raw_segments = decoded.get("segments", [])
    if not isinstance(raw_segments, list):
        raise TranscriptValidationError("Stored transcript segments are not an array.")
    payload = TranscriptPayload(
        schema_version=int(decoded.get("schema_version", 0)),
        duration_seconds=_finite_non_negative(
            decoded.get("duration_seconds", 0.0),
            field="duration_seconds",
        ),
        detected_language=_clean_text(
            decoded.get("detected_language", "unknown"),
            field="detected_language",
            maximum=32,
            allow_empty=False,
        ),
        segments=tuple(
            _segment_from_mapping(item, index=index, source=False) for index, item in enumerate(raw_segments)
        ),
    )
    return validate_payload(payload)


def canonical_payload_bytes(payload: TranscriptPayload) -> bytes:
    return json.dumps(
        payload.to_dict(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _segment_from_mapping(
    raw: Mapping[str, Any],
    *,
    index: int,
    source: bool,
) -> EditableTranscriptSegment:
    identifier = _clean_text(
        raw.get("id", f"segment-{index + 1}"),
        field=f"segments[{index}].id",
        maximum=MAX_SEGMENT_ID_CHARS,
        allow_empty=False,
    )
    start = _finite_non_negative(raw.get("start", 0.0), field=f"segments[{index}].start")
    end = _finite_non_negative(raw.get("end", start), field=f"segments[{index}].end")
    if source and end <= start:
        end = start + 0.001
    text = _clean_text(
        raw.get("text", ""),
        field=f"segments[{index}].text",
        maximum=MAX_SEGMENT_TEXT_CHARS,
        allow_empty=True,
    )
    speaker = _optional_clean_text(
        raw.get("speaker"),
        field=f"segments[{index}].speaker",
        maximum=MAX_SPEAKER_NAME_CHARS,
    )
    source_speaker = _optional_clean_text(
        raw.get("source_speaker", speaker),
        field=f"segments[{index}].source_speaker",
        maximum=MAX_SPEAKER_NAME_CHARS,
    )
    raw_flags = raw.get("quality_flags", [])
    if isinstance(raw_flags, str):
        raw_flags = [item for item in raw_flags.split(",") if item.strip()]
    if not isinstance(raw_flags, Sequence) or isinstance(raw_flags, bytes):
        raise TranscriptValidationError(f"segments[{index}].quality_flags must be an array.")
    if len(raw_flags) > MAX_QUALITY_FLAGS:
        raise TranscriptValidationError(f"segments[{index}].quality_flags contains too many values.")
    quality_flags = tuple(
        dict.fromkeys(
            _clean_text(
                item,
                field=f"segments[{index}].quality_flags",
                maximum=MAX_QUALITY_FLAG_CHARS,
                allow_empty=False,
            )
            for item in raw_flags
        )
    )
    inferred_quality = (
        "danger"
        if any(flag in _DANGER_FLAGS for flag in quality_flags)
        else "warning"
        if quality_flags
        else "normal"
    )
    quality = _quality_level(raw.get("quality", inferred_quality), field=f"segments[{index}].quality")
    review_priority = _quality_level(
        raw.get("review_priority", quality),
        field=f"segments[{index}].review_priority",
    )
    retry_state = _clean_text(
        raw.get("retry_state", ""),
        field=f"segments[{index}].retry_state",
        maximum=64,
        allow_empty=True,
    )
    if source and retry_state not in {"", "improved"}:
        retry_state = ""
    return EditableTranscriptSegment(
        id=identifier,
        start=start,
        end=end,
        text=text,
        speaker=speaker,
        source_speaker=source_speaker,
        quality=quality,
        review_priority=review_priority,
        retry_state=retry_state,
        quality_flags=quality_flags,
        avg_logprob=_optional_finite(raw.get("avg_logprob"), field=f"segments[{index}].avg_logprob"),
        no_speech_prob=_optional_finite(
            raw.get("no_speech_prob"),
            field=f"segments[{index}].no_speech_prob",
        ),
        compression_ratio=_optional_finite(
            raw.get("compression_ratio"),
            field=f"segments[{index}].compression_ratio",
        ),
    )


def _quality_level(value: Any, *, field: str) -> str:
    normalized = str(value or "").strip().lower()
    if normalized not in _QUALITY_LEVELS:
        raise TranscriptValidationError(f"{field} must be normal, warning, or danger.")
    return normalized


def _clean_text(
    value: Any,
    *,
    field: str,
    maximum: int,
    allow_empty: bool,
) -> str:
    normalized = _SPACE_RE.sub(" ", str(value or "")).strip()
    if _CONTROL_RE.search(normalized):
        raise TranscriptValidationError(f"{field} contains control characters.")
    if not allow_empty and not normalized:
        raise TranscriptValidationError(f"{field} cannot be empty.")
    if len(normalized) > maximum:
        raise TranscriptValidationError(f"{field} exceeds {maximum} characters.")
    return normalized


def _optional_clean_text(value: Any, *, field: str, maximum: int) -> str | None:
    if value is None:
        return None
    normalized = _clean_text(value, field=field, maximum=maximum, allow_empty=True)
    return normalized or None


def _finite_non_negative(value: Any, *, field: str) -> float:
    result = _optional_finite(value, field=field)
    if result is None or result < 0:
        raise TranscriptValidationError(f"{field} must be a finite non-negative number.")
    return result


def _optional_finite(value: Any, *, field: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TranscriptValidationError(f"{field} must be a number.") from exc
    if not math.isfinite(result):
        raise TranscriptValidationError(f"{field} must be finite.")
    return result
