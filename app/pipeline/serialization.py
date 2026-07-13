from __future__ import annotations

from typing import Any

from app.core.models import TranscriptSegment, TranscriptWord


def segment_from_dict(data: dict[str, Any]) -> TranscriptSegment:
    words = [
        TranscriptWord(
            start=float(word["start"]),
            end=float(word["end"]),
            word=str(word["word"]),
            probability=None if word.get("probability") is None else float(word["probability"]),
        )
        for word in data.get("words", [])
    ]
    return TranscriptSegment(
        id=int(data.get("id", 0)),
        start=float(data["start"]),
        end=float(data["end"]),
        text=str(data.get("text", "")),
        speaker=data.get("speaker"),
        avg_logprob=None if data.get("avg_logprob") is None else float(data["avg_logprob"]),
        no_speech_prob=None if data.get("no_speech_prob") is None else float(data["no_speech_prob"]),
        compression_ratio=None if data.get("compression_ratio") is None else float(data["compression_ratio"]),
        words=words,
        quality_flags=list(data.get("quality_flags", [])),
    )


def segments_from_payload(payload: list[dict[str, Any]]) -> list[TranscriptSegment]:
    return [segment_from_dict(item) for item in payload]


def segments_to_payload(segments: list[TranscriptSegment]) -> list[dict[str, Any]]:
    return [segment.to_dict() for segment in segments]


def clone_segment(segment: TranscriptSegment) -> TranscriptSegment:
    return segment_from_dict(segment.to_dict())


def clone_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    return [clone_segment(segment) for segment in segments]


def audio_quality_from_payload(payload: dict[str, Any]):
    from app.core.models import AudioQualityReport

    allowed = AudioQualityReport.__dataclass_fields__
    return AudioQualityReport(**{key: value for key, value in payload.items() if key in allowed})


def audio_preparation_from_payload(payload: dict[str, Any] | None):
    from app.core.models import AudioPreparationReport

    if payload is None:
        return None
    allowed = AudioPreparationReport.__dataclass_fields__
    return AudioPreparationReport(**{key: value for key, value in payload.items() if key in allowed})


def speech_window_plan_from_payload(payload: dict[str, Any]):
    from app.core.models import SpeechSilenceGap, SpeechWindow, SpeechWindowPlan

    windows: list[SpeechWindow] = []
    for item in payload.get("windows", []):
        gaps = [
            SpeechSilenceGap(start=float(gap["start"]), end=float(gap["end"]))
            for gap in item.get("internal_silences", [])
        ]
        windows.append(
            SpeechWindow(
                start=float(item["start"]),
                end=float(item["end"]),
                speech_duration_seconds=float(item.get("speech_duration_seconds", 0.0) or 0.0),
                internal_silences=gaps,
                source=str(item.get("source", "vad")),
                window_id=str(item.get("id", "")),
                source_window_ids=tuple(str(value) for value in item.get("source_window_ids", [])),
                content_start=(
                    None if item.get("content_start") is None else float(item["content_start"])
                ),
                content_end=(None if item.get("content_end") is None else float(item["content_end"])),
            )
        )
    return SpeechWindowPlan(
        enabled=bool(payload.get("enabled", False)),
        sample_rate=int(payload.get("sample_rate", 0) or 0),
        total_duration_seconds=float(payload.get("total_duration_seconds", 0.0) or 0.0),
        windows=windows,
        raw_window_count=int(payload.get("raw_window_count", 0) or 0),
        speech_duration_seconds=float(payload.get("speech_duration_seconds", 0.0) or 0.0),
        algorithm=str(payload.get("algorithm", "unknown")),
        error=None if payload.get("error") is None else str(payload["error"]),
    )


def audio_chunk_from_payload(payload: dict[str, Any]):
    from app.segmentation import AudioChunk, ChunkSource, SegmentationOwner

    return AudioChunk(
        id=str(payload["id"]),
        index=int(payload["index"]),
        source=ChunkSource(str(payload["source"])),
        timeline_start=float(payload["timeline_start"]),
        timeline_end=float(payload["timeline_end"]),
        content_start=float(payload["content_start"]),
        content_end=float(payload["content_end"]),
        left_padding=float(payload.get("left_padding", 0.0) or 0.0),
        right_padding=float(payload.get("right_padding", 0.0) or 0.0),
        overlap_left=float(payload.get("overlap_left", 0.0) or 0.0),
        overlap_right=float(payload.get("overlap_right", 0.0) or 0.0),
        segmentation_owner=SegmentationOwner(str(payload["segmentation_owner"])),
        internal_vad_allowed=bool(payload.get("internal_vad_allowed", False)),
        source_window_ids=tuple(str(value) for value in payload.get("source_window_ids", [])),
        speech_window_index=(
            None if payload.get("speech_window_index") is None else int(payload["speech_window_index"])
        ),
        trim_before_seconds=float(payload.get("trim_before_seconds", 0.0) or 0.0),
    )


def segmentation_report_from_payload(payload: dict[str, Any]):
    from app.segmentation import SegmentationOwner, SegmentationReport

    return SegmentationReport(
        planned_owner=SegmentationOwner(str(payload["planned_owner"])),
        effective_owner=SegmentationOwner(str(payload["effective_owner"])),
        audio_duration_seconds=float(payload.get("audio_duration_seconds", 0.0) or 0.0),
        speech_window_count=int(payload.get("speech_window_count", 0) or 0),
        raw_speech_window_count=int(payload.get("raw_speech_window_count", 0) or 0),
        speech_duration_seconds=float(payload.get("speech_duration_seconds", 0.0) or 0.0),
        speech_ratio=None if payload.get("speech_ratio") is None else float(payload["speech_ratio"]),
        chunk_count=int(payload.get("chunk_count", 0) or 0),
        padding_seconds=float(payload.get("padding_seconds", 0.0) or 0.0),
        configured_overlap_seconds=float(
            payload.get("configured_overlap_seconds", 0.0) or 0.0
        ),
        max_chunk_duration_seconds=float(
            payload.get("max_chunk_duration_seconds", 0.0) or 0.0
        ),
        average_chunk_duration_seconds=float(
            payload.get("average_chunk_duration_seconds", 0.0) or 0.0
        ),
        speech_window_plan_hash=str(payload.get("speech_window_plan_hash", "")),
        chunk_plan_hash=str(payload.get("chunk_plan_hash", "")),
        fallback_used=bool(payload.get("fallback_used", False)),
        fallback_reason=(
            None if payload.get("fallback_reason") is None else str(payload["fallback_reason"])
        ),
        internal_vad_calls=int(payload.get("internal_vad_calls", 0) or 0),
        boundary_duplicates_removed=int(payload.get("boundary_duplicates_removed", 0) or 0),
        boundary_prefix_words_removed=int(payload.get("boundary_prefix_words_removed", 0) or 0),
        timestamp_repairs=int(payload.get("timestamp_repairs", 0) or 0),
        warnings=[str(value) for value in payload.get("warnings", [])],
    )
