from __future__ import annotations

import math
from dataclasses import replace

from app.core.models import SpeechSilenceGap, SpeechWindow, SpeechWindowPlan
from app.segmentation.contracts import AudioChunk, ChunkSource, SegmentationOwner


def build_chunk_plan(
    total_duration_seconds: float,
    chunk_length_seconds: int,
    chunk_overlap_seconds: int,
    *,
    owner: SegmentationOwner = SegmentationOwner.FIXED_CHUNKS,
) -> list[AudioChunk]:
    """Build deterministic fixed-time chunks for fallback or internal ASR VAD."""

    _validate(total_duration_seconds, chunk_length_seconds, chunk_overlap_seconds)
    if owner is SegmentationOwner.EXTERNAL_VAD:
        raise ValueError("External VAD chunks must be built from a SpeechWindowPlan.")

    source = (
        ChunkSource.INTERNAL_ASR_VAD
        if owner is SegmentationOwner.INTERNAL_ASR_VAD
        else ChunkSource.FIXED_TIME
    )
    internal_vad_allowed = owner is SegmentationOwner.INTERNAL_ASR_VAD

    if total_duration_seconds <= chunk_length_seconds:
        return [
            AudioChunk(
                id="chunk-0000",
                index=0,
                source=source,
                timeline_start=0.0,
                timeline_end=round(total_duration_seconds, 6),
                content_start=0.0,
                content_end=round(total_duration_seconds, 6),
                left_padding=0.0,
                right_padding=0.0,
                overlap_left=0.0,
                overlap_right=0.0,
                segmentation_owner=owner,
                internal_vad_allowed=internal_vad_allowed,
            )
        ]

    step = chunk_length_seconds - chunk_overlap_seconds
    raw: list[AudioChunk] = []
    start = 0.0
    index = 0
    while start < total_duration_seconds:
        end = min(float(total_duration_seconds), start + float(chunk_length_seconds))
        if end <= start:
            break
        overlap_left = float(chunk_overlap_seconds if index > 0 else 0.0)
        raw.append(
            AudioChunk(
                id=f"chunk-{index:04d}",
                index=index,
                source=source,
                timeline_start=round(start, 6),
                timeline_end=round(end, 6),
                content_start=round(start, 6),
                content_end=round(end, 6),
                left_padding=0.0,
                right_padding=0.0,
                overlap_left=overlap_left,
                overlap_right=0.0,
                segmentation_owner=owner,
                internal_vad_allowed=internal_vad_allowed,
                trim_before_seconds=overlap_left,
            )
        )
        start += step
        index += 1
        if math.isclose(start, total_duration_seconds):
            break

    return _finalize_overlaps(raw)


def build_smart_chunk_plan(
    total_duration_seconds: float,
    chunk_length_seconds: int,
    chunk_overlap_seconds: int,
    *,
    speech_plan: SpeechWindowPlan | None = None,
    max_speech_window_seconds: float = 30.0,
    min_chunk_seconds: float = 0.75,
    merge_gap_seconds: float = 1.25,
    chunking_mode: str = "vad",
    compact_merge_gap_seconds: float | None = None,
    compact_max_chunk_seconds: float | None = None,
    owner: SegmentationOwner = SegmentationOwner.EXTERNAL_VAD,
) -> list[AudioChunk]:
    """Build immutable boundary-safe chunks for exactly one segmentation owner.

    External VAD requires a usable speech plan and never silently falls back;
    the caller must choose a new effective owner before invoking fixed chunking.
    This keeps ownership transitions explicit and auditable.
    """

    _validate(total_duration_seconds, chunk_length_seconds, chunk_overlap_seconds)
    if owner is not SegmentationOwner.EXTERNAL_VAD:
        return build_chunk_plan(
            total_duration_seconds,
            chunk_length_seconds,
            chunk_overlap_seconds,
            owner=owner,
        )
    if speech_plan is None or not speech_plan.enabled or not speech_plan.windows:
        raise ValueError("External VAD ownership requires a non-empty speech window plan.")

    mode = (chunking_mode or "vad").strip().lower()
    if mode not in {"vad", "vad_compact", "cpu_superchunk"}:
        raise ValueError(f"Unsupported external-VAD chunking mode: {mode}")
    max_window = max(3.0, min(float(chunk_length_seconds), float(max_speech_window_seconds)))
    if mode in {"vad_compact", "cpu_superchunk"}:
        max_window = max(
            max_window,
            min(float(chunk_length_seconds), float(compact_max_chunk_seconds or max_window)),
        )
        merge_gap_seconds = max(
            float(merge_gap_seconds),
            float(compact_merge_gap_seconds or merge_gap_seconds),
        )

    safe_windows: list[SpeechWindow] = []
    for window in speech_plan.windows:
        safe_windows.extend(
            _split_long_window(
                window,
                max_duration=max_window,
                min_chunk_seconds=min_chunk_seconds,
                hard_split_overlap_seconds=min(
                    float(chunk_overlap_seconds),
                    max(0.0, max_window / 4.0),
                ),
                max_duration_slack=(0.0 if mode == "cpu_superchunk" else 0.15),
            )
        )

    safe_windows = _merge_close_windows(
        [window for window in safe_windows if window.duration > 0.05],
        max_duration=max_window,
        max_gap_seconds=merge_gap_seconds,
    )
    if not safe_windows:
        raise ValueError("External VAD produced no chunks after boundary validation.")

    source = (
        ChunkSource.EXTERNAL_VAD_COMPACT
        if mode == "vad_compact"
        else ChunkSource.EXTERNAL_VAD_CPU_SUPERCHUNK
        if mode == "cpu_superchunk"
        else ChunkSource.EXTERNAL_VAD
    )
    chunks: list[AudioChunk] = []
    for source_index, window in enumerate(sorted(safe_windows, key=lambda item: (item.start, item.end))):
        timeline_start = max(0.0, min(float(window.start), total_duration_seconds))
        timeline_end = max(
            timeline_start,
            min(float(window.end), total_duration_seconds),
        )
        if timeline_end - timeline_start <= 0.05:
            continue

        content_start = max(
            timeline_start,
            min(float(window.effective_content_start), timeline_end),
        )
        content_end = max(
            content_start,
            min(float(window.effective_content_end), timeline_end),
        )
        window_id = window.window_id or f"window-{source_index:04d}"
        source_window_ids = window.source_window_ids or (window_id,)
        chunks.append(
            AudioChunk(
                id=f"chunk-{len(chunks):04d}",
                index=len(chunks),
                source=source,
                timeline_start=round(timeline_start, 6),
                timeline_end=round(timeline_end, 6),
                content_start=round(content_start, 6),
                content_end=round(content_end, 6),
                left_padding=round(max(0.0, content_start - timeline_start), 6),
                right_padding=round(max(0.0, timeline_end - content_end), 6),
                overlap_left=0.0,
                overlap_right=0.0,
                segmentation_owner=SegmentationOwner.EXTERNAL_VAD,
                internal_vad_allowed=False,
                source_window_ids=source_window_ids,
                speech_window_index=source_index,
                trim_before_seconds=0.0,
            )
        )

    if not chunks:
        raise ValueError("External VAD produced no valid chunks.")
    return _finalize_overlaps(chunks)


def _finalize_overlaps(chunks: list[AudioChunk]) -> list[AudioChunk]:
    """Populate symmetric overlap metadata from the immutable timeline."""

    if not chunks:
        return []

    ordered = sorted(chunks, key=lambda item: (item.timeline_start, item.timeline_end, item.index))
    result: list[AudioChunk] = []
    for index, chunk in enumerate(ordered):
        overlap_left = 0.0
        overlap_right = 0.0
        if index > 0:
            overlap_left = max(0.0, ordered[index - 1].timeline_end - chunk.timeline_start)
        if index + 1 < len(ordered):
            overlap_right = max(0.0, chunk.timeline_end - ordered[index + 1].timeline_start)

        trim_before = overlap_left if chunk.segmentation_owner is not SegmentationOwner.EXTERNAL_VAD else 0.0
        result.append(
            replace(
                chunk,
                index=index,
                id=f"chunk-{index:04d}",
                overlap_left=round(overlap_left, 6),
                overlap_right=round(overlap_right, 6),
                # External-VAD overlap must reach boundary reconciliation. Fixed
                # chunks retain the legacy trim to avoid unconditional duplicates.
                trim_before_seconds=round(trim_before, 6),
            )
        )
    return result


def _validate(
    total_duration_seconds: float,
    chunk_length_seconds: int,
    chunk_overlap_seconds: int,
) -> None:
    if total_duration_seconds <= 0:
        raise ValueError("Общая длительность медиафайла должна быть больше 0.")
    if chunk_length_seconds <= 0:
        raise ValueError("Длина чанка должна быть больше 0.")
    if chunk_overlap_seconds < 0:
        raise ValueError("Перекрытие чанков не может быть отрицательным.")
    if chunk_overlap_seconds >= chunk_length_seconds:
        raise ValueError("Перекрытие чанков должно быть меньше длины чанка.")


def _split_long_window(
    window: SpeechWindow,
    *,
    max_duration: float,
    min_chunk_seconds: float,
    hard_split_overlap_seconds: float,
    max_duration_slack: float = 0.15,
) -> list[SpeechWindow]:
    if window.duration <= max_duration:
        return [window]

    pieces: list[SpeechWindow] = []
    stack: list[SpeechWindow] = [window]

    while stack:
        current = stack.pop(0)
        effective_limit = max_duration * (1.0 + max(0.0, max_duration_slack))
        if current.duration <= effective_limit + 1e-6:
            pieces.append(current)
            continue

        gap = _best_split_gap(current, min_chunk_seconds=min_chunk_seconds)
        if gap is None:
            split_at = min(current.end, current.start + max_duration)
            if max_duration_slack <= 0.0:
                # Symmetric overlap makes the left side exceed the hard maximum
                # and can feed the same piece back into the queue forever (for
                # example 91s with a 90s limit). Put the complete overlap on the
                # right side so progress and the hard bound are both guaranteed.
                overlap = min(
                    max(0.0, hard_split_overlap_seconds),
                    max(0.0, max_duration - 0.1),
                )
                left_end = split_at
                right_start = max(current.start, split_at - overlap)
            else:
                half_overlap = min(
                    max(0.0, hard_split_overlap_seconds) / 2.0,
                    max(0.0, (current.duration - 0.1) / 4.0),
                )
                left_end = min(current.end, split_at + half_overlap)
                right_start = max(current.start, split_at - half_overlap)
        else:
            left_end = max(current.start, gap.start)
            right_start = min(current.end, gap.end)
        left = SpeechWindow(
            start=current.start,
            end=left_end,
            speech_duration_seconds=max(0.0, left_end - current.start),
            internal_silences=[
                item
                for item in current.internal_silences
                if current.start <= item.start and item.end <= left_end
            ],
            source=current.source,
            window_id=f"{current.window_id or 'window'}-L",
            source_window_ids=current.source_window_ids,
            content_start=current.effective_content_start,
            content_end=min(current.effective_content_end, left_end),
        )
        right = SpeechWindow(
            start=right_start,
            end=current.end,
            speech_duration_seconds=max(0.0, current.end - right_start),
            internal_silences=[
                item
                for item in current.internal_silences
                if right_start <= item.start and item.end <= current.end
            ],
            source=current.source,
            window_id=f"{current.window_id or 'window'}-R",
            source_window_ids=current.source_window_ids,
            content_start=max(current.effective_content_start, right_start),
            content_end=current.effective_content_end,
        )

        for candidate in (left, right):
            if candidate.duration >= min_chunk_seconds:
                stack.append(candidate)

    return pieces


def _best_split_gap(
    window: SpeechWindow,
    *,
    min_chunk_seconds: float,
) -> SpeechSilenceGap | None:
    candidates = [
        gap
        for gap in window.internal_silences
        if gap.start - window.start >= min_chunk_seconds and window.end - gap.end >= min_chunk_seconds
    ]
    if not candidates:
        return None
    midpoint = (window.start + window.end) / 2.0
    return max(
        candidates,
        key=lambda gap: (
            gap.duration,
            -abs(((gap.start + gap.end) / 2.0) - midpoint),
        ),
    )


def _merge_close_windows(
    windows: list[SpeechWindow],
    *,
    max_duration: float,
    max_gap_seconds: float,
) -> list[SpeechWindow]:
    if not windows:
        return []

    ordered = sorted(windows, key=lambda item: (item.start, item.end))
    merged: list[SpeechWindow] = [ordered[0]]

    for window in ordered[1:]:
        previous = merged[-1]
        gap = max(0.0, window.start - previous.end)
        combined_duration = max(previous.end, window.end) - min(previous.start, window.start)

        if gap <= max_gap_seconds and combined_duration <= max_duration:
            bridge = []
            if window.start > previous.end:
                bridge = [SpeechSilenceGap(previous.end, window.start)]
            merged[-1] = SpeechWindow(
                start=min(previous.start, window.start),
                end=max(previous.end, window.end),
                speech_duration_seconds=(previous.speech_duration_seconds + window.speech_duration_seconds),
                internal_silences=(previous.internal_silences + bridge + window.internal_silences),
                source="vad",
                window_id="+".join(item for item in (previous.window_id, window.window_id) if item),
                source_window_ids=tuple(dict.fromkeys(previous.source_window_ids + window.source_window_ids)),
                content_start=min(
                    previous.effective_content_start,
                    window.effective_content_start,
                ),
                content_end=max(
                    previous.effective_content_end,
                    window.effective_content_end,
                ),
            )
        else:
            merged.append(window)

    return merged
