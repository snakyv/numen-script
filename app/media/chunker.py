from __future__ import annotations

import math

from app.core.models import ChunkSpec, SpeechSilenceGap, SpeechWindow, SpeechWindowPlan


def build_chunk_plan(total_duration_seconds: float, chunk_length_seconds: int, chunk_overlap_seconds: int) -> list[ChunkSpec]:
    """Build the legacy fixed-size chunk plan.

    Kept as a stable fallback and for tests. Smart VAD-aware chunking is provided
    by build_smart_chunk_plan.
    """

    if total_duration_seconds <= 0:
        raise ValueError("Общая длительность медиафайла должна быть больше 0.")
    if chunk_length_seconds <= 0:
        raise ValueError("Длина чанка должна быть больше 0.")
    if chunk_overlap_seconds < 0:
        raise ValueError("Перекрытие чанков не может быть отрицательным.")
    if chunk_overlap_seconds >= chunk_length_seconds:
        raise ValueError("Перекрытие чанков должно быть меньше длины чанка.")

    if total_duration_seconds <= chunk_length_seconds:
        return [ChunkSpec(index=0, start=0.0, duration=total_duration_seconds, drop_overlap_before=0.0)]

    step = chunk_length_seconds - chunk_overlap_seconds
    chunks: list[ChunkSpec] = []
    start = 0.0
    index = 0
    while start < total_duration_seconds:
        duration = min(float(chunk_length_seconds), total_duration_seconds - start)
        if duration <= 0:
            break
        chunks.append(
            ChunkSpec(
                index=index,
                start=round(start, 3),
                duration=round(duration, 3),
                drop_overlap_before=float(chunk_overlap_seconds if index > 0 else 0),
                source="time",
            )
        )
        start += step
        index += 1
        if math.isclose(start, total_duration_seconds):
            break
    return chunks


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
) -> list[ChunkSpec]:
    """Build a VAD-aware chunk plan.

    If a valid speech plan is available, chunks follow padded speech windows and
    long windows are split at the longest internal silence. If VAD fails or no
    speech is detected, the function falls back to the legacy fixed timer plan.
    """

    _validate(total_duration_seconds, chunk_length_seconds, chunk_overlap_seconds)

    if speech_plan is None or not speech_plan.enabled or not speech_plan.windows:
        return build_chunk_plan(total_duration_seconds, chunk_length_seconds, chunk_overlap_seconds)

    mode = (chunking_mode or "vad").strip().lower()
    max_window = max(3.0, min(float(chunk_length_seconds), float(max_speech_window_seconds)))
    if mode == "vad_compact":
        max_window = max(max_window, min(float(chunk_length_seconds), float(compact_max_chunk_seconds or max_window)))
        merge_gap_seconds = max(float(merge_gap_seconds), float(compact_merge_gap_seconds or merge_gap_seconds))

    safe_windows: list[SpeechWindow] = []

    for window in speech_plan.windows:
        safe_windows.extend(
            _split_long_window(
                window,
                max_duration=max_window,
                min_chunk_seconds=min_chunk_seconds,
            )
        )

    safe_windows = _merge_close_windows(
        [window for window in safe_windows if window.duration >= min_chunk_seconds],
        max_duration=max_window,
        max_gap_seconds=merge_gap_seconds,
    )

    if not safe_windows:
        return build_chunk_plan(total_duration_seconds, chunk_length_seconds, chunk_overlap_seconds)

    chunks: list[ChunkSpec] = []
    for index, window in enumerate(sorted(safe_windows, key=lambda item: (item.start, item.end))):
        start = max(0.0, min(window.start, total_duration_seconds))
        end = max(start, min(window.end, total_duration_seconds))
        duration = end - start
        if duration < min_chunk_seconds:
            continue
        chunks.append(
            ChunkSpec(
                index=len(chunks),
                start=round(start, 3),
                duration=round(duration, 3),
                drop_overlap_before=0.0,
                source="vad_compact" if mode == "vad_compact" else "vad",
                speech_window_index=index,
            )
        )

    return chunks or build_chunk_plan(total_duration_seconds, chunk_length_seconds, chunk_overlap_seconds)


def _validate(total_duration_seconds: float, chunk_length_seconds: int, chunk_overlap_seconds: int) -> None:
    if total_duration_seconds <= 0:
        raise ValueError("Общая длительность медиафайла должна быть больше 0.")
    if chunk_length_seconds <= 0:
        raise ValueError("Длина чанка должна быть больше 0.")
    if chunk_overlap_seconds < 0:
        raise ValueError("Перекрытие чанков не может быть отрицательным.")
    if chunk_overlap_seconds >= chunk_length_seconds:
        raise ValueError("Перекрытие чанков должно быть меньше длины чанка.")


def _split_long_window(window: SpeechWindow, *, max_duration: float, min_chunk_seconds: float) -> list[SpeechWindow]:
    if window.duration <= max_duration:
        return [window]

    pieces: list[SpeechWindow] = []
    stack: list[SpeechWindow] = [window]

    while stack:
        current = stack.pop(0)
        if current.duration <= max_duration * 1.15:
            pieces.append(current)
            continue

        gap = _best_split_gap(current, min_chunk_seconds=min_chunk_seconds)
        if gap is None:
            # Last-resort fallback when the VAD window has no internal silence.
            # We still cap the duration to protect ASR memory/accuracy.
            split_at = current.start + max_duration
            gap = SpeechSilenceGap(start=split_at, end=split_at)

        left = SpeechWindow(
            start=current.start,
            end=max(current.start, gap.start),
            speech_duration_seconds=max(0.0, gap.start - current.start),
            internal_silences=[g for g in current.internal_silences if current.start <= g.start and g.end <= gap.start],
            source=current.source,
        )
        right = SpeechWindow(
            start=min(current.end, gap.end),
            end=current.end,
            speech_duration_seconds=max(0.0, current.end - gap.end),
            internal_silences=[g for g in current.internal_silences if gap.end <= g.start and g.end <= current.end],
            source=current.source,
        )

        for candidate in (left, right):
            if candidate.duration >= min_chunk_seconds:
                stack.append(candidate)

    return pieces


def _best_split_gap(window: SpeechWindow, *, min_chunk_seconds: float) -> SpeechSilenceGap | None:
    candidates = [
        gap
        for gap in window.internal_silences
        if gap.start - window.start >= min_chunk_seconds and window.end - gap.end >= min_chunk_seconds
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda gap: (gap.duration, -abs(((gap.start + gap.end) / 2.0) - ((window.start + window.end) / 2.0))))


def _merge_close_windows(windows: list[SpeechWindow], *, max_duration: float, max_gap_seconds: float) -> list[SpeechWindow]:
    if not windows:
        return []

    ordered = sorted(windows, key=lambda item: (item.start, item.end))
    merged: list[SpeechWindow] = [ordered[0]]

    for window in ordered[1:]:
        previous = merged[-1]
        gap = max(0.0, window.start - previous.end)
        combined_duration = max(previous.end, window.end) - min(previous.start, window.start)

        if gap <= max_gap_seconds and combined_duration <= max_duration:
            merged[-1] = SpeechWindow(
                start=min(previous.start, window.start),
                end=max(previous.end, window.end),
                speech_duration_seconds=previous.speech_duration_seconds + window.speech_duration_seconds,
                internal_silences=previous.internal_silences + [SpeechSilenceGap(previous.end, window.start)] + window.internal_silences,
                source="vad",
            )
        else:
            merged.append(window)

    return merged
