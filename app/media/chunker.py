from __future__ import annotations

import math

from app.core.models import ChunkSpec


def build_chunk_plan(total_duration_seconds: float, chunk_length_seconds: int, chunk_overlap_seconds: int) -> list[ChunkSpec]:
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
                start=start,
                duration=duration,
                drop_overlap_before=float(chunk_overlap_seconds if index > 0 else 0),
            )
        )
        start += step
        index += 1
        if math.isclose(start, total_duration_seconds):
            break
    return chunks
