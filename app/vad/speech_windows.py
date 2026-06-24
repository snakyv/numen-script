from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.models import RuntimeSettings, SpeechSilenceGap, SpeechWindow, SpeechWindowPlan


def _seconds(value: float, sample_rate: int) -> float:
    return float(value) / float(sample_rate)


def _merge_raw_windows(
    raw_windows: list[dict[str, Any]],
    *,
    sample_rate: int,
    total_duration_seconds: float,
    min_speech_duration_seconds: float,
    min_silence_duration_seconds: float,
    speech_pad_seconds: float,
) -> list[SpeechWindow]:
    """Merge raw VAD timestamps into padded speech windows.

    Raw VAD timestamps are usually precise but may clip first/last syllables.
    The padding protects word boundaries, while internal silences are retained so
    the chunker can split long speech windows at pauses instead of cutting by a
    fixed timer.
    """

    normalized: list[tuple[float, float]] = []
    for item in raw_windows:
        try:
            start = _seconds(float(item["start"]), sample_rate)
            end = _seconds(float(item["end"]), sample_rate)
        except (KeyError, TypeError, ValueError):
            continue

        if end <= start:
            continue

        if end - start < min_speech_duration_seconds:
            continue

        normalized.append((start, end))

    if not normalized:
        return []

    normalized.sort(key=lambda value: (value[0], value[1]))
    merged: list[SpeechWindow] = []

    current_start, current_end = normalized[0]
    speech_duration = current_end - current_start
    internal_silences: list[SpeechSilenceGap] = []

    for start, end in normalized[1:]:
        gap = max(0.0, start - current_end)

        if gap <= min_silence_duration_seconds:
            current_end = max(current_end, end)
            speech_duration += max(0.0, end - start)
            continue

        internal_silences.append(SpeechSilenceGap(start=current_end, end=start))
        current_end = max(current_end, end)
        speech_duration += max(0.0, end - start)

    padded_start = max(0.0, current_start - speech_pad_seconds)
    padded_end = min(total_duration_seconds, current_end + speech_pad_seconds)
    merged.append(
        SpeechWindow(
            start=round(padded_start, 3),
            end=round(padded_end, 3),
            speech_duration_seconds=round(speech_duration, 3),
            internal_silences=internal_silences,
        )
    )

    # The algorithm above intentionally collects internal silences inside one
    # broad speech island. For long recordings with widely separated speech, we
    # further split islands where the preserved gap is much larger than the merge
    # tolerance. This keeps chunking efficient without losing safe split points.
    return _split_by_large_gaps(
        merged,
        large_gap_seconds=max(min_silence_duration_seconds * 4.0, 2.0),
        total_duration_seconds=total_duration_seconds,
        speech_pad_seconds=speech_pad_seconds,
    )


def _split_by_large_gaps(
    windows: list[SpeechWindow],
    *,
    large_gap_seconds: float,
    total_duration_seconds: float,
    speech_pad_seconds: float,
) -> list[SpeechWindow]:
    result: list[SpeechWindow] = []

    for window in windows:
        if not window.internal_silences:
            result.append(window)
            continue

        current_start = window.start
        current_speech = 0.0
        current_gaps: list[SpeechSilenceGap] = []
        previous_boundary = window.start

        for gap in window.internal_silences:
            if gap.duration >= large_gap_seconds:
                end = min(total_duration_seconds, max(current_start, gap.start + speech_pad_seconds))
                if end > current_start:
                    result.append(
                        SpeechWindow(
                            start=round(current_start, 3),
                            end=round(end, 3),
                            speech_duration_seconds=round(max(0.0, end - current_start - sum(g.duration for g in current_gaps)), 3),
                            internal_silences=list(current_gaps),
                        )
                    )
                current_start = max(0.0, gap.end - speech_pad_seconds)
                current_gaps = []
                previous_boundary = current_start
            else:
                current_gaps.append(gap)

        if window.end > current_start:
            result.append(
                SpeechWindow(
                    start=round(current_start, 3),
                    end=round(window.end, 3),
                    speech_duration_seconds=round(max(0.0, window.end - current_start - sum(g.duration for g in current_gaps)), 3),
                    internal_silences=list(current_gaps),
                )
            )

    return [item for item in result if item.duration > 0.05]


def detect_speech_window_plan(
    audio_path: Path,
    settings: RuntimeSettings,
    sample_rate: int,
    *,
    total_duration_seconds: float | None = None,
) -> SpeechWindowPlan:
    """Detect padded speech windows for smart pre-transcription chunking.

    The function is fail-safe: any VAD import/processing issue returns a disabled
    plan with the error message instead of breaking transcription. Faster Whisper
    still runs its own VAD during ASR when enabled.
    """

    duration = float(total_duration_seconds or 0.0)

    if not settings.vad_filter:
        return SpeechWindowPlan(
            enabled=False,
            sample_rate=sample_rate,
            total_duration_seconds=duration,
            algorithm="disabled",
        )

    try:
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        audio = decode_audio(str(audio_path), sampling_rate=sample_rate)
        if duration <= 0:
            duration = len(audio) / float(sample_rate)

        options = VadOptions(
            threshold=settings.vad_threshold,
            min_speech_duration_ms=settings.vad_min_speech_duration_ms,
            max_speech_duration_s=settings.vad_max_speech_duration_s,
            min_silence_duration_ms=settings.vad_min_silence_duration_ms,
            speech_pad_ms=settings.vad_speech_pad_ms,
        )
        raw = get_speech_timestamps(audio, vad_options=options, sampling_rate=sample_rate)
        raw_windows = [dict(item) for item in raw]

        windows = _merge_raw_windows(
            raw_windows,
            sample_rate=sample_rate,
            total_duration_seconds=duration,
            min_speech_duration_seconds=max(0.0, settings.vad_min_speech_duration_ms / 1000.0),
            min_silence_duration_seconds=max(0.0, settings.vad_min_silence_duration_ms / 1000.0),
            speech_pad_seconds=max(0.0, settings.vad_speech_pad_ms / 1000.0),
        )
        speech_duration = sum(window.speech_duration_seconds for window in windows)

        return SpeechWindowPlan(
            enabled=True,
            sample_rate=sample_rate,
            total_duration_seconds=round(duration, 3),
            windows=windows,
            raw_window_count=len(raw_windows),
            speech_duration_seconds=round(speech_duration, 3),
        )
    except Exception as exc:
        return SpeechWindowPlan(
            enabled=False,
            sample_rate=sample_rate,
            total_duration_seconds=round(duration, 3),
            algorithm="faster_whisper_vad_failed",
            error=str(exc),
        )


def detect_speech_windows(chunk_file: Path, settings: RuntimeSettings, sample_rate: int) -> tuple[int, float]:
    """Backward-compatible helper returning count and voiced duration only."""

    plan = detect_speech_window_plan(chunk_file, settings, sample_rate)
    return plan.count, plan.speech_duration_seconds
