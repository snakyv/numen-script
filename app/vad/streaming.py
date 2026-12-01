"""Bounded, stateful adapter for the pinned faster-whisper 1.2.1 Silero VAD.

The timestamp reducer is adapted from faster-whisper (itself adapted from
silero-vad); see THIRD_PARTY_NOTICES.md for the upstream MIT license.
Encoder h/c and the 64-sample context continue across batches. Only the final
recording boundary receives padding, exactly as the upstream whole-file path.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from importlib.metadata import version
from typing import Any

import numpy as np

from app.core.resource_contract import ResourceUnavailableError
from app.media.audio_source import Pcm16AudioSource

WINDOW_SAMPLES = 512
CONTEXT_SAMPLES = 64
MAX_BATCH_WINDOWS = 256


def iter_speech_probabilities(
    source: Pcm16AudioSource,
    *,
    check_active: Callable[[], None] | None = None,
    session: Any | None = None,
) -> Iterator[float]:
    """Feed ONNX in bounded batches without resetting recurrent state."""

    if source.info.sample_rate != 16000:
        raise ResourceUnavailableError("Streaming VAD requires prepared 16 kHz audio.")
    windows = min(MAX_BATCH_WINDOWS, source.info.max_slice_samples // WINDOW_SAMPLES)
    if windows < 1:
        raise ResourceUnavailableError("The audio slice budget is smaller than a VAD frame.")
    if session is None:
        if version("faster-whisper") != "1.2.1":
            raise ResourceUnavailableError("Streaming VAD requires faster-whisper 1.2.1.")
        from faster_whisper.vad import get_vad_model

        session = get_vad_model().session
    if {item.name for item in session.get_inputs()} != {"input", "h", "c"}:
        raise ResourceUnavailableError("Unsupported streaming VAD ONNX state interface.")

    h = np.zeros((1, 1, 128), dtype=np.float32)
    c = np.zeros((1, 1, 128), dtype=np.float32)
    previous_context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    def padded_blocks() -> Iterator[np.ndarray]:
        for first_sample, block in source.iter_blocks(block_samples=windows * WINDOW_SAMPLES):
            if first_sample + len(block) == source.info.sample_count:
                # Upstream np.pad adds a complete frame at exact divisibility.
                padding = WINDOW_SAMPLES - len(block) % WINDOW_SAMPLES
                if padding == WINDOW_SAMPLES:
                    yield block
                    yield np.zeros(WINDOW_SAMPLES, dtype=np.float32)
                else:
                    yield np.pad(block, (0, padding))
            else:
                yield block

    for block in padded_blocks():
        if check_active is not None:
            check_active()
        frames = block.reshape(-1, WINDOW_SAMPLES)
        contexts = np.empty((len(frames), CONTEXT_SAMPLES), dtype=np.float32)
        contexts[0] = previous_context
        contexts[1:] = frames[:-1, -CONTEXT_SAMPLES:]
        batch = np.concatenate((contexts, frames), axis=1)
        output, h, c = session.run(None, {"input": batch, "h": h, "c": c})
        previous_context = frames[-1, -CONTEXT_SAMPLES:].copy()
        probabilities = np.asarray(output).reshape(-1)
        if len(probabilities) != len(frames) or not np.isfinite(probabilities).all():
            raise ResourceUnavailableError("Streaming VAD returned invalid probabilities.")
        yield from (float(probability) for probability in probabilities)


def detect_streaming_speech(
    source: Pcm16AudioSource,
    vad_options: Any,
    *,
    check_active: Callable[[], None] | None = None,
) -> list[dict[str, int]]:
    return speech_timestamps_from_probabilities(
        iter_speech_probabilities(source, check_active=check_active),
        vad_options=vad_options,
        sample_count=source.info.sample_count,
        sample_rate=source.info.sample_rate,
    )


def speech_timestamps_from_probabilities(
    probabilities: Iterable[float], *, vad_options: Any,
    sample_count: int, sample_rate: int = 16000,
) -> list[dict[str, int]]:
    """Upstream threshold/hysteresis/max-speech semantics with streaming input."""
    if sample_count < 0 or sample_rate != 16000:
        raise ValueError("Streaming Silero VAD requires 16 kHz and a nonnegative sample count")
    sampling_rate = sample_rate
    threshold = vad_options.threshold
    neg_threshold = vad_options.neg_threshold
    min_speech_duration_ms = vad_options.min_speech_duration_ms
    max_speech_duration_s = vad_options.max_speech_duration_s
    min_silence_duration_ms = vad_options.min_silence_duration_ms
    window_size_samples = 512
    speech_pad_ms = vad_options.speech_pad_ms
    min_speech_samples = sampling_rate * min_speech_duration_ms / 1000
    speech_pad_samples = sampling_rate * speech_pad_ms / 1000
    max_speech_samples = (
        sampling_rate * max_speech_duration_s
        - window_size_samples
        - 2 * speech_pad_samples
    )
    min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
    min_silence_samples_at_max_speech = sampling_rate * 98 / 1000

    audio_length_samples = sample_count

    speech_probs = probabilities

    triggered = False
    speeches = []
    current_speech = {}
    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)

    # to save potential segment end (and tolerate some silence)
    temp_end = 0
    # to save potential segment limits in case of maximum segment size reached
    prev_end = next_start = 0

    for i, speech_prob in enumerate(speech_probs):
        speech_prob = float(speech_prob)
        if (speech_prob >= threshold) and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = window_size_samples * i

        if (speech_prob >= threshold) and not triggered:
            triggered = True
            current_speech["start"] = window_size_samples * i
            continue

        if (
            triggered
            and (window_size_samples * i) - current_speech["start"] > max_speech_samples
        ):
            if prev_end:
                current_speech["end"] = prev_end
                speeches.append(current_speech)
                current_speech = {}
                # previously reached silence (< neg_thres) and is still not speech (< thres)
                if next_start < prev_end:
                    triggered = False
                else:
                    current_speech["start"] = next_start
                prev_end = next_start = temp_end = 0
            else:
                current_speech["end"] = window_size_samples * i
                speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue

        if (speech_prob < neg_threshold) and triggered:
            if not temp_end:
                temp_end = window_size_samples * i
            # condition to avoid cutting in very short silence
            if (window_size_samples * i) - temp_end > min_silence_samples_at_max_speech:
                prev_end = temp_end
            if (window_size_samples * i) - temp_end < min_silence_samples:
                continue
            else:
                current_speech["end"] = temp_end
                if (
                    current_speech["end"] - current_speech["start"]
                ) > min_speech_samples:
                    speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue

    if (
        current_speech
        and (audio_length_samples - current_speech["start"]) > min_speech_samples
    ):
        current_speech["end"] = audio_length_samples
        speeches.append(current_speech)

    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                speech["end"] += int(silence_duration // 2)
                speeches[i + 1]["start"] = int(
                    max(0, speeches[i + 1]["start"] - silence_duration // 2)
                )
            else:
                speech["end"] = int(
                    min(audio_length_samples, speech["end"] + speech_pad_samples)
                )
                speeches[i + 1]["start"] = int(
                    max(0, speeches[i + 1]["start"] - speech_pad_samples)
                )
        else:
            speech["end"] = int(
                min(audio_length_samples, speech["end"] + speech_pad_samples)
            )

    return speeches
