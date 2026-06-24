from __future__ import annotations

import re
from dataclasses import replace
from typing import Iterable

from app.core.models import TranscriptSegment, TranscriptWord
from app.postprocess.text_normalizer import normalize_text

_SENTENCE_END_RE = re.compile(r"[.!?…]+(?:[\"'”’»\)\]]+)?")
_WORD_TOKEN_RE = re.compile(r"[\wА-Яа-яЁёІіЇїЄєҐґ]+", re.UNICODE)


def _word_count(text: str) -> int:
    return len(_WORD_TOKEN_RE.findall(text))


def _sentence_boundaries(text: str, *, min_chars: int, min_words: int) -> list[tuple[int, int]]:
    """Return character spans that look like readable sentence units.

    Boundaries are conservative: very short fragments are joined with the next
    sentence so that the editor does not get unusable one-word cards after ASR
    punctuation noise.
    """

    normalized = normalize_text(text)
    if not normalized:
        return []

    raw: list[tuple[int, int]] = []
    start = 0

    for match in _SENTENCE_END_RE.finditer(normalized):
        end = match.end()
        fragment = normalized[start:end].strip()
        if fragment:
            raw.append((start, end))
        start = end

    if start < len(normalized):
        fragment = normalized[start:].strip()
        if fragment:
            raw.append((start, len(normalized)))

    if len(raw) <= 1:
        return [(0, len(normalized))]

    merged: list[tuple[int, int]] = []
    pending_start: int | None = None
    pending_end: int | None = None

    for span_start, span_end in raw:
        if pending_start is None:
            pending_start = span_start
            pending_end = span_end
        else:
            pending_end = span_end

        candidate = normalized[pending_start:pending_end].strip()
        enough_chars = len(candidate) >= min_chars
        enough_words = _word_count(candidate) >= min_words

        if enough_chars or enough_words:
            merged.append((pending_start, pending_end))
            pending_start = None
            pending_end = None

    if pending_start is not None and pending_end is not None:
        if merged:
            previous_start, _previous_end = merged[-1]
            merged[-1] = (previous_start, pending_end)
        else:
            merged.append((pending_start, pending_end))

    return merged


def _slice_words_by_counts(words: list[TranscriptWord], text_parts: list[str]) -> list[list[TranscriptWord]]:
    """Assign word-level timestamps to sentence parts using word counts.

    Faster Whisper word timestamps are not always a perfect textual match for
    punctuated segment text. Word-count allocation is robust and deterministic:
    sentence 1 receives the first N words, sentence 2 receives the next N words,
    and the last sentence receives all remaining words.
    """

    if not words:
        return [[] for _ in text_parts]

    counts = [_word_count(part) for part in text_parts]
    if sum(counts) <= 0:
        return [[] for _ in text_parts]

    result: list[list[TranscriptWord]] = []
    cursor = 0

    for index, count in enumerate(counts):
        if index == len(counts) - 1:
            result.append(words[cursor:])
            break

        take = min(max(count, 0), max(0, len(words) - cursor))
        result.append(words[cursor: cursor + take])
        cursor += take

    while len(result) < len(text_parts):
        result.append([])

    return result


def _interpolated_span(
    *,
    segment: TranscriptSegment,
    part_start_char: int,
    part_end_char: int,
    text_length: int,
) -> tuple[float, float]:
    duration = max(0.001, segment.duration)
    start_ratio = max(0.0, min(1.0, part_start_char / max(1, text_length)))
    end_ratio = max(start_ratio, min(1.0, part_end_char / max(1, text_length)))
    start = segment.start + duration * start_ratio
    end = segment.start + duration * end_ratio
    return start, max(start + 0.001, end)


def split_segment_into_sentences(
    segment: TranscriptSegment,
    *,
    min_chars: int = 12,
    min_words: int = 2,
    max_chars_before_split: int = 180,
) -> list[TranscriptSegment]:
    """Split one transcript segment into sentence-aware segments.

    The function prefers punctuation boundaries (., ?, !, …). If word-level
    timestamps are available, new segment timestamps are taken from the assigned
    words. Otherwise timestamps are proportionally interpolated by character
    position, which keeps the UI timeline stable even without word timestamps.

    Edge cases:
        - Empty text returns an empty list.
        - Segments without sentence punctuation are returned unchanged unless
          they are empty after normalization.
        - Very small sentence fragments are merged into neighboring parts.
    """

    text = normalize_text(segment.text or "")
    if not text:
        return []

    spans = _sentence_boundaries(text, min_chars=min_chars, min_words=min_words)

    if len(spans) <= 1 and len(text) <= max_chars_before_split:
        segment.text = text
        return [segment]

    text_parts = [text[start:end].strip() for start, end in spans if text[start:end].strip()]
    if len(text_parts) <= 1:
        segment.text = text
        return [segment]

    word_parts = _slice_words_by_counts(segment.words, text_parts)
    result: list[TranscriptSegment] = []

    for index, ((span_start, span_end), part_text) in enumerate(zip(spans, text_parts, strict=False), start=1):
        words = word_parts[index - 1] if index - 1 < len(word_parts) else []

        if words:
            start = max(segment.start, float(words[0].start))
            end = min(segment.end, float(words[-1].end))
            if end <= start:
                start, end = _interpolated_span(
                    segment=segment,
                    part_start_char=span_start,
                    part_end_char=span_end,
                    text_length=len(text),
                )
        else:
            start, end = _interpolated_span(
                segment=segment,
                part_start_char=span_start,
                part_end_char=span_end,
                text_length=len(text),
            )

        result.append(
            TranscriptSegment(
                id=segment.id,
                start=round(start, 3),
                end=round(max(start + 0.001, end), 3),
                text=part_text,
                speaker=segment.speaker,
                avg_logprob=segment.avg_logprob,
                no_speech_prob=segment.no_speech_prob,
                compression_ratio=segment.compression_ratio,
                words=list(words),
                quality_flags=list(segment.quality_flags),
            )
        )

    return _reindex(result)


def split_segments_into_sentences(
    segments: Iterable[TranscriptSegment],
    *,
    min_chars: int = 12,
    min_words: int = 2,
    max_chars_before_split: int = 180,
) -> list[TranscriptSegment]:
    """Split a sequence of segments into sentence-aware UI-friendly cards."""

    refined: list[TranscriptSegment] = []
    for segment in segments:
        refined.extend(
            split_segment_into_sentences(
                segment,
                min_chars=min_chars,
                min_words=min_words,
                max_chars_before_split=max_chars_before_split,
            )
        )

    return _reindex(refined)


def _reindex(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    for idx, segment in enumerate(sorted(segments, key=lambda item: (item.start, item.end)), start=1):
        segment.id = idx
    return segments
