from __future__ import annotations

import copy
import re
from dataclasses import dataclass

from app.core.models import TranscriptSegment, TranscriptWord

_TOKEN_PATTERN = re.compile(r"[\w']+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class BoundaryReconciliationStats:
    duplicate_segments_removed: int = 0
    prefix_words_removed: int = 0
    timestamp_repairs: int = 0


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_PATTERN.findall(text)]


def _segment_rank(segment: TranscriptSegment) -> tuple[float, float, int, float]:
    logprob = segment.avg_logprob if segment.avg_logprob is not None else -99.0
    no_speech = segment.no_speech_prob if segment.no_speech_prob is not None else 1.0
    word_count = len(segment.words)
    duration = max(0.0, segment.end - segment.start)
    return (logprob, -no_speech, word_count, duration)


def _overlaps(left: TranscriptSegment, right: TranscriptSegment, tolerance: float) -> bool:
    return right.start <= left.end + tolerance and left.start <= right.end + tolerance


def _clone_with_clamped_timestamps(
    segment: TranscriptSegment,
    *,
    duration: float,
) -> tuple[TranscriptSegment | None, int]:
    item = copy.deepcopy(segment)
    repairs = 0
    start = max(0.0, min(float(item.start), duration))
    end = max(0.0, min(float(item.end), duration))
    if start != item.start or end != item.end:
        repairs += 1
    if end <= start:
        return None, repairs + 1
    item.start = start
    item.end = end

    clean_words: list[TranscriptWord] = []
    for word in item.words:
        word_start = max(start, min(float(word.start), end))
        word_end = max(start, min(float(word.end), end))
        if word_end <= word_start:
            repairs += 1
            continue
        if word_start != word.start or word_end != word.end:
            repairs += 1
        clean_words.append(
            TranscriptWord(
                start=word_start,
                end=word_end,
                word=word.word,
                probability=word.probability,
            )
        )
    item.words = clean_words
    return item, repairs


def _matching_word_prefix(left: TranscriptSegment, right: TranscriptSegment) -> int:
    if not left.words or not right.words:
        return 0
    left_tokens = [_tokens(word.word) for word in left.words]
    right_tokens = [_tokens(word.word) for word in right.words]
    normalized_left = [parts[0] for parts in left_tokens if parts]
    normalized_right = [parts[0] for parts in right_tokens if parts]
    maximum = min(12, len(normalized_left), len(normalized_right))
    for size in range(maximum, 0, -1):
        if normalized_left[-size:] != normalized_right[:size]:
            continue
        left_word = left.words[-1]
        right_word = right.words[0]
        if right_word.start <= left_word.end + 0.35:
            return size
    return 0


def reconcile_chunk_boundaries(
    segments: list[TranscriptSegment],
    *,
    audio_duration_seconds: float,
    overlap_tolerance_seconds: float = 0.35,
) -> tuple[list[TranscriptSegment], BoundaryReconciliationStats]:
    """Deterministically reconcile only overlap-induced boundary duplicates.

    The function deliberately avoids semantic rewriting. It removes exact
    overlapping duplicate segments and, when word timestamps prove a shared
    suffix/prefix, trims only the duplicated prefix from the later segment.
    """

    duration = max(0.0, float(audio_duration_seconds))
    prepared: list[TranscriptSegment] = []
    timestamp_repairs = 0
    for segment in segments:
        if not segment.text or not segment.text.strip():
            continue
        item, repairs = _clone_with_clamped_timestamps(segment, duration=duration)
        timestamp_repairs += repairs
        if item is not None:
            prepared.append(item)
    prepared.sort(key=lambda item: (item.start, item.end, item.text.casefold()))

    result: list[TranscriptSegment] = []
    duplicates_removed = 0
    prefix_words_removed = 0

    for current in prepared:
        if not result:
            result.append(current)
            continue

        previous = result[-1]
        previous_tokens = _tokens(previous.text)
        current_tokens = _tokens(current.text)
        if (
            previous_tokens
            and previous_tokens == current_tokens
            and _overlaps(previous, current, overlap_tolerance_seconds)
        ):
            duplicates_removed += 1
            if _segment_rank(current) > _segment_rank(previous):
                result[-1] = current
            continue

        duplicate_prefix = _matching_word_prefix(previous, current)
        if duplicate_prefix:
            # One-token trimming is safe only when the duplicated word itself
            # overlaps in time. Larger textual overlaps are already strong proof.
            remaining_words = current.words[duplicate_prefix:]
            if remaining_words:
                current.words = remaining_words
                current.start = max(current.start, remaining_words[0].start)
                current.text = " ".join(word.word.strip() for word in remaining_words).strip()
                prefix_words_removed += duplicate_prefix
            else:
                duplicates_removed += 1
                continue

        result.append(current)

    for index, segment in enumerate(result, start=1):
        segment.id = index

    return result, BoundaryReconciliationStats(
        duplicate_segments_removed=duplicates_removed,
        prefix_words_removed=prefix_words_removed,
        timestamp_repairs=timestamp_repairs,
    )
