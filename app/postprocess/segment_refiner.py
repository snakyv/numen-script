from __future__ import annotations

from collections.abc import Iterable

from app.core.models import TranscriptSegment, TranscriptWord
from app.postprocess.text_normalizer import normalize_text

_SENTENCE_TERMINATORS = (".", "!", "?", "…")


def _speaker_compatible(left: TranscriptSegment, right: TranscriptSegment, *, respect_speaker: bool) -> bool:
    if not respect_speaker:
        return True
    if left.speaker and right.speaker:
        return left.speaker == right.speaker
    return True


def _gap(left: TranscriptSegment, right: TranscriptSegment) -> float:
    return max(0.0, right.start - left.end)


def _is_micro(segment: TranscriptSegment, *, max_duration: float, max_words: int) -> bool:
    words = [part for part in normalize_text(segment.text).split(" ") if part]
    return segment.duration <= max_duration or len(words) <= max_words


def _looks_incomplete(segment: TranscriptSegment) -> bool:
    text = normalize_text(segment.text)
    if not text:
        return True
    return not text.endswith(_SENTENCE_TERMINATORS)


def _merge_two(left: TranscriptSegment, right: TranscriptSegment) -> TranscriptSegment:
    text = normalize_text(f"{left.text} {right.text}")
    quality_flags = sorted(set(left.quality_flags + right.quality_flags))
    words: list[TranscriptWord] = list(left.words) + list(right.words)

    return TranscriptSegment(
        id=left.id,
        start=min(left.start, right.start),
        end=max(left.end, right.end),
        text=text,
        speaker=left.speaker or right.speaker,
        avg_logprob=_average_optional(left.avg_logprob, right.avg_logprob),
        no_speech_prob=_max_optional(left.no_speech_prob, right.no_speech_prob),
        compression_ratio=_max_optional(left.compression_ratio, right.compression_ratio),
        words=words,
        quality_flags=quality_flags,
    )


def _average_optional(left: float | None, right: float | None) -> float | None:
    values = [value for value in (left, right) if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _max_optional(left: float | None, right: float | None) -> float | None:
    values = [value for value in (left, right) if value is not None]
    if not values:
        return None
    return max(values)


def refine_segments(
    segments: Iterable[TranscriptSegment],
    *,
    micro_duration_seconds: float = 1.4,
    micro_word_count: int = 2,
    max_merge_gap_seconds: float = 0.75,
    max_merged_duration_seconds: float = 24.0,
    respect_speaker: bool = True,
) -> list[TranscriptSegment]:
    """Merge tiny or contextually incomplete transcript segments.

    The refiner is intentionally conservative. It merges a segment with the next
    one when:
        - the gap is small;
        - speakers are equal or unknown when speaker-aware mode is enabled;
        - the result is not too long for editor readability;
        - the left segment is a micro-segment or does not look sentence-complete.

    This pass is safe both before and after diarization. Before diarization most
    speakers are unknown, so the function behaves context-aware. After
    diarization it becomes speaker-aware and avoids merging across known speaker
    changes.
    """

    ordered = [segment for segment in sorted(segments, key=lambda item: (item.start, item.end)) if normalize_text(segment.text)]
    if not ordered:
        return []

    refined: list[TranscriptSegment] = []
    index = 0

    while index < len(ordered):
        current = ordered[index]
        current.text = normalize_text(current.text)

        while index + 1 < len(ordered):
            nxt = ordered[index + 1]
            nxt.text = normalize_text(nxt.text)
            combined_duration = max(current.end, nxt.end) - min(current.start, nxt.start)
            can_merge = (
                _gap(current, nxt) <= max_merge_gap_seconds
                and combined_duration <= max_merged_duration_seconds
                and _speaker_compatible(current, nxt, respect_speaker=respect_speaker)
                and (_is_micro(current, max_duration=micro_duration_seconds, max_words=micro_word_count) or _looks_incomplete(current))
            )

            if not can_merge:
                break

            current = _merge_two(current, nxt)
            index += 1

        refined.append(current)
        index += 1

    return reindex_segments(refined)


def reindex_segments(segments: Iterable[TranscriptSegment]) -> list[TranscriptSegment]:
    result = list(sorted(segments, key=lambda item: (item.start, item.end)))
    for idx, segment in enumerate(result, start=1):
        segment.id = idx
    return result
