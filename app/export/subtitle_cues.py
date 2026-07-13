from __future__ import annotations

import hashlib
import json
import math
import re
import textwrap
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.core.models import TranscriptSegment

_WORD_RE = re.compile(r"[\w']+", flags=re.UNICODE)
_EPSILON_SECONDS = 0.001
_MIN_SOURCE_INTERVAL_SECONDS = 0.05
_BAD_CUE_ENDINGS = {
    "a",
    "am",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "if",
    "in",
    "is",
    "may",
    "might",
    "must",
    "my",
    "of",
    "on",
    "or",
    "our",
    "should",
    "so",
    "that",
    "the",
    "their",
    "then",
    "to",
    "was",
    "were",
    "when",
    "which",
    "who",
    "will",
    "with",
    "would",
    "your",
    "i'm",
    "he's",
    "she's",
    "it's",
    "we're",
    "they're",
    "i've",
    "we've",
    "they've",
}


@dataclass(frozen=True, slots=True)
class SubtitleCuePolicy:
    """Deterministic readability and timing limits for subtitle exports."""

    max_duration_seconds: float = 7.0
    max_words: int = 14
    max_characters: int = 84
    max_line_characters: int = 42
    max_lines: int = 2

    def validate(self) -> None:
        if self.max_duration_seconds <= 0:
            raise ValueError("Subtitle max duration must be positive.")
        if self.max_words <= 0:
            raise ValueError("Subtitle max word count must be positive.")
        if self.max_characters <= 0:
            raise ValueError("Subtitle max character count must be positive.")
        if self.max_line_characters <= 0:
            raise ValueError("Subtitle line width must be positive.")
        if self.max_lines <= 0:
            raise ValueError("Subtitle line count must be positive.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SubtitleCue:
    index: int
    start: float
    end: float
    text: str
    speaker: str | None
    source_segment_ids: tuple[int, ...]
    quality_flags: tuple[str, ...] = ()

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def word_count(self) -> int:
        return len(_tokens(self.text))

    @property
    def character_count(self) -> int:
        return len(self.text.replace("\n", " "))

    def display_text(self) -> str:
        prefix = f"{self.speaker}: " if self.speaker else ""
        return f"{prefix}{self.text}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start": round(self.start, 6),
            "end": round(self.end, 6),
            "duration": round(self.duration, 6),
            "text": self.text,
            "speaker": self.speaker,
            "source_segment_ids": list(self.source_segment_ids),
            "quality_flags": list(self.quality_flags),
            "word_count": self.word_count,
            "character_count": self.character_count,
        }


@dataclass(frozen=True, slots=True)
class SubtitleTimelineReport:
    source_segment_count: int
    cue_count: int
    split_count: int
    overlap_repairs: int
    clipped_previous_boundaries: int
    shifted_next_boundaries: int
    redistributed_boundaries: int
    zero_duration_repairs: int
    source_token_count: int
    cue_token_count: int
    token_sequence_sha256: str
    max_cue_duration_seconds: float
    max_cue_words: int
    max_cue_characters: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SubtitleTrack:
    policy: SubtitleCuePolicy
    cues: tuple[SubtitleCue, ...]
    report: SubtitleTimelineReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "kind": "timeline_safe_subtitle_track",
            "policy": self.policy.to_dict(),
            "report": self.report.to_dict(),
            "cues": [cue.to_dict() for cue in self.cues],
        }


@dataclass(slots=True)
class _TimelineUnit:
    source_id: int
    start: float
    end: float
    text: str
    speaker: str | None
    quality_flags: tuple[str, ...]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class _TimelineRepairCounters:
    overlap_repairs: int = 0
    clipped_previous_boundaries: int = 0
    shifted_next_boundaries: int = 0
    redistributed_boundaries: int = 0
    zero_duration_repairs: int = 0


def build_subtitle_track(
    segments: Sequence[TranscriptSegment],
    *,
    audio_duration_seconds: float,
    policy: SubtitleCuePolicy | None = None,
) -> SubtitleTrack:
    """Build non-overlapping subtitle cues without changing spoken token order.

    Readable transcript segments are treated as immutable semantic input. A
    private timeline copy is repaired and split specifically for timed export.
    """

    effective_policy = policy or SubtitleCuePolicy()
    effective_policy.validate()
    source_segments = [segment for segment in segments if segment.text.strip()]
    units = [_unit_from_segment(segment, audio_duration_seconds) for segment in source_segments]
    counters = _TimelineRepairCounters()
    warnings: list[str] = []
    _repair_timeline(
        units,
        audio_duration_seconds=audio_duration_seconds,
        counters=counters,
        warnings=warnings,
    )

    cue_drafts: list[SubtitleCue] = []
    split_count = 0
    for unit in units:
        groups = _split_unit_text(unit, effective_policy)
        split_count += max(0, len(groups) - 1)
        intervals = _allocate_intervals(unit.start, unit.end, groups)
        for group, (start, end) in zip(groups, intervals, strict=True):
            wrapped_text = _wrap_group(group, unit.speaker, effective_policy)
            cue_drafts.append(
                SubtitleCue(
                    index=len(cue_drafts) + 1,
                    start=start,
                    end=end,
                    text=wrapped_text,
                    speaker=unit.speaker,
                    source_segment_ids=(unit.source_id,),
                    quality_flags=unit.quality_flags,
                )
            )

    cues = _finalize_cue_timeline(
        cue_drafts,
        audio_duration_seconds=audio_duration_seconds,
        counters=counters,
        warnings=warnings,
    )
    source_tokens = _tokens_from_segments(source_segments)
    cue_tokens = _tokens_from_cues(cues)
    if source_tokens != cue_tokens:
        raise ValueError("Subtitle cue generation changed the spoken token sequence.")
    _validate_cues(cues, effective_policy, warnings)

    token_sequence_sha256 = hashlib.sha256(
        "\u241f".join(source_tokens).encode("utf-8")
    ).hexdigest()
    report = SubtitleTimelineReport(
        source_segment_count=len(source_segments),
        cue_count=len(cues),
        split_count=split_count,
        overlap_repairs=counters.overlap_repairs,
        clipped_previous_boundaries=counters.clipped_previous_boundaries,
        shifted_next_boundaries=counters.shifted_next_boundaries,
        redistributed_boundaries=counters.redistributed_boundaries,
        zero_duration_repairs=counters.zero_duration_repairs,
        source_token_count=len(source_tokens),
        cue_token_count=len(cue_tokens),
        token_sequence_sha256=token_sequence_sha256,
        max_cue_duration_seconds=round(max((cue.duration for cue in cues), default=0.0), 6),
        max_cue_words=max((cue.word_count for cue in cues), default=0),
        max_cue_characters=max((cue.character_count for cue in cues), default=0),
        warnings=tuple(dict.fromkeys(warnings)),
    )
    return SubtitleTrack(policy=effective_policy, cues=tuple(cues), report=report)


def write_subtitle_track(track: SubtitleTrack, output_path: Path) -> None:
    output_path.write_text(
        json.dumps(track.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _unit_from_segment(segment: TranscriptSegment, audio_duration_seconds: float) -> _TimelineUnit:
    upper_bound = max(0.0, audio_duration_seconds)
    start = max(0.0, float(segment.start))
    end = max(start, float(segment.end))
    if upper_bound > 0:
        start = min(start, upper_bound)
        end = min(max(start, end), upper_bound)
    return _TimelineUnit(
        source_id=segment.id,
        start=start,
        end=end,
        text=" ".join(segment.text.split()),
        speaker=segment.speaker,
        quality_flags=tuple(segment.quality_flags),
    )


def _repair_timeline(
    units: list[_TimelineUnit],
    *,
    audio_duration_seconds: float,
    counters: _TimelineRepairCounters,
    warnings: list[str],
) -> None:
    if not units:
        return

    for index in range(len(units) - 1):
        current = units[index]
        following = units[index + 1]
        _repair_zero_duration(
            current,
            following_start=following.start,
            audio_duration_seconds=audio_duration_seconds,
            counters=counters,
        )
        if current.end <= following.start:
            continue

        counters.overlap_repairs += 1
        original_overlap = current.end - following.start
        if following.start - current.start >= _MIN_SOURCE_INTERVAL_SECONDS:
            current.end = following.start
            counters.clipped_previous_boundaries += 1
            continue

        if following.end - current.end >= _MIN_SOURCE_INTERVAL_SECONDS:
            following.start = current.end
            counters.shifted_next_boundaries += 1
            continue

        span_start = current.start
        span_end = max(current.end, following.end, span_start + 2 * _EPSILON_SECONDS)
        current_weight = max(1, len(_tokens(current.text)))
        following_weight = max(1, len(_tokens(following.text)))
        boundary = span_start + (span_end - span_start) * (
            current_weight / (current_weight + following_weight)
        )
        boundary = min(
            max(boundary, span_start + _EPSILON_SECONDS),
            span_end - _EPSILON_SECONDS,
        )
        current.end = boundary
        following.start = boundary
        following.end = max(following.end, boundary + _EPSILON_SECONDS)
        counters.redistributed_boundaries += 1
        warnings.append(
            "Redistributed contradictory nested source intervals at segments "
            f"{current.source_id}/{following.source_id} (overlap {original_overlap:.3f}s)."
        )

    _repair_zero_duration(
        units[-1],
        following_start=None,
        audio_duration_seconds=audio_duration_seconds,
        counters=counters,
    )


def _repair_zero_duration(
    unit: _TimelineUnit,
    *,
    following_start: float | None,
    audio_duration_seconds: float,
    counters: _TimelineRepairCounters,
) -> None:
    if unit.end > unit.start:
        return
    upper_candidates = [
        value
        for value in (following_start, audio_duration_seconds if audio_duration_seconds > 0 else None)
        if value is not None and value > unit.start
    ]
    if upper_candidates:
        unit.end = max(unit.start + _EPSILON_SECONDS, min(upper_candidates))
    else:
        unit.end = unit.start + _EPSILON_SECONDS
    counters.zero_duration_repairs += 1


def _split_unit_text(unit: _TimelineUnit, policy: SubtitleCuePolicy) -> list[str]:
    words = unit.text.split()
    if not words:
        return []

    duration_parts = max(1, math.ceil(unit.duration / policy.max_duration_seconds))
    duration_word_limit = max(1, math.ceil(len(words) / duration_parts))
    effective_word_limit = min(policy.max_words, duration_word_limit)

    groups: list[list[str]] = []
    current: list[str] = []
    for word in words:
        candidate = [*current, word]
        if current and not _group_fits(candidate, unit.speaker, effective_word_limit, policy):
            groups.append(current)
            current = [word]
        else:
            current = candidate
    if current:
        groups.append(current)

    # A duration-derived limit can still be missed when character or line limits
    # created uneven groups. Split the longest groups until the requested count
    # is reached, without ever reordering or duplicating words.
    while len(groups) < duration_parts:
        splittable = [
            (len(group), index)
            for index, group in enumerate(groups)
            if len(group) > 1
        ]
        if not splittable:
            break
        _, index = max(splittable)
        group = groups[index]
        midpoint = len(group) // 2
        groups[index : index + 1] = [group[:midpoint], group[midpoint:]]

    _rebalance_group_boundaries(groups, unit.speaker, policy)
    return [" ".join(group) for group in groups]


def _rebalance_group_boundaries(
    groups: list[list[str]],
    speaker: str | None,
    policy: SubtitleCuePolicy,
) -> None:
    """Prefer sentence and phrase boundaries without changing cue count."""

    for _ in range(3):
        changed = False
        for index in range(len(groups) - 1):
            current = groups[index]
            following = groups[index + 1]
            if len(current) <= 1:
                continue

            terminal_index = _last_terminal_token_index(current[:-1])
            if terminal_index is not None:
                trailing = current[terminal_index + 1 :]
                candidate_following = [*trailing, *following]
                if (
                    0 < len(trailing) <= 5
                    and _group_fits(
                        candidate_following,
                        speaker,
                        policy.max_words,
                        policy,
                    )
                ):
                    groups[index] = current[: terminal_index + 1]
                    groups[index + 1] = candidate_following
                    current = groups[index]
                    following = groups[index + 1]
                    changed = True

            while len(current) > 1 and _bad_cue_ending(current[-1]):
                candidate_following = [current[-1], *following]
                if not _group_fits(
                    candidate_following,
                    speaker,
                    policy.max_words,
                    policy,
                ):
                    break
                moved = current.pop()
                following.insert(0, moved)
                changed = True
        if not changed:
            break


def _last_terminal_token_index(words: Sequence[str]) -> int | None:
    for index in range(len(words) - 1, -1, -1):
        if words[index].rstrip("\"')]} ").endswith((".", "!", "?")):
            return index
    return None


def _bad_cue_ending(word: str) -> bool:
    normalized = re.sub(r"[^\w']+", "", word, flags=re.UNICODE).casefold()
    return normalized in _BAD_CUE_ENDINGS


def _group_fits(
    words: Sequence[str],
    speaker: str | None,
    effective_word_limit: int,
    policy: SubtitleCuePolicy,
) -> bool:
    if len(words) > effective_word_limit:
        return False
    text = " ".join(words)
    if len(text) > policy.max_characters:
        return False
    display = f"{speaker}: {text}" if speaker else text
    lines = _wrap_lines(display, policy.max_line_characters)
    return len(lines) <= policy.max_lines


def _wrap_group(text: str, speaker: str | None, policy: SubtitleCuePolicy) -> str:
    # The speaker prefix is rendered separately by exporters. Reserve its width
    # on the first line so the final visible cue still follows the line policy.
    prefix = f"{speaker}: " if speaker else ""
    first_width = max(8, policy.max_line_characters - len(prefix))
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    width = first_width
    for word in words:
        candidate = " ".join([*current, word])
        if current and len(candidate) > width:
            lines.append(" ".join(current))
            current = [word]
            width = policy.max_line_characters
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines)


def _wrap_lines(text: str, width: int) -> list[str]:
    return textwrap.wrap(
        text,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
        replace_whitespace=False,
        drop_whitespace=True,
    ) or [""]


def _allocate_intervals(start: float, end: float, groups: Sequence[str]) -> list[tuple[float, float]]:
    if not groups:
        return []
    duration = max(_EPSILON_SECONDS * len(groups), end - start)
    effective_end = start + duration
    step = duration / len(groups)
    intervals: list[tuple[float, float]] = []
    cursor = start
    for index in range(len(groups)):
        cue_end = effective_end if index == len(groups) - 1 else start + step * (index + 1)
        cue_end = max(cursor + _EPSILON_SECONDS, cue_end)
        intervals.append((cursor, cue_end))
        cursor = cue_end
    return intervals


def _finalize_cue_timeline(
    cues: Sequence[SubtitleCue],
    *,
    audio_duration_seconds: float,
    counters: _TimelineRepairCounters,
    warnings: list[str],
) -> list[SubtitleCue]:
    finalized: list[SubtitleCue] = []
    previous_end = 0.0
    upper_bound = max(0.0, audio_duration_seconds)
    for cue in cues:
        start = max(0.0, cue.start)
        end = max(start + _EPSILON_SECONDS, cue.end)
        if start < previous_end:
            counters.overlap_repairs += 1
            start = previous_end
            counters.shifted_next_boundaries += 1
        if end <= start:
            end = start + _EPSILON_SECONDS
            counters.zero_duration_repairs += 1
        if upper_bound > 0 and end > upper_bound:
            if start < upper_bound:
                end = upper_bound
            else:
                warnings.append(
                    f"Cue {cue.index} exceeds audio duration after timeline repair; "
                    "preserving monotonic timing beyond the media bound."
                )
        finalized.append(
            SubtitleCue(
                index=len(finalized) + 1,
                start=start,
                end=end,
                text=cue.text,
                speaker=cue.speaker,
                source_segment_ids=cue.source_segment_ids,
                quality_flags=cue.quality_flags,
            )
        )
        previous_end = end
    return finalized


def _validate_cues(
    cues: Sequence[SubtitleCue],
    policy: SubtitleCuePolicy,
    warnings: list[str],
) -> None:
    previous_end = 0.0
    for cue in cues:
        if cue.start < -1e-9 or cue.end <= cue.start:
            raise ValueError(f"Invalid subtitle cue interval at cue {cue.index}.")
        if cue.start + 1e-9 < previous_end:
            raise ValueError(f"Subtitle cue timeline overlaps at cue {cue.index}.")
        previous_end = cue.end
        display_lines = cue.display_text().splitlines()
        if cue.duration > policy.max_duration_seconds + 1e-6:
            warnings.append(
                f"Cue {cue.index} duration {cue.duration:.3f}s exceeds "
                f"{policy.max_duration_seconds:.3f}s because the source interval cannot "
                "be split further without changing a token."
            )
        if cue.word_count > policy.max_words:
            warnings.append(
                f"Cue {cue.index} contains {cue.word_count} words, exceeding {policy.max_words}."
            )
        if cue.character_count > policy.max_characters:
            warnings.append(
                f"Cue {cue.index} contains {cue.character_count} characters, "
                f"exceeding {policy.max_characters}."
            )
        if len(display_lines) > policy.max_lines:
            warnings.append(
                f"Cue {cue.index} uses {len(display_lines)} lines, exceeding {policy.max_lines}."
            )
        for line in display_lines:
            if len(line) > policy.max_line_characters:
                warnings.append(
                    f"Cue {cue.index} line length {len(line)} exceeds "
                    f"{policy.max_line_characters}."
                )


def _tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _WORD_RE.finditer(text)]


def _tokens_from_segments(segments: Iterable[TranscriptSegment]) -> list[str]:
    return [token for segment in segments for token in _tokens(segment.text)]


def _tokens_from_cues(cues: Iterable[SubtitleCue]) -> list[str]:
    return [token for cue in cues for token in _tokens(cue.text)]
