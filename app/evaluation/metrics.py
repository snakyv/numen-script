from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any, Protocol

_WORD_RE = re.compile(r"[\wА-Яа-яЁёІіЇїЄєҐґ]+", re.UNICODE)


class TimedTextSegment(Protocol):
    """Minimal structural contract used by boundary-quality evaluation."""

    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def text(self) -> str: ...


@dataclass(frozen=True, slots=True)
class BoundaryReferenceSegment:
    """Human-reviewed boundary reference independent of production models."""

    start: float
    end: float
    text: str


@dataclass(frozen=True, slots=True)
class ErrorRateMetrics:
    """Text-level evaluation metrics against a human reference transcript.

    WER and CER are optional because a benchmark case may be used only for
    performance profiling when no ground-truth text is available.
    """

    wer: float | None = None
    cer: float | None = None
    reference_word_count: int = 0
    hypothesis_word_count: int = 0
    reference_char_count: int = 0
    hypothesis_char_count: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Runtime metrics for one transcription run."""

    processing_seconds: float
    audio_duration_seconds: float
    rtf: float
    inference_seconds: float | None = None
    micro_rescue_attempted: int = 0
    micro_rescue_replaced: int = 0
    micro_rescue_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BoundaryQualityMetrics:
    """Metrics focused on speech/chunk boundaries rather than whole-file WER."""

    boundary_wer: float | None
    first_token_deletion_rate: float | None
    last_token_deletion_rate: float | None
    short_utterance_recall: float | None
    short_utterance_recalled: int
    duplicate_words_per_audio_hour: float
    timestamp_boundary_mae_seconds: float | None
    reference_segment_count: int
    matched_segment_count: int
    short_utterance_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_for_error_rate(text: str) -> str:
    """Normalize text before WER/CER calculation."""

    lowered = text.lower()
    tokens = _WORD_RE.findall(lowered)
    return " ".join(tokens)


def _tokens(text: str) -> list[str]:
    normalized = normalize_for_error_rate(text)
    return [] if not normalized else normalized.split()


def word_count(text: str) -> int:
    """Return a normalized word count."""

    return len(_tokens(text))


def char_count(text: str) -> int:
    """Return a normalized character count without spaces."""

    normalized = normalize_for_error_rate(text)
    return len(normalized.replace(" ", ""))



def _edit_operation_counts(reference_tokens: Sequence[str], hypothesis_tokens: Sequence[str]) -> tuple[int, int, int, int]:
    """Return substitutions, deletions, insertions, and hits deterministically."""

    rows = len(reference_tokens) + 1
    columns = len(hypothesis_tokens) + 1
    costs = [[0] * columns for _ in range(rows)]
    operations = [[""] * columns for _ in range(rows)]
    for row in range(1, rows):
        costs[row][0] = row
        operations[row][0] = "delete"
    for column in range(1, columns):
        costs[0][column] = column
        operations[0][column] = "insert"
    priority = {"hit": 0, "substitute": 1, "delete": 2, "insert": 3}
    for row in range(1, rows):
        for column in range(1, columns):
            if reference_tokens[row - 1] == hypothesis_tokens[column - 1]:
                candidates = [(costs[row - 1][column - 1], "hit")]
            else:
                candidates = [(costs[row - 1][column - 1] + 1, "substitute")]
            candidates.extend(
                [
                    (costs[row - 1][column] + 1, "delete"),
                    (costs[row][column - 1] + 1, "insert"),
                ]
            )
            cost, operation = min(candidates, key=lambda item: (item[0], priority[item[1]]))
            costs[row][column] = cost
            operations[row][column] = operation

    substitutions = deletions = insertions = hits = 0
    row = len(reference_tokens)
    column = len(hypothesis_tokens)
    while row > 0 or column > 0:
        operation = operations[row][column]
        if operation == "hit":
            hits += 1
            row -= 1
            column -= 1
        elif operation == "substitute":
            substitutions += 1
            row -= 1
            column -= 1
        elif operation == "delete":
            deletions += 1
            row -= 1
        elif operation == "insert":
            insertions += 1
            column -= 1
        else:
            break
    return substitutions, deletions, insertions, hits

def calculate_wer(reference: str, hypothesis: str) -> float:
    """Calculate deterministic word error rate without optional runtime dependencies."""

    reference_tokens = _tokens(reference)
    hypothesis_tokens = _tokens(hypothesis)
    if not reference_tokens and not hypothesis_tokens:
        return 0.0
    if not reference_tokens:
        return 1.0
    substitutions, deletions, insertions, _ = _edit_operation_counts(
        reference_tokens, hypothesis_tokens
    )
    return (substitutions + deletions + insertions) / len(reference_tokens)


def calculate_cer(reference: str, hypothesis: str) -> float:
    """Calculate deterministic character error rate on normalized text."""

    reference_chars = list(normalize_for_error_rate(reference).replace(" ", ""))
    hypothesis_chars = list(normalize_for_error_rate(hypothesis).replace(" ", ""))
    if not reference_chars and not hypothesis_chars:
        return 0.0
    if not reference_chars:
        return 1.0
    substitutions, deletions, insertions, _ = _edit_operation_counts(
        reference_chars, hypothesis_chars
    )
    return (substitutions + deletions + insertions) / len(reference_chars)

def calculate_rtf(processing_seconds: float, audio_duration_seconds: float) -> float:
    """Calculate Real Time Factor."""

    if audio_duration_seconds <= 0:
        return 0.0
    return float(processing_seconds / audio_duration_seconds)


def calculate_error_rates(reference: str | None, hypothesis: str) -> ErrorRateMetrics:
    """Calculate WER/CER and basic reference/hypothesis sizes."""

    reference_text = reference or ""
    if not reference_text.strip():
        return ErrorRateMetrics(
            wer=None,
            cer=None,
            reference_word_count=0,
            hypothesis_word_count=word_count(hypothesis),
            reference_char_count=0,
            hypothesis_char_count=char_count(hypothesis),
        )

    reference_tokens = _tokens(reference_text)
    hypothesis_tokens = _tokens(hypothesis)
    substitutions, deletions, insertions, hits = _edit_operation_counts(
        reference_tokens, hypothesis_tokens
    )
    return ErrorRateMetrics(
        wer=calculate_wer(reference_text, hypothesis),
        cer=calculate_cer(reference_text, hypothesis),
        reference_word_count=len(reference_tokens),
        hypothesis_word_count=len(hypothesis_tokens),
        reference_char_count=char_count(reference_text),
        hypothesis_char_count=char_count(hypothesis),
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        hits=hits,
    )


def calculate_performance_metrics(
    *,
    processing_seconds: float,
    audio_duration_seconds: float,
    inference_seconds: float | None = None,
    micro_rescue_attempted: int = 0,
    micro_rescue_replaced: int = 0,
    micro_rescue_seconds: float = 0.0,
) -> PerformanceMetrics:
    """Build runtime metrics for a benchmark case."""

    return PerformanceMetrics(
        processing_seconds=round(float(processing_seconds), 4),
        audio_duration_seconds=round(float(audio_duration_seconds), 4),
        rtf=round(calculate_rtf(processing_seconds, audio_duration_seconds), 6),
        inference_seconds=(None if inference_seconds is None else round(float(inference_seconds), 4)),
        micro_rescue_attempted=max(0, int(micro_rescue_attempted)),
        micro_rescue_replaced=max(0, int(micro_rescue_replaced)),
        micro_rescue_seconds=round(float(micro_rescue_seconds), 4),
    )


def _token_error_rate(reference_tokens: Sequence[str], hypothesis_tokens: Sequence[str]) -> float:
    """Return Levenshtein word error rate without optional dependencies."""

    if not reference_tokens:
        return 0.0 if not hypothesis_tokens else 1.0
    previous = list(range(len(hypothesis_tokens) + 1))
    for row_index, reference_token in enumerate(reference_tokens, start=1):
        current = [row_index]
        for column_index, hypothesis_token in enumerate(hypothesis_tokens, start=1):
            substitution_cost = 0 if reference_token == hypothesis_token else 1
            current.append(
                min(
                    previous[column_index] + 1,
                    current[column_index - 1] + 1,
                    previous[column_index - 1] + substitution_cost,
                )
            )
        previous = current
    return previous[-1] / len(reference_tokens)


def _temporal_overlap_seconds(left: TimedTextSegment, right: TimedTextSegment) -> float:
    return max(0.0, min(float(left.end), float(right.end)) - max(float(left.start), float(right.start)))


def _match_reference_segments(
    references: Sequence[TimedTextSegment],
    hypotheses: Sequence[TimedTextSegment],
    *,
    tolerance_seconds: float,
) -> list[tuple[TimedTextSegment, TimedTextSegment | None]]:
    available = set(range(len(hypotheses)))
    matches: list[tuple[TimedTextSegment, TimedTextSegment | None]] = []

    for reference in references:
        reference_center = (float(reference.start) + float(reference.end)) / 2.0
        candidates: list[tuple[float, float, int]] = []
        for index in sorted(available):
            hypothesis = hypotheses[index]
            overlap = _temporal_overlap_seconds(reference, hypothesis)
            hypothesis_center = (float(hypothesis.start) + float(hypothesis.end)) / 2.0
            center_distance = abs(reference_center - hypothesis_center)
            if overlap <= 0.0 and center_distance > tolerance_seconds:
                continue
            candidates.append((-overlap, center_distance, index))

        if not candidates:
            matches.append((reference, None))
            continue

        _, _, selected_index = min(candidates)
        available.remove(selected_index)
        matches.append((reference, hypotheses[selected_index]))

    return matches


def _count_overlap_duplicates(hypotheses: Sequence[TimedTextSegment]) -> int:
    duplicates = 0
    ordered = sorted(hypotheses, key=lambda item: (float(item.start), float(item.end)))
    for previous, current in zip(ordered, ordered[1:], strict=False):
        if _temporal_overlap_seconds(previous, current) <= 0.0:
            continue
        previous_tokens = _tokens(previous.text)
        current_tokens = _tokens(current.text)
        maximum = min(12, len(previous_tokens), len(current_tokens))
        for size in range(maximum, 0, -1):
            if previous_tokens[-size:] == current_tokens[:size]:
                duplicates += size
                break
    return duplicates


def calculate_boundary_quality_metrics(
    references: Sequence[TimedTextSegment],
    hypotheses: Sequence[TimedTextSegment],
    *,
    audio_duration_seconds: float,
    match_tolerance_seconds: float = 1.0,
    short_utterance_max_words: int = 3,
) -> BoundaryQualityMetrics:
    """Calculate deletion, duplication, and timestamp metrics around boundaries.

    Matching is deterministic and one-to-one. It first favors temporal overlap,
    then the smallest center-distance. The function performs no transcript
    mutation and can therefore be used as a release gate for segmentation work.
    """

    ordered_references = sorted(references, key=lambda item: (float(item.start), float(item.end)))
    ordered_hypotheses = sorted(hypotheses, key=lambda item: (float(item.start), float(item.end)))
    matches = _match_reference_segments(
        ordered_references,
        ordered_hypotheses,
        tolerance_seconds=max(0.0, float(match_tolerance_seconds)),
    )

    first_deletions = 0
    last_deletions = 0
    boundary_reference_tokens: list[str] = []
    boundary_hypothesis_tokens: list[str] = []
    timestamp_errors: list[float] = []
    short_total = 0
    short_recalled = 0
    matched = 0

    for reference, hypothesis in matches:
        reference_tokens = _tokens(reference.text)
        if not reference_tokens:
            continue

        boundary_reference_tokens.extend(
            reference_tokens[:1] + (reference_tokens[-1:] if len(reference_tokens) > 1 else [])
        )
        if len(reference_tokens) <= max(1, int(short_utterance_max_words)):
            short_total += 1

        hypothesis_tokens = [] if hypothesis is None else _tokens(hypothesis.text)
        if hypothesis is not None:
            matched += 1
            timestamp_errors.extend(
                [
                    abs(float(reference.start) - float(hypothesis.start)),
                    abs(float(reference.end) - float(hypothesis.end)),
                ]
            )
        if hypothesis_tokens:
            boundary_hypothesis_tokens.extend(
                hypothesis_tokens[:1] + (hypothesis_tokens[-1:] if len(hypothesis_tokens) > 1 else [])
            )
            if len(reference_tokens) <= max(1, int(short_utterance_max_words)):
                short_recalled += 1

        first_probe = hypothesis_tokens[:2]
        last_probe = hypothesis_tokens[-2:]
        if reference_tokens[0] not in first_probe:
            first_deletions += 1
        if reference_tokens[-1] not in last_probe:
            last_deletions += 1

    measurable_count = sum(1 for item in ordered_references if _tokens(item.text))
    duration_hours = max(0.0, float(audio_duration_seconds)) / 3600.0
    duplicate_words = _count_overlap_duplicates(ordered_hypotheses)

    return BoundaryQualityMetrics(
        boundary_wer=(
            _token_error_rate(boundary_reference_tokens, boundary_hypothesis_tokens)
            if boundary_reference_tokens
            else None
        ),
        first_token_deletion_rate=(first_deletions / measurable_count if measurable_count else None),
        last_token_deletion_rate=(last_deletions / measurable_count if measurable_count else None),
        short_utterance_recall=(short_recalled / short_total if short_total else None),
        short_utterance_recalled=short_recalled,
        duplicate_words_per_audio_hour=(duplicate_words / duration_hours if duration_hours > 0.0 else 0.0),
        timestamp_boundary_mae_seconds=(fmean(timestamp_errors) if timestamp_errors else None),
        reference_segment_count=measurable_count,
        matched_segment_count=matched,
        short_utterance_count=short_total,
    )
