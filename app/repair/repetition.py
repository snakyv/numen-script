from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

DETECTOR_VERSION = "repair-repetition-detector-v2"


class RepetitionKind(StrEnum):
    NONE = "none"
    NATURAL_REPETITION = "natural_repetition"
    DECODER_LOOP = "decoder_loop"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class RepetitionAnalysis:
    detector_version: str
    kind: RepetitionKind
    token_count: int
    lexical_diversity: float
    unigram_repetition_ratio: float
    repeated_ngram_ratio: float
    repeated_span_ratio: float
    context_progression_ratio: float
    max_cycle_repetitions: int
    cycle_token_count: int
    repeated_cycle: tuple[str, ...]
    decoder_loop_score: float
    natural_repetition_score: float
    supporting_signals: tuple[str, ...]
    opposing_signals: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["kind"] = self.kind.value
        return payload


_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


def tokenize_repair_text(text: str) -> list[str]:
    return [token.replace("’", "'").lower() for token in _TOKEN_RE.findall(text)]


def analyze_repetition(
    text: str,
    *,
    compression_ratio: float | None = None,
    avg_logprob: float | None = None,
    timestamp_flags: tuple[str, ...] = (),
    legacy_flags: tuple[str, ...] = (),
) -> RepetitionAnalysis:
    tokens = tokenize_repair_text(text)
    token_count = len(tokens)
    if token_count < 2:
        return RepetitionAnalysis(
            detector_version=DETECTOR_VERSION,
            kind=RepetitionKind.NONE,
            token_count=token_count,
            lexical_diversity=1.0 if token_count else 0.0,
            unigram_repetition_ratio=0.0,
            repeated_ngram_ratio=0.0,
            repeated_span_ratio=0.0,
            context_progression_ratio=0.0,
            max_cycle_repetitions=0,
            cycle_token_count=0,
            repeated_cycle=(),
            decoder_loop_score=0.0,
            natural_repetition_score=0.0,
            supporting_signals=(),
            opposing_signals=(),
        )

    counts = Counter(tokens)
    repeated_unigrams = sum(max(0, count - 1) for count in counts.values())
    unigram_ratio = repeated_unigrams / token_count
    lexical_diversity = len(counts) / token_count
    repeated_ngram_ratio = _repeated_ngram_ratio(tokens)
    cycle_repetitions, cycle_size, cycle, cycle_coverage = _strongest_contiguous_cycle(tokens)
    progression_ratio = _context_progression_ratio(tokens, counts)

    loop_score = (
        0.52 * cycle_coverage
        + 0.18 * min(1.0, max(0, cycle_repetitions - 2) / 3.0)
        + 0.14 * repeated_ngram_ratio
        + 0.08 * max(0.0, 1.0 - lexical_diversity)
        + 0.08 * max(0.0, 1.0 - progression_ratio)
    )
    supporting: list[str] = []
    opposing: list[str] = []

    if cycle_repetitions >= 3 and cycle_coverage >= 0.30:
        supporting.append("contiguous_cycle_repeated_three_or_more_times")
    if cycle_coverage >= 0.50:
        supporting.append("repeated_cycle_dominates_text")
    if repeated_ngram_ratio >= 0.35:
        supporting.append("high_repeated_ngram_coverage")
    if compression_ratio is not None and compression_ratio >= 2.35:
        loop_score += 0.12
        supporting.append("high_compression_ratio")
    elif compression_ratio is not None and compression_ratio < 1.80:
        opposing.append("normal_compression_ratio")
    if avg_logprob is not None and avg_logprob <= -0.95:
        loop_score += 0.08
        supporting.append("weak_asr_log_probability")
    elif avg_logprob is not None and avg_logprob > -0.60:
        opposing.append("strong_asr_log_probability")
    if timestamp_flags:
        loop_score += 0.08
        supporting.append("timestamp_progression_anomaly")
    if set(legacy_flags) & {"repetition_loop", "repeated_ngram"}:
        # Legacy quality flags are correlated with the old detector. They are
        # intentionally weak corroboration, never sufficient on their own.
        loop_score += 0.025
        supporting.append("legacy_repetition_flag")

    natural_score = (
        0.34 * unigram_ratio
        + 0.28 * progression_ratio
        + 0.22 * lexical_diversity
        + 0.16 * min(1.0, token_count / 24.0)
    )
    if cycle_repetitions < 3:
        natural_score += 0.12
        opposing.append("no_three_cycle_loop")
    if cycle_coverage < 0.25:
        natural_score += 0.10
        opposing.append("no_dominant_repeated_span")
    if progression_ratio >= 0.45:
        opposing.append("repetition_has_contextual_progression")

    loop_score = min(1.0, max(0.0, loop_score))
    natural_score = min(1.0, max(0.0, natural_score))

    if cycle_repetitions >= 3 and cycle_coverage >= 0.30 and loop_score >= 0.55 or loop_score >= 0.68 and repeated_ngram_ratio >= 0.25:
        kind = RepetitionKind.DECODER_LOOP
    elif unigram_ratio >= 0.12 and natural_score >= 0.48 and loop_score < 0.55:
        kind = RepetitionKind.NATURAL_REPETITION
    elif loop_score >= 0.42 or unigram_ratio >= 0.20:
        kind = RepetitionKind.AMBIGUOUS
    else:
        kind = RepetitionKind.NONE

    return RepetitionAnalysis(
        detector_version=DETECTOR_VERSION,
        kind=kind,
        token_count=token_count,
        lexical_diversity=round(lexical_diversity, 6),
        unigram_repetition_ratio=round(unigram_ratio, 6),
        repeated_ngram_ratio=round(repeated_ngram_ratio, 6),
        repeated_span_ratio=round(cycle_coverage, 6),
        context_progression_ratio=round(progression_ratio, 6),
        max_cycle_repetitions=cycle_repetitions,
        cycle_token_count=cycle_size,
        repeated_cycle=cycle,
        decoder_loop_score=round(loop_score, 6),
        natural_repetition_score=round(natural_score, 6),
        supporting_signals=tuple(dict.fromkeys(supporting)),
        opposing_signals=tuple(dict.fromkeys(opposing)),
    )


def _repeated_ngram_ratio(tokens: list[str]) -> float:
    if len(tokens) < 4:
        return 0.0
    best = 0.0
    for size in range(2, min(7, len(tokens) // 2) + 1):
        ngrams = [tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)]
        counts = Counter(ngrams)
        repeated_tokens = sum((count - 1) * size for count in counts.values() if count > 1)
        best = max(best, min(1.0, repeated_tokens / len(tokens)))
    return best


def _strongest_contiguous_cycle(
    tokens: list[str],
) -> tuple[int, int, tuple[str, ...], float]:
    best_repetitions = 0
    best_size = 0
    best_cycle: tuple[str, ...] = ()
    best_coverage = 0.0
    for start in range(len(tokens)):
        remaining = len(tokens) - start
        for size in range(1, min(8, remaining // 3) + 1):
            cycle = tuple(tokens[start : start + size])
            repetitions = 1
            cursor = start + size
            while cursor + size <= len(tokens) and tuple(tokens[cursor : cursor + size]) == cycle:
                repetitions += 1
                cursor += size
            coverage = repetitions * size / len(tokens)
            if repetitions > best_repetitions or (
                repetitions == best_repetitions and coverage > best_coverage
            ):
                best_repetitions = repetitions
                best_size = size
                best_cycle = cycle
                best_coverage = coverage
    if best_repetitions < 2:
        return 0, 0, (), 0.0
    return best_repetitions, best_size, best_cycle, best_coverage


def _context_progression_ratio(tokens: list[str], counts: Counter[str]) -> float:
    repeated = {token for token, count in counts.items() if count > 1}
    if not repeated:
        return 0.0
    contexts: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    occurrences: Counter[str] = Counter()
    for index, token in enumerate(tokens):
        if token not in repeated:
            continue
        contexts[token].add(tuple(tokens[index + 1 : index + 4]))
        occurrences[token] += 1
    numerator = sum(max(0, len(contexts[token]) - 1) for token in repeated)
    denominator = sum(max(1, occurrences[token] - 1) for token in repeated)
    return min(1.0, numerator / denominator) if denominator else 0.0
