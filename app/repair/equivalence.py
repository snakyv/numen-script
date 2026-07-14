from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from enum import StrEnum
from typing import Any

from app.repair.repetition import tokenize_repair_text

COMPARATOR_VERSION = "repair-candidate-comparator-v2"


class CandidateEquivalence(StrEnum):
    EXACT = "exactly_equivalent"
    TEXT_EQUIVALENT = "text_equivalent"
    PUNCTUATION_ONLY = "punctuation_only"
    NUMERICAL_FORMAT_ONLY = "numerical_format_only"
    MINOR_NONMATERIAL = "minor_nonmaterial_change"
    MATERIAL = "materially_different"


@dataclass(frozen=True, slots=True)
class CandidateDifference:
    comparator_version: str
    equivalence: CandidateEquivalence
    material: bool
    token_similarity: float
    normalized_primary: str
    normalized_candidate: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["equivalence"] = self.equivalence.value
        return payload


_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
}


def classify_candidate_difference(primary_text: str, candidate_text: str) -> CandidateDifference:
    primary_exact = _collapse(primary_text)
    candidate_exact = _collapse(candidate_text)
    if primary_exact == candidate_exact:
        return _result(
            CandidateEquivalence.EXACT,
            False,
            1.0,
            primary_exact,
            candidate_exact,
            "Candidate text is byte-equivalent after whitespace normalization.",
        )

    primary_casefold = primary_exact.casefold()
    candidate_casefold = candidate_exact.casefold()
    if primary_casefold == candidate_casefold:
        return _result(
            CandidateEquivalence.TEXT_EQUIVALENT,
            False,
            1.0,
            primary_casefold,
            candidate_casefold,
            "Only letter case changed.",
        )

    primary_tokens = tokenize_repair_text(primary_text)
    candidate_tokens = tokenize_repair_text(candidate_text)
    similarity = SequenceMatcher(a=primary_tokens, b=candidate_tokens, autojunk=False).ratio()
    if primary_tokens == candidate_tokens:
        return _result(
            CandidateEquivalence.PUNCTUATION_ONLY,
            False,
            similarity,
            " ".join(primary_tokens),
            " ".join(candidate_tokens),
            "Only punctuation, spacing, or capitalization changed.",
        )

    primary_numeric = [_NUMBER_WORDS.get(token, token) for token in primary_tokens]
    candidate_numeric = [_NUMBER_WORDS.get(token, token) for token in candidate_tokens]
    if primary_numeric == candidate_numeric:
        return _result(
            CandidateEquivalence.NUMERICAL_FORMAT_ONLY,
            False,
            similarity,
            " ".join(primary_numeric),
            " ".join(candidate_numeric),
            "Only numerical surface formatting changed.",
        )

    length_delta = abs(len(primary_tokens) - len(candidate_tokens))
    if similarity >= 0.965 and length_delta <= 1:
        return _result(
            CandidateEquivalence.MINOR_NONMATERIAL,
            False,
            similarity,
            " ".join(primary_tokens),
            " ".join(candidate_tokens),
            "Token change is too small to prove an acoustic repair.",
        )

    return _result(
        CandidateEquivalence.MATERIAL,
        True,
        similarity,
        " ".join(primary_tokens),
        " ".join(candidate_tokens),
        "Candidate contains a material token-sequence change.",
    )


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _result(
    equivalence: CandidateEquivalence,
    material: bool,
    similarity: float,
    primary: str,
    candidate: str,
    explanation: str,
) -> CandidateDifference:
    return CandidateDifference(
        comparator_version=COMPARATOR_VERSION,
        equivalence=equivalence,
        material=material,
        token_similarity=round(float(similarity), 6),
        normalized_primary=primary,
        normalized_candidate=candidate,
        explanation=explanation,
    )
