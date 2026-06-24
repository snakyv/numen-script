from __future__ import annotations

import re
from collections.abc import Iterable

from app.core.models import TranscriptSegment

_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:%])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([([{«„])\s+")
_SPACE_BEFORE_CLOSE_RE = re.compile(r"\s+([)\]}»“])")
_DUPLICATED_PUNCT_RE = re.compile(r"([,.!?;:])\1+")
_DASH_SPACING_RE = re.compile(r"\s*[-–—]\s*")


def normalize_text(text: str) -> str:
    """Normalize ASR text without changing its meaning.

    The function is intentionally conservative: it fixes whitespace and common
    punctuation artifacts but does not invent punctuation or aggressively
    capitalize text. This makes it safe before and after semantic segmentation.
    """

    if not text:
        return ""

    text = text.replace("\u00a0", " ")
    text = text.replace("\ufeff", "")
    text = _SPACE_RE.sub(" ", text).strip()
    text = _DASH_SPACING_RE.sub(" — ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN_RE.sub(r"\1", text)
    text = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", text)
    text = _DUPLICATED_PUNCT_RE.sub(r"\1", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def normalize_segments_text(segments: Iterable[TranscriptSegment]) -> list[TranscriptSegment]:
    """Normalize segment text and drop empty segments."""

    normalized: list[TranscriptSegment] = []
    for segment in segments:
        segment.text = normalize_text(segment.text)
        if segment.text:
            normalized.append(segment)
    return normalized
