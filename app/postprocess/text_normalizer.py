from __future__ import annotations

import re

_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = _SPACE_RE.sub(" ", text).strip()
    # Remove duplicated punctuation that often appears after ASR postprocessing.
    text = re.sub(r"([,.!?;:])\1+", r"\1", text)
    return text


def normalize_segments_text(segments):
    for segment in segments:
        segment.text = normalize_text(segment.text)
    return segments
