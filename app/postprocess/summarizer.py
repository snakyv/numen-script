from __future__ import annotations

import re
from collections import Counter
from typing import Any

from app.core.models import TranscriptSegment

_STOPWORDS = {
    "и",
    "в",
    "во",
    "на",
    "не",
    "что",
    "это",
    "как",
    "к",
    "по",
    "за",
    "с",
    "со",
    "а",
    "но",
    "или",
    "для",
    "the",
    "and",
    "or",
    "to",
    "of",
    "in",
    "is",
    "it",
    "that",
    "this",
    "a",
    "an",
    "for",
    "on",
    "with",
    "я",
    "мы",
    "вы",
    "он",
    "она",
    "они",
    "меня",
    "тебя",
    "его",
    "ее",
    "их",
    "у",
    "от",
}


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 10]


def extract_keywords(text: str, limit: int = 15) -> list[str]:
    words = re.findall(r"[A-Za-zА-Яа-яЁёІіЇїЄєҐґ0-9_-]{3,}", text.lower())
    words = [w for w in words if w not in _STOPWORDS]
    return [word for word, _ in Counter(words).most_common(limit)]


def build_summary(
    segments: list[TranscriptSegment],
    *,
    need_chapters: bool,
    need_actions: bool,
    need_keywords: bool,
) -> dict[str, Any]:
    full_text = " ".join(s.text.strip() for s in segments if s.text.strip())
    sentences = _sentences(full_text)
    summary_sentences = sentences[:5]
    payload: dict[str, Any] = {"short_summary": " ".join(summary_sentences)}
    if need_keywords:
        payload["keywords"] = extract_keywords(full_text)
    if need_actions:
        action_patterns = re.compile(
            r"\b(надо|нужно|должны|следует|требуется|важно|todo|task|need to|should)\b", re.I
        )
        payload["action_items"] = [s for s in sentences if action_patterns.search(s)][:20]
    if need_chapters:
        chapters: list[dict[str, Any]] = []
        if segments:
            window = max(1, len(segments) // 6)
            for i in range(0, len(segments), window):
                group = segments[i : i + window]
                text = " ".join(s.text for s in group)
                title_words = extract_keywords(text, limit=4)
                chapters.append(
                    {
                        "start": group[0].start,
                        "end": group[-1].end,
                        "title": " / ".join(title_words) if title_words else f"Chapter {len(chapters)+1}",
                    }
                )
        payload["chapters"] = chapters
    return payload
