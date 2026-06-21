from __future__ import annotations

import json
import re
from pathlib import Path

from app.core.models import TranscriptSegment


class CorrectionDictionary:
    def __init__(self, replacements: dict[str, str] | None = None) -> None:
        self.replacements = replacements or {}

    @classmethod
    def from_json(cls, path: Path | None) -> "CorrectionDictionary":
        if path is None:
            return cls({})
        if not path.exists():
            raise FileNotFoundError(f"Файл correction dictionary не найден: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Correction dictionary должен быть JSON-объектом: {\"ошибка\": \"исправление\"}.")
        return cls({str(k): str(v) for k, v in data.items()})

    def apply(self, text: str) -> str:
        for wrong, right in self.replacements.items():
            pattern = re.compile(re.escape(wrong), flags=re.IGNORECASE)
            text = pattern.sub(right, text)
        return text

    def apply_to_segments(self, segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
        if not self.replacements:
            return segments
        for segment in segments:
            segment.text = self.apply(segment.text)
            for word in segment.words:
                word.word = self.apply(word.word)
        return segments


def load_vocabulary(paths: tuple[Path, ...]) -> list[str]:
    terms: list[str] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Файл vocabulary не найден: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            term = line.strip()
            if term and not term.startswith("#"):
                terms.append(term)
    return terms


def build_initial_prompt(base_prompt: str | None, vocabulary: list[str]) -> str | None:
    parts: list[str] = []
    if base_prompt:
        parts.append(base_prompt.strip())
    if vocabulary:
        sample = ", ".join(vocabulary[:200])
        parts.append(f"Используй правильное написание терминов и имён: {sample}.")
    return "\n".join(parts).strip() or None
