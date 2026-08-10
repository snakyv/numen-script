from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from typing import Any

from app.postprocess.quality_checker import expected_scripts_for_language


@dataclass(frozen=True, slots=True)
class LanguageObservation:
    language: str
    probability: float | None
    chunk_index: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LanguagePolicySnapshot:
    expected_language: str | None
    expected_scripts: tuple[str, ...] = ()
    source: str = "unknown"
    observations: list[dict[str, Any]] = field(default_factory=list)
    distribution: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_language": self.expected_language,
            "expected_scripts": list(self.expected_scripts),
            "source": self.source,
            "observations": list(self.observations),
            "distribution": dict(self.distribution),
        }


class SlidingLanguageWindow:
    """Short-memory language policy for multilingual transcripts.

    Whisper language IDs on tiny chunks are noisy. The previous implementation
    effectively treated the first confident language as a file-level invariant,
    which made code-switching look like hallucination. This controller keeps a
    bounded deque of only high-confidence, clean chunk-level observations and
    derives the expected language from the majority of the recent window.

    The window deliberately updates only from accepted chunks. Failed/review-only
    chunks are precisely the cases under evaluation, so feeding them back into the
    policy would make the detector self-confirming and unstable.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_size: int = 5,
        min_probability: float = 0.72,
    ) -> None:
        self.enabled = bool(enabled)
        self.max_size = max(1, int(max_size))
        self.min_probability = max(0.0, min(1.0, float(min_probability)))
        self._items: deque[LanguageObservation] = deque(maxlen=self.max_size)

    def observe(
        self,
        *,
        language: str | None,
        probability: float | None,
        chunk_index: int,
        accepted: bool,
    ) -> None:
        if not self.enabled or not accepted:
            return
        normalized = (language or "").strip().lower()
        if not normalized or normalized == "auto":
            return
        if probability is not None and float(probability) < self.min_probability:
            return
        if not expected_scripts_for_language(normalized):
            return
        self._items.append(
            LanguageObservation(
                language=normalized,
                probability=None if probability is None else float(probability),
                chunk_index=int(chunk_index),
            )
        )

    def snapshot(
        self,
        *,
        explicit_language: str | None,
        previous_language: str | None = None,
    ) -> LanguagePolicySnapshot:
        explicit = (explicit_language or "").strip().lower()
        if explicit and explicit != "auto":
            return LanguagePolicySnapshot(
                expected_language=explicit,
                expected_scripts=expected_scripts_for_language(explicit),
                source="explicit_runtime_language",
                observations=[item.to_dict() for item in self._items],
                distribution=self._distribution(),
            )

        if self.enabled and self._items:
            counts = Counter(item.language for item in self._items)
            # Deterministic tie-break: choose the language that appeared most
            # recently among the tied top languages. This is important near
            # language boundaries where the window is transitioning.
            max_count = max(counts.values())
            tied = {language for language, count in counts.items() if count == max_count}
            for item in reversed(self._items):
                if item.language in tied:
                    language = item.language
                    break
            else:
                language = self._items[-1].language
            return LanguagePolicySnapshot(
                expected_language=language,
                expected_scripts=expected_scripts_for_language(language),
                source="sliding_window",
                observations=[item.to_dict() for item in self._items],
                distribution=dict(counts),
            )

        previous = (previous_language or "").strip().lower()
        if previous and previous != "auto":
            return LanguagePolicySnapshot(
                expected_language=previous,
                expected_scripts=expected_scripts_for_language(previous),
                source="previous_clean_language",
                observations=[item.to_dict() for item in self._items],
                distribution=self._distribution(),
            )

        return LanguagePolicySnapshot(
            expected_language=None,
            expected_scripts=(),
            source="unknown",
            observations=[item.to_dict() for item in self._items],
            distribution=self._distribution(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_size": self.max_size,
            "min_probability": self.min_probability,
            "observations": [item.to_dict() for item in self._items],
            "distribution": self._distribution(),
        }

    def clear(self) -> None:
        """Forget previous observations after an accepted language re-probe."""

        self._items.clear()

    def _distribution(self) -> dict[str, int]:
        return dict(Counter(item.language for item in self._items))
