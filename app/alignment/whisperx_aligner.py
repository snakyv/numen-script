from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.exceptions import OptionalFeatureError
from app.core.models import TranscriptSegment, TranscriptWord
from app.core.resource_contract import ResourceUnavailableError
from app.core.resource_manager import heavy_allocation_guard
from app.ml.residency import (
    WHISPERX_ALIGNMENT_ESTIMATED_MB,
    ModelAdmissionError,
    ModelResidencyManager,
    ModelSpec,
    get_global_model_residency,
)
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError


@dataclass(slots=True)
class WhisperXAlignmentReport:
    enabled: bool
    status: str = "skipped"
    language: str | None = None
    aligned_segments: int = 0
    aligned_words: int = 0
    processing_seconds: float = 0.0
    error: str | None = None
    backend: str = "whisperx"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "status": self.status,
            "language": self.language,
            "aligned_segments": self.aligned_segments,
            "aligned_words": self.aligned_words,
            "processing_seconds": round(self.processing_seconds, 4),
            "error": self.error,
            "backend": self.backend,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class _AlignedWord:
    """Normalized WhisperX word item with absolute timestamps."""

    start: float
    end: float
    word: str
    probability: float | None = None

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) / 2.0


@dataclass(slots=True)
class _WordAssignmentStats:
    """Diagnostics for the WhisperX -> TranscriptSegment merge step."""

    raw_words: int = 0
    assigned_words: int = 0
    orphan_words: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "raw_words": self.raw_words,
            "assigned_words": self.assigned_words,
            "orphan_words": self.orphan_words,
        }


class WhisperXAligner:
    """Optional WhisperX forced-alignment adapter.

    The adapter is deliberately fail-safe: if whisperx is missing or its API has
    changed, the transcription remains valid and the alignment report records the
    failure. Segment-level timing remains owned by Faster-Whisper; this stage only
    enriches `TranscriptSegment.words` when reliable word timings are returned.

    Important implementation detail:
    WhisperX may split or merge its returned aligned segments differently from
    our final `TranscriptSegment` list. Therefore word timings must never be
    merged back by list index. We flatten all WhisperX words and re-assign every
    word to the original segment whose time interval contains the word midpoint.
    Border cases are resolved by maximum time-overlap and finally by a small
    nearest-segment tolerance.
    """

    # WhisperX word timings can sit a few milliseconds outside the source
    # segment because of frame rounding. Keep this small so words are not moved
    # into unrelated neighboring segments.
    _MIDPOINT_TOLERANCE_SECONDS = 0.08

    # Fallback tolerance for words that do not overlap any segment after
    # sentence-splitting/refinement. This catches boundary jitter, but not large
    # timing shifts.
    _NEAREST_SEGMENT_TOLERANCE_SECONDS = 0.35

    def __init__(
        self,
        device: str = "cpu",
        logger: logging.Logger | None = None,
        *,
        residency_manager: ModelResidencyManager | None = None,
        estimated_vram_mb: int = WHISPERX_ALIGNMENT_ESTIMATED_MB,
        allocation_check: Callable[[], None] | None = None,
        strict_resource_admission: bool = False,
    ) -> None:
        self.device = "cuda" if str(device).startswith("cuda") else "cpu"
        self.logger = logger or logging.getLogger(__name__)
        self._residency = residency_manager or get_global_model_residency()
        self._estimated_vram_mb = max(0, int(estimated_vram_mb))
        self._allocation_check = allocation_check
        self._strict_resource_admission = strict_resource_admission
        try:
            import whisperx  # type: ignore
        except Exception as exc:
            raise OptionalFeatureError("Не установлен whisperx. Выполните: pip install whisperx") from exc
        self._whisperx = whisperx

    def align(
        self,
        audio_path: Path,
        segments: list[TranscriptSegment],
        language: str,
    ) -> tuple[list[TranscriptSegment], WhisperXAlignmentReport]:
        started = time.perf_counter()
        report = WhisperXAlignmentReport(enabled=True, status="running", language=language)

        normalized_language = (language or "").strip().lower()
        if not normalized_language or normalized_language == "auto":
            report.status = "skipped"
            report.error = "language_unknown"
            report.processing_seconds = time.perf_counter() - started
            return segments, report

        if not segments:
            report.status = "skipped"
            report.error = "no_segments"
            report.processing_seconds = time.perf_counter() - started
            return segments, report

        try:
            whisperx_segments = [
                {
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "text": segment.text,
                }
                for segment in segments
                if segment.text and segment.text.strip() and segment.end > segment.start
            ]
            if not whisperx_segments:
                report.status = "skipped"
                report.error = "no_text_segments"
                report.processing_seconds = time.perf_counter() - started
                return segments, report

            spec = ModelSpec(
                backend="whisperx-alignment",
                identity=(normalized_language, self.device),
                device=self.device,
                estimated_mb=self._estimated_vram_mb,
                public_identity={
                    "language": normalized_language,
                    "device": self.device,
                },
            )
            lease = self._residency.acquire(
                spec,
                loader=lambda: self._load_alignment_model(normalized_language),
            )
            try:
                model, metadata = lease.value
                if self._allocation_check is not None:
                    self._allocation_check()
                with heavy_allocation_guard(self.logger, reason="run whisperx alignment"):
                    aligned_payload = self._whisperx.align(
                        whisperx_segments,
                        model,
                        metadata,
                        str(audio_path),
                        self.device,
                        return_char_alignments=False,
                    )
            finally:
                lease.release()

            updated, assignment_stats = self._merge_words(segments, aligned_payload)
            aligned_words = sum(len(segment.words) for segment in updated)

            report.status = "done"
            report.aligned_segments = sum(1 for segment in updated if segment.words)
            report.aligned_words = aligned_words
            report.processing_seconds = time.perf_counter() - started
            report.metadata = {
                "input_segments": len(segments),
                "device": self.device,
                "assignment_strategy": "word_midpoint_then_overlap",
                **assignment_stats.to_dict(),
            }
            return updated, report
        except (
            ResourceUnavailableError,
            PipelineCancelledError,
            PipelineOwnershipLostError,
        ):
            raise
        except Exception as exc:
            if isinstance(exc, ModelAdmissionError) and self._strict_resource_admission:
                raise
            report.status = "failed"
            report.error = str(exc)
            report.processing_seconds = time.perf_counter() - started
            return segments, report

    def _load_alignment_model(self, language: str) -> tuple[Any, Any]:
        with heavy_allocation_guard(self.logger, reason="load whisperx alignment model"):
            return self._whisperx.load_align_model(
                language_code=language,
                device=self.device,
            )

    @classmethod
    def _merge_words(
        cls,
        segments: list[TranscriptSegment],
        aligned_payload: Any,
    ) -> tuple[list[TranscriptSegment], _WordAssignmentStats]:
        """Merge WhisperX word timings back into project segments by time.

        Older implementation assumed `aligned_payload["segments"][i]` matched
        `segments[i]`. That is unsafe because WhisperX can split a long segment
        into smaller aligned fragments. The production-safe invariant is time:
        each aligned word is assigned to the segment containing its midpoint.

        This keeps segment text, quality flags, speaker labels and segment IDs
        untouched while replacing only `segment.words`.
        """

        stats = _WordAssignmentStats()
        if not segments:
            return segments, stats

        aligned_words = cls._extract_aligned_words(aligned_payload)
        stats.raw_words = len(aligned_words)
        if not aligned_words:
            for segment in segments:
                segment.words = []
            return segments, stats

        segment_words: list[list[TranscriptWord]] = [[] for _ in segments]

        for aligned_word in aligned_words:
            segment_index = cls._find_segment_index_for_word(segments, aligned_word)
            if segment_index is None:
                stats.orphan_words += 1
                continue

            segment_words[segment_index].append(
                TranscriptWord(
                    start=aligned_word.start,
                    end=aligned_word.end,
                    word=aligned_word.word,
                    probability=aligned_word.probability,
                )
            )
            stats.assigned_words += 1

        for segment, words in zip(segments, segment_words, strict=True):
            segment.words = sorted(words, key=lambda item: (item.start, item.end, item.word))

        return segments, stats

    @classmethod
    def _extract_aligned_words(cls, aligned_payload: Any) -> list[_AlignedWord]:
        """Return a flat, de-duplicated word list from any supported WhisperX payload.

        WhisperX commonly returns both:
        - `segments[*].words`
        - `word_segments`

        `word_segments` is already global, so it is preferred when present.
        Some versions only return segment-local `words`, so we support both.
        """

        raw_items: list[Any] = []

        if isinstance(aligned_payload, dict):
            word_segments = aligned_payload.get("word_segments")
            if isinstance(word_segments, list) and word_segments:
                raw_items = word_segments
            else:
                raw_items = cls._collect_words_from_raw_segments(aligned_payload.get("segments"))
        elif isinstance(aligned_payload, list):
            raw_items = cls._collect_words_from_raw_segments(aligned_payload)

        words: list[_AlignedWord] = []
        seen: set[tuple[int, int, str]] = set()

        for item in raw_items:
            parsed = cls._parse_word_item(item)
            if parsed is None:
                continue

            # Float timestamps can contain tiny binary differences. Millisecond
            # rounding is enough for duplicate suppression without changing the
            # actual stored timestamps.
            key = (round(parsed.start * 1000), round(parsed.end * 1000), parsed.word)
            if key in seen:
                continue
            seen.add(key)
            words.append(parsed)

        return sorted(words, key=lambda item: (item.start, item.end, item.word))

    @staticmethod
    def _collect_words_from_raw_segments(raw_segments: Any) -> list[Any]:
        if not isinstance(raw_segments, list):
            return []

        items: list[Any] = []
        for raw_segment in raw_segments:
            if not isinstance(raw_segment, dict):
                continue
            raw_words = raw_segment.get("words")
            if isinstance(raw_words, list):
                items.extend(raw_words)
        return items

    @staticmethod
    def _parse_word_item(item: Any) -> _AlignedWord | None:
        if not isinstance(item, dict):
            return None

        word = str(item.get("word") or item.get("text") or "").strip()
        if not word:
            return None

        try:
            start = float(item["start"])
            end = float(item["end"])
        except Exception:
            return None

        if end <= start:
            return None

        raw_probability = item.get("score")
        if raw_probability is None:
            raw_probability = item.get("probability")

        probability: float | None
        try:
            probability = None if raw_probability is None else float(raw_probability)
        except Exception:
            probability = None

        return _AlignedWord(
            start=start,
            end=end,
            word=word,
            probability=probability,
        )

    @classmethod
    def _find_segment_index_for_word(
        cls,
        segments: list[TranscriptSegment],
        word: _AlignedWord,
    ) -> int | None:
        """Find the best owning segment for one aligned word.

        Primary rule:
        - assign by word midpoint inside segment interval.

        Fallback rules:
        - if midpoint is marginally outside because of frame rounding, allow a
          small tolerance;
        - if multiple segments overlap, choose maximum time-overlap;
        - if there is no overlap, choose the nearest segment only when the word is
          very close to the boundary.
        """

        midpoint = word.midpoint
        candidates: list[tuple[float, float, int]] = []

        for index, segment in enumerate(segments):
            if segment.end <= segment.start:
                continue

            segment_start = float(segment.start)
            segment_end = float(segment.end)
            overlap = max(0.0, min(word.end, segment_end) - max(word.start, segment_start))

            midpoint_inside = segment_start <= midpoint <= segment_end
            midpoint_near = (
                segment_start - cls._MIDPOINT_TOLERANCE_SECONDS
                <= midpoint
                <= segment_end + cls._MIDPOINT_TOLERANCE_SECONDS
            )

            if midpoint_inside or midpoint_near or overlap > 0:
                # Higher overlap is better. If overlap ties, prefer the segment
                # whose center is closer to the word midpoint.
                segment_center = (segment_start + segment_end) / 2.0
                center_distance = abs(midpoint - segment_center)
                candidates.append((overlap, -center_distance, index))

        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][2]

        nearest_index: int | None = None
        nearest_distance = float("inf")

        for index, segment in enumerate(segments):
            if segment.end <= segment.start:
                continue

            if word.end < segment.start:
                distance = segment.start - word.end
            elif word.start > segment.end:
                distance = word.start - segment.end
            else:
                distance = 0.0

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_index = index

        if nearest_index is not None and nearest_distance <= cls._NEAREST_SEGMENT_TOLERANCE_SECONDS:
            return nearest_index

        return None
