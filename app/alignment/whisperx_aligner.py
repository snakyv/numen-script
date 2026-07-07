from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.exceptions import OptionalFeatureError
from app.core.models import TranscriptSegment, TranscriptWord
from app.core.resource_manager import heavy_allocation_guard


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


class WhisperXAligner:
    """Optional WhisperX forced-alignment adapter.

    The adapter is deliberately fail-safe: if whisperx is missing or its API has
    changed, the transcription remains valid and the alignment report records the
    failure. Segment-level timing remains owned by Faster-Whisper; this stage only
    enriches `TranscriptSegment.words` when reliable word timings are returned.
    """

    _model_cache: dict[tuple[str, str], tuple[Any, Any]] = {}
    _lock = threading.RLock()

    def __init__(self, device: str = "cpu", logger: logging.Logger | None = None) -> None:
        self.device = "cuda" if device == "cuda" else "cpu"
        self.logger = logger or logging.getLogger(__name__)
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
            model, metadata = self._get_alignment_model(normalized_language)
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

            with heavy_allocation_guard(self.logger, reason="run whisperx alignment"):
                aligned_payload = self._whisperx.align(
                    whisperx_segments,
                    model,
                    metadata,
                    str(audio_path),
                    self.device,
                    return_char_alignments=False,
                )

            updated = self._merge_words(segments, aligned_payload)
            aligned_words = sum(len(segment.words) for segment in updated)
            report.status = "done"
            report.aligned_segments = sum(1 for segment in updated if segment.words)
            report.aligned_words = aligned_words
            report.processing_seconds = time.perf_counter() - started
            report.metadata = {
                "input_segments": len(segments),
                "device": self.device,
            }
            return updated, report
        except Exception as exc:
            report.status = "failed"
            report.error = str(exc)
            report.processing_seconds = time.perf_counter() - started
            return segments, report

    def _get_alignment_model(self, language: str) -> tuple[Any, Any]:
        key = (language, self.device)
        with self._lock:
            cached = self._model_cache.get(key)
            if cached is not None:
                return cached

        with heavy_allocation_guard(self.logger, reason="load whisperx alignment model"):
            model, metadata = self._whisperx.load_align_model(
                language_code=language,
                device=self.device,
            )

        with self._lock:
            self._model_cache[key] = (model, metadata)
        return model, metadata

    @staticmethod
    def _merge_words(segments: list[TranscriptSegment], aligned_payload: Any) -> list[TranscriptSegment]:
        raw_segments = []
        if isinstance(aligned_payload, dict):
            raw_segments = list(aligned_payload.get("segments") or [])
        elif isinstance(aligned_payload, list):
            raw_segments = aligned_payload

        if not raw_segments:
            return segments

        updated: list[TranscriptSegment] = []
        for index, segment in enumerate(segments):
            raw = raw_segments[index] if index < len(raw_segments) and isinstance(raw_segments[index], dict) else {}
            words: list[TranscriptWord] = []
            for item in raw.get("words") or []:
                if not isinstance(item, dict):
                    continue
                word = str(item.get("word") or item.get("text") or "").strip()
                if not word:
                    continue
                try:
                    start = float(item["start"])
                    end = float(item["end"])
                except Exception:
                    continue
                if end <= start:
                    continue
                words.append(
                    TranscriptWord(
                        start=start,
                        end=end,
                        word=word,
                        probability=None if item.get("score") is None else float(item.get("score")),
                    )
                )
            if words:
                segment.words = words
            updated.append(segment)
        return updated
