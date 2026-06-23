from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from app.asr.base import ASREngine
from app.core.exceptions import ASRError
from app.core.models import RuntimeSettings, TranscriptSegment, TranscriptWord


class FasterWhisperEngine(ASREngine):
    def __init__(self, settings: RuntimeSettings, *, cpu_threads: int = 0, num_workers: int = 1, logger: logging.Logger | None = None) -> None:
        self.settings = settings
        self.cpu_threads = cpu_threads
        self.num_workers = num_workers
        self.logger = logger or logging.getLogger(__name__)
        self.model = self._load_model()
        self.pipeline = self._build_pipeline_if_needed()

    def _load_model(self):
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise ASRError("Не установлен faster-whisper. Выполните: pip install -r requirements.txt") from exc

        kwargs: dict[str, Any] = {}
        if self.cpu_threads > 0:
            kwargs["cpu_threads"] = self.cpu_threads
        if self.num_workers > 0:
            kwargs["num_workers"] = self.num_workers
        try:
            self.logger.info("Загрузка модели %s...", self.settings.model_size)
            model = WhisperModel(
                self.settings.model_size,
                device=self.settings.device,
                compute_type=self.settings.compute_type,
                **kwargs,
            )
            self.logger.info("Модель загружена.")
            return model
        except Exception as exc:
            raise ASRError(
                "Не удалось загрузить faster-whisper модель. Проверьте интернет при первом запуске, CUDA/cuDNN для GPU или используйте --device cpu."
            ) from exc

    def _build_pipeline_if_needed(self):
        if self.settings.engine != "batched":
            return None
        try:
            from faster_whisper import BatchedInferencePipeline

            self.logger.info("Используется BatchedInferencePipeline, batch_size=%s", self.settings.batch_size)
            return BatchedInferencePipeline(model=self.model)
        except Exception:
            self.logger.warning("BatchedInferencePipeline недоступен. Переключаюсь на standard engine.")
            return None

    def _transcribe_kwargs(self) -> dict[str, Any]:
        language = None if self.settings.language == "auto" else self.settings.language
        return {
            "language": language,
            "task": "transcribe",
            "beam_size": self.settings.beam_size,
            "best_of": self.settings.best_of,
            "patience": self.settings.patience,
            "temperature": self.settings.temperature,
            "word_timestamps": self.settings.word_timestamps,
            "condition_on_previous_text": self.settings.condition_on_previous_text,
            "initial_prompt": self.settings.initial_prompt,
            "vad_filter": self.settings.vad_filter,
            "vad_parameters": {
                "threshold": self.settings.vad_threshold,
                "min_speech_duration_ms": self.settings.vad_min_speech_duration_ms,
                "max_speech_duration_s": self.settings.vad_max_speech_duration_s,
                "min_silence_duration_ms": self.settings.vad_min_silence_duration_ms,
                "speech_pad_ms": self.settings.vad_speech_pad_ms,
            },
        }

    def transcribe_chunk(
        self,
        chunk_file: Path,
        *,
        chunk_start_seconds: float,
        drop_overlap_before: float,
    ) -> tuple[list[TranscriptSegment], str, float | None, dict[str, Any]]:
        kwargs = self._transcribe_kwargs()
        started = time.perf_counter()

        try:
            if self.pipeline is not None:
                segments_iter, info = self.pipeline.transcribe(
                    str(chunk_file), batch_size=self.settings.batch_size, **kwargs
                )
            else:
                segments_iter, info = self.model.transcribe(str(chunk_file), **kwargs)

            raw_segments = list(segments_iter)
        except Exception as exc:
            raise ASRError(f"Ошибка распознавания чанка {chunk_file.name}: {exc}") from exc

        inference_seconds = time.perf_counter() - started
        detected_language = getattr(info, "language", None) or self.settings.language
        language_probability = getattr(info, "language_probability", None)
        normalized = self._normalize_segments(raw_segments, chunk_start_seconds, drop_overlap_before)
        local_end = max((float(getattr(segment, "end", 0.0) or 0.0) for segment in raw_segments), default=0.0)

        stats = {
            "raw_segment_count": len(raw_segments),
            "inference_seconds": round(inference_seconds, 4),
            "raw_audio_covered_seconds": round(local_end, 4),
            "engine": self.settings.engine,
            "model_size": self.settings.model_size,
            "device": self.settings.device,
            "compute_type": self.settings.compute_type,
            "batch_size": self.settings.batch_size,
        }
        return normalized, detected_language, language_probability, stats

    def _normalize_segments(self, raw_segments: list[Any], chunk_start_seconds: float, drop_overlap_before: float) -> list[TranscriptSegment]:
        normalized: list[TranscriptSegment] = []
        local_min_start = drop_overlap_before
        for raw in raw_segments:
            start = float(getattr(raw, "start", 0.0) or 0.0)
            end = float(getattr(raw, "end", 0.0) or 0.0)
            if end <= local_min_start:
                continue
            global_start = chunk_start_seconds + max(start, local_min_start)
            global_end = chunk_start_seconds + end
            words: list[TranscriptWord] = []
            for word in getattr(raw, "words", None) or []:
                w_start = float(getattr(word, "start", 0.0) or 0.0)
                w_end = float(getattr(word, "end", 0.0) or 0.0)
                if w_end <= local_min_start:
                    continue
                words.append(
                    TranscriptWord(
                        start=chunk_start_seconds + max(w_start, local_min_start),
                        end=chunk_start_seconds + w_end,
                        word=str(getattr(word, "word", "")),
                        probability=getattr(word, "probability", None),
                    )
                )
            normalized.append(
                TranscriptSegment(
                    id=0,
                    start=global_start,
                    end=global_end,
                    text=str(getattr(raw, "text", "")).strip(),
                    avg_logprob=getattr(raw, "avg_logprob", None),
                    no_speech_prob=getattr(raw, "no_speech_prob", None),
                    compression_ratio=getattr(raw, "compression_ratio", None),
                    words=words,
                )
            )
        return normalized
