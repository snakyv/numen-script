from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.asr.base import ASREngine
from app.asr.failures import (
    InferenceResourceExhaustedError,
    ModelSourceUnavailableError,
    classify_asr_failure,
    classify_model_load_failure,
)
from app.asr.model_source import resolve_faster_whisper_model_source
from app.core.exceptions import ASRError
from app.core.models import ASRDecodeOptions, RuntimeSettings, TranscriptSegment, TranscriptWord
from app.ml.residency import ModelLease

AudioInput = Path | np.ndarray
_DEFAULT_MODEL_SAMPLE_RATE = 16000


class FasterWhisperEngine(ASREngine):
    def __init__(
        self,
        settings: RuntimeSettings,
        *,
        cpu_threads: int = 0,
        num_workers: int = 1,
        audio_sample_rate: int = _DEFAULT_MODEL_SAMPLE_RATE,
        logger: logging.Logger | None = None,
        model: Any | None = None,
        model_lease: ModelLease[Any] | None = None,
    ) -> None:
        self.settings = settings
        self.cpu_threads = cpu_threads
        self.num_workers = num_workers
        self.audio_sample_rate = audio_sample_rate
        self.logger = logger or logging.getLogger(__name__)
        self._model_lease = model_lease
        self.model = model if model is not None else self._load_model()
        try:
            self.pipeline = self._build_pipeline_if_needed()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Release every native reference before returning the residency lease."""

        self.pipeline = None
        self.model = None
        lease = self._model_lease
        self._model_lease = None
        if lease is not None:
            lease.release()

    def __enter__(self) -> FasterWhisperEngine:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def _load_model(self):
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise ASRError(
                "Не установлен faster-whisper. Выполните: pip install -r requirements.txt"
            ) from exc

        kwargs: dict[str, Any] = {}
        if self.cpu_threads > 0:
            kwargs["cpu_threads"] = self.cpu_threads
        if self.num_workers > 0:
            kwargs["num_workers"] = self.num_workers
        try:
            source = resolve_faster_whisper_model_source(self.settings.model_size)
        except ValueError as exc:
            raise ModelSourceUnavailableError(str(exc)) from exc

        try:
            if source.loader_revision is not None:
                kwargs["revision"] = source.loader_revision
            self.logger.info(
                "Загрузка модели %s (revision=%s)...",
                source.identifier,
                source.declared_revision or "default",
            )
            model = WhisperModel(
                source.identifier,
                device=self.settings.device,
                compute_type=self.settings.compute_type,
                **kwargs,
            )
            self.logger.info("Модель загружена.")
            return model
        except Exception as exc:
            raise classify_model_load_failure(exc) from exc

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

    def _transcribe_kwargs(self, decode_options: ASRDecodeOptions | None = None) -> dict[str, Any]:
        """Build faster-whisper kwargs for one isolated decode attempt."""

        language = None if self.settings.language == "auto" else self.settings.language
        kwargs: dict[str, Any] = {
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

        if decode_options is not None:
            if decode_options.language is not None:
                override_language = decode_options.language.strip().lower()
                kwargs["language"] = None if override_language in {"", "auto"} else override_language
            if decode_options.temperature is not None:
                kwargs["temperature"] = decode_options.temperature
            if decode_options.beam_size is not None:
                kwargs["beam_size"] = max(1, int(decode_options.beam_size))
            if decode_options.best_of is not None:
                kwargs["best_of"] = max(1, int(decode_options.best_of))
            if decode_options.patience is not None:
                kwargs["patience"] = max(0.0, float(decode_options.patience))
            if decode_options.condition_on_previous_text is not None:
                kwargs["condition_on_previous_text"] = bool(decode_options.condition_on_previous_text)
            if decode_options.initial_prompt is not None:
                kwargs["initial_prompt"] = decode_options.initial_prompt or None
            if decode_options.vad_filter is not None:
                kwargs["vad_filter"] = bool(decode_options.vad_filter)

        return kwargs

    def _model_audio(self, samples: np.ndarray) -> np.ndarray:
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        feature_extractor = getattr(self.model, "feature_extractor", None)
        model_rate = getattr(feature_extractor, "sampling_rate", _DEFAULT_MODEL_SAMPLE_RATE)
        if self.audio_sample_rate == model_rate or audio.size == 0:
            return audio

        # faster-whisper resamples files in decode_audio, but arrays bypass it.
        from av import AudioFrame, AudioResampler

        frame = AudioFrame.from_ndarray(audio.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = self.audio_sample_rate
        resampler = AudioResampler(format="flt", layout="mono", rate=model_rate)
        frames = resampler.resample(frame) + resampler.resample(None)
        if not frames:
            return np.empty(0, dtype=np.float32)
        return np.concatenate([output.to_ndarray().reshape(-1) for output in frames])

    def transcribe_chunk(
        self,
        chunk_input: AudioInput,
        *,
        chunk_start_seconds: float,
        drop_overlap_before: float,
        decode_options: ASRDecodeOptions | None = None,
    ) -> tuple[list[TranscriptSegment], str, float | None, dict[str, Any]]:
        """Transcribe a chunk from either a WAV path or an in-memory mono float32 array.

        The in-memory path is a key speed optimization for short VAD-aware jobs:
        the pipeline can decode prepared_audio.wav once, slice chunks by sample
        index, and avoid launching FFmpeg for every chunk. Timestamp alignment is
        still global because `_normalize_segments` receives chunk_start_seconds.
        """

        kwargs = self._transcribe_kwargs(decode_options)
        input_kind = "array" if isinstance(chunk_input, np.ndarray) else "path"
        started = time.perf_counter()

        try:
            if isinstance(chunk_input, np.ndarray):
                # BatchedInferencePipeline has version-dependent support for raw
                # arrays. WhisperModel.transcribe supports numpy arrays directly,
                # so arrays use the stable model path.
                # `slice_audio_array` normally returns a 1-D float32 view into the
                # full decoded buffer. Keep it zero-copy unless faster-whisper
                # genuinely needs dtype/contiguity repair.
                segments_iter, info = self.model.transcribe(self._model_audio(chunk_input), **kwargs)
            elif self.pipeline is not None:
                segments_iter, info = self.pipeline.transcribe(
                    str(chunk_input), batch_size=self.settings.batch_size, **kwargs
                )
            else:
                segments_iter, info = self.model.transcribe(str(chunk_input), **kwargs)

            raw_segments = list(segments_iter)
        except Exception as exc:
            classified = classify_asr_failure(exc)
            if classified is not None and classified.resource_fallback_eligible:
                raise InferenceResourceExhaustedError(
                    "CUDA memory was exhausted while decoding an audio chunk.",
                    resource_code=classified.error_code,
                ) from exc
            if classified is not None:
                raise classified from exc
            strategy = "primary" if decode_options is None else decode_options.strategy_name
            name = "in-memory-audio" if input_kind == "array" else Path(chunk_input).name
            raise ASRError(f"Ошибка распознавания чанка {name} ({strategy}): {exc}") from exc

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
            "input_kind": input_kind,
            "model_size": self.settings.model_size,
            "device": self.settings.device,
            "compute_type": self.settings.compute_type,
            "batch_size": self.settings.batch_size,
            "beam_size": int(kwargs.get("beam_size") or self.settings.beam_size),
            "best_of": int(kwargs.get("best_of") or self.settings.best_of),
            "temperature": kwargs.get("temperature"),
            "condition_on_previous_text": bool(kwargs.get("condition_on_previous_text")),
            "initial_prompt_chars": len(str(kwargs.get("initial_prompt") or "")),
            "strategy": "primary" if decode_options is None else decode_options.strategy_name,
            "vad_filter": bool(kwargs.get("vad_filter")),
            "decode_language": kwargs.get("language") or "auto",
            "language_detection_requested": kwargs.get("language") is None,
        }
        return normalized, detected_language, language_probability, stats

    def detect_language(
        self,
        audio_input: AudioInput,
    ) -> tuple[str | None, float | None, dict[str, Any]]:
        """Run Faster-Whisper's eager encoder-side language probe only.

        ``WhisperModel.transcribe`` resolves ``TranscriptionInfo`` before its
        segment generator is consumed. Closing that untouched generator avoids
        decoder work while using the public faster-whisper API.
        """

        options = ASRDecodeOptions(
            strategy_name="cpu_language_probe_v1",
            language="auto",
            temperature=0.0,
            beam_size=1,
            best_of=1,
            patience=1.0,
            condition_on_previous_text=False,
            initial_prompt="",
            vad_filter=False,
        )
        kwargs = self._transcribe_kwargs(options)
        kwargs["word_timestamps"] = False
        input_kind = "array" if isinstance(audio_input, np.ndarray) else "path"
        started = time.perf_counter()
        segments_iter = None
        try:
            if isinstance(audio_input, np.ndarray):
                segments_iter, info = self.model.transcribe(self._model_audio(audio_input), **kwargs)
            else:
                segments_iter, info = self.model.transcribe(str(audio_input), **kwargs)
        except Exception as exc:
            classified = classify_asr_failure(exc)
            if classified is not None:
                raise classified from exc
            raise ASRError(f"Language probe failed: {exc}") from exc
        finally:
            close_generator = getattr(segments_iter, "close", None)
            if callable(close_generator):
                close_generator()

        language = str(getattr(info, "language", "") or "").strip().lower() or None
        probability_value = getattr(info, "language_probability", None)
        probability = None if probability_value is None else float(probability_value)
        elapsed = time.perf_counter() - started
        return language, probability, {
            "strategy": options.strategy_name,
            "input_kind": input_kind,
            "inference_seconds": round(elapsed, 4),
            "detected_language": language,
            "language_probability": probability,
            "decoder_consumed": False,
        }

    def _normalize_segments(
        self,
        raw_segments: list[Any],
        chunk_start_seconds: float,
        drop_overlap_before: float,
    ) -> list[TranscriptSegment]:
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
