from __future__ import annotations

import logging
import re
from collections import deque
from pathlib import Path
from typing import Callable

from app.core.config import AppConfig
from app.core.models import (
    ASRAttemptResult,
    ASRChunkResult,
    ASRDecodeOptions,
    ChunkQualityAudioFeatures,
    QualityDecision,
    QualityDecisionStatus,
    RuntimeSettings,
    TranscriptSegment,
)
from app.postprocess.quality_checker import evaluate_chunk_quality, segment_risk_score
from app.postprocess.text_normalizer import normalize_text


class ASROrchestrator:
    """VAD-aware ASR controller with chunk-level anti-hallucination gates.

    Responsibilities:
    - pass per-attempt decode overrides to the Faster-Whisper engine;
    - score each chunk immediately after decoding;
    - retry only suspicious chunks with safer decoding options;
    - protect the rolling prompt from poisoned/hallucinated context;
    - keep all timestamps in original global coordinates.

    The orchestrator never edits timestamps. All timestamp alignment is delegated
    to FasterWhisperEngine._normalize_segments(), which receives the original
    chunk_start_seconds and drop_overlap_before values for every attempt.
    """

    def __init__(
        self,
        *,
        engine,
        runtime: RuntimeSettings,
        config: AppConfig,
        logger: logging.Logger,
        base_initial_prompt: str | None = None,
        event_callback: Callable[[str, str], None] | None = None,
        max_context_chars: int = 900,
        max_context_segments: int = 8,
    ) -> None:
        self.engine = engine
        self.runtime = runtime
        self.config = config
        self.logger = logger
        self.base_initial_prompt = normalize_text(base_initial_prompt or "") or None
        self.event_callback = event_callback
        self.max_context_chars = max_context_chars
        self.clean_context: deque[str] = deque(maxlen=max_context_segments)
        self.previous_clean_language: str | None = None

    def transcribe_chunk(
        self,
        chunk_file: Path,
        *,
        chunk_start_seconds: float,
        chunk_duration: float,
        drop_overlap_before: float,
        speech_window_count: int,
        speech_duration: float,
        chunk_index: int,
        total_chunks: int,
        source: str = "unknown",
    ) -> ASRChunkResult:
        expected_language = None if self.runtime.language == "auto" else self.runtime.language
        strategies = self._build_attempt_strategies()
        attempts: list[ASRAttemptResult] = []
        best_attempt: ASRAttemptResult | None = None

        for attempt_index, options in enumerate(strategies, start=1):
            if attempt_index > 1:
                self._emit(
                    "retry",
                    f"ASR retry {attempt_index - 1}/{len(strategies) - 1} for chunk {chunk_index + 1}/{total_chunks}: {options.strategy_name}.",
                )

            segments, detected_language, language_probability, stats = self.engine.transcribe_chunk(
                chunk_file,
                chunk_start_seconds=chunk_start_seconds,
                drop_overlap_before=drop_overlap_before,
                decode_options=options,
            )
            features = ChunkQualityAudioFeatures(
                chunk_index=chunk_index,
                total_chunks=total_chunks,
                chunk_start=chunk_start_seconds,
                chunk_duration=chunk_duration,
                speech_window_count=speech_window_count,
                speech_duration=speech_duration,
                expected_language=expected_language,
                previous_language=self.previous_clean_language,
                detected_language=detected_language,
                language_probability=language_probability,
                source=source,
            )
            decision = evaluate_chunk_quality(segments, features)
            self._apply_gate_flags(segments, decision, options.strategy_name)

            stats = {
                **stats,
                "orchestrator_strategy": options.strategy_name,
                "orchestrator_attempt": attempt_index,
                "quality_gate": decision.to_dict(),
            }
            attempt = ASRAttemptResult(
                attempt_index=attempt_index,
                strategy_name=options.strategy_name,
                segments=segments,
                decision=decision,
                detected_language=detected_language,
                language_probability=language_probability,
                stats=stats,
            )
            attempts.append(attempt)

            if best_attempt is None or self._attempt_rank(attempt) < self._attempt_rank(best_attempt):
                best_attempt = attempt

            if decision.status == QualityDecisionStatus.PASS:
                best_attempt = attempt
                break

            if decision.status == QualityDecisionStatus.SILENCE_DROP:
                # A high-confidence silence hallucination should not be retried
                # indefinitely. Keeping it out of context is more important.
                break

        assert best_attempt is not None
        final_attempt = best_attempt
        final_decision = final_attempt.decision
        dropped_as_silence = final_decision.status == QualityDecisionStatus.SILENCE_DROP
        final_segments = [] if dropped_as_silence else list(final_attempt.segments)

        if final_decision.status != QualityDecisionStatus.PASS and final_segments:
            for segment in final_segments:
                segment.quality_flags = sorted(set(segment.quality_flags + ["orchestrator_danger"]))

        if dropped_as_silence:
            self._emit(
                "silence_drop",
                f"Dropped probable silence hallucination in chunk {chunk_index + 1}/{total_chunks}.",
            )
        elif final_decision.is_clean:
            self._accept_clean_context(final_segments, final_attempt.detected_language)
        else:
            # Context poisoning protection: do not feed uncertain text into the
            # next chunk prompt. This prevents one hallucinated chunk from
            # contaminating the rest of the file.
            self._emit(
                "context_guard",
                f"Skipped prompt context update after chunk {chunk_index + 1}/{total_chunks}; gate={final_decision.status}, score={final_decision.score}.",
            )

        combined_stats = {
            **final_attempt.stats,
            "orchestrator": {
                "selected_strategy": final_attempt.strategy_name,
                "selected_attempt": final_attempt.attempt_index,
                "attempt_count": len(attempts),
                "dropped_as_silence": dropped_as_silence,
                "final_decision": final_decision.to_dict(),
                "attempts": [
                    {
                        "attempt_index": attempt.attempt_index,
                        "strategy_name": attempt.strategy_name,
                        "segment_count": len(attempt.segments),
                        "decision": attempt.decision.to_dict(),
                        "stats": attempt.stats,
                    }
                    for attempt in attempts
                ],
            },
        }

        return ASRChunkResult(
            segments=final_segments,
            detected_language=final_attempt.detected_language,
            language_probability=final_attempt.language_probability,
            stats=combined_stats,
            decision=final_decision,
            attempts=attempts,
            dropped_as_silence=dropped_as_silence,
        )

    def _build_attempt_strategies(self) -> list[ASRDecodeOptions]:
        prompt = self._build_prompt(include_context=True)
        base_beam = max(1, int(self.runtime.beam_size))
        retry_beam = max(base_beam, int(self.config.confidence_retry_beam_size or base_beam + 1))

        # Primary keeps trusted context but still isolates the attempt through
        # ASRDecodeOptions so engine state does not mutate.
        strategies = [
            ASRDecodeOptions(
                strategy_name="primary_contextual",
                temperature=self.runtime.temperature,
                beam_size=base_beam,
                condition_on_previous_text=self.runtime.condition_on_previous_text,
                initial_prompt=prompt,
            ),
            ASRDecodeOptions(
                strategy_name="context_free_precise",
                temperature=0.0,
                beam_size=retry_beam,
                condition_on_previous_text=False,
                initial_prompt=self._build_prompt(include_context=False),
            ),
            ASRDecodeOptions(
                strategy_name="no_prompt_strict",
                temperature=0.0,
                beam_size=retry_beam,
                condition_on_previous_text=False,
                initial_prompt="",
            ),
        ]

        # When primary temperature is already zero, a small non-zero temperature
        # can sometimes escape a repetitive loop while beam search keeps quality.
        if float(self.runtime.temperature or 0.0) <= 0.05:
            strategies.append(
                ASRDecodeOptions(
                    strategy_name="anti_loop_temperature",
                    temperature=0.2,
                    beam_size=retry_beam,
                    condition_on_previous_text=False,
                    initial_prompt="",
                )
            )

        return strategies

    def _build_prompt(self, *, include_context: bool) -> str | None:
        parts: list[str] = []
        if self.base_initial_prompt:
            parts.append(self.base_initial_prompt)
        if include_context and self.clean_context:
            context = " ".join(self.clean_context)
            if context:
                parts.append(context)

        prompt = normalize_text(" ".join(parts))
        if not prompt:
            return None
        if len(prompt) <= self.max_context_chars:
            return prompt
        return prompt[-self.max_context_chars :].lstrip()

    @staticmethod
    def _attempt_rank(attempt: ASRAttemptResult) -> tuple[int, int, int, int]:
        status_penalty = {
            QualityDecisionStatus.PASS: 0,
            QualityDecisionStatus.NEEDS_RETRY: 1,
            QualityDecisionStatus.SILENCE_DROP: 2,
        }.get(QualityDecisionStatus(str(attempt.decision.status)), 1)
        segment_risk = sum(segment_risk_score(segment) for segment in attempt.segments)
        # Lower rank is better. Negative score means higher quality ranks first.
        return (status_penalty, -attempt.decision.score, segment_risk, attempt.attempt_index)

    @staticmethod
    def _apply_gate_flags(segments: list[TranscriptSegment], decision: QualityDecision, strategy_name: str) -> None:
        gate_flags = set(decision.flags)
        if strategy_name != "primary_contextual":
            gate_flags.add("orchestrator_retry_used")
        if decision.status == QualityDecisionStatus.NEEDS_RETRY:
            gate_flags.add("orchestrator_retry_not_better")
        if decision.status == QualityDecisionStatus.SILENCE_DROP:
            gate_flags.add("silence_drop_candidate")

        if not gate_flags:
            return

        for segment in segments:
            segment.quality_flags = sorted(set(segment.quality_flags + list(gate_flags)))

    def _accept_clean_context(self, segments: list[TranscriptSegment], detected_language: str | None) -> None:
        cleaned: list[str] = []
        for segment in segments:
            text = normalize_text(segment.text)
            if not text or self._looks_like_context_poison(text):
                continue
            cleaned.append(text)

        if not cleaned:
            return

        joined = normalize_text(" ".join(cleaned))
        if joined:
            self.clean_context.append(joined[-self.max_context_chars :])
        if detected_language and detected_language != "auto":
            self.previous_clean_language = detected_language

    @staticmethod
    def _looks_like_context_poison(text: str) -> bool:
        words = re.findall(r"[\wА-Яа-яЁёІіЇїЄєҐґ]+", text.lower())
        if len(words) < 8:
            return False
        counts = {word: words.count(word) for word in set(words)}
        if max(counts.values(), default=0) / max(1, len(words)) > 0.28:
            return True
        trigrams = [tuple(words[idx : idx + 3]) for idx in range(0, len(words) - 2)]
        if not trigrams:
            return False
        repeated = len(trigrams) - len(set(trigrams))
        return repeated / len(trigrams) > 0.18

    def _emit(self, stage: str, message: str) -> None:
        if self.event_callback is None:
            return
        try:
            self.event_callback(stage, message)
        except Exception:
            self.logger.debug("ASR orchestrator event callback failed: %s | %s", stage, message, exc_info=True)
