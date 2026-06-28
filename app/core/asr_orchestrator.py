from __future__ import annotations

import logging
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from app.core.config import AppConfig
from app.core.models import (
    ASRAttemptResult,
    ASRChunkResult,
    ASRDecodeOptions,
    ChunkQualityAudioFeatures,
    QualityDecision,
    QualityDecisionStatus,
    QualityIssueSeverity,
    RuntimeSettings,
    TranscriptSegment,
)
from app.postprocess.quality_checker import evaluate_chunk_quality, segment_risk_score
from app.postprocess.text_normalizer import normalize_text


class ASROrchestrator:
    """Realtime quality cascade controller for chunk-level ASR.

    The orchestrator keeps Whisper decoding modular while making the runtime
    policy smarter:

    1. Fast primary pass for realtime_quality jobs.
    2. Immediate anti-hallucination gate per chunk.
    3. Expensive beam/best_of escalation only for chunks that need it.
    4. Speed governor that limits marginal retries when the job is drifting far
       above the target real-time factor.
    5. Context poisoning protection: only clean chunks feed the rolling prompt.

    Timestamp alignment remains delegated to the ASR engine. Every retry receives
    the same chunk_start_seconds/drop_overlap_before values, so global SRT/VTT and
    diarization alignment remain stable.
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

        self.cascade_enabled = self._is_realtime_cascade_enabled()
        self.target_rtf = max(0.05, float(getattr(config, "realtime_target_rtf", 0.85) or 0.85))
        self.throttle_after_chunks = max(1, int(getattr(config, "realtime_throttle_after_chunks", 2) or 2))
        self.processed_chunks = 0
        self.processed_audio_seconds = 0.0
        self.decode_wall_seconds = 0.0

    def transcribe_chunk(
        self,
        chunk_input: Any,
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
        features = ChunkQualityAudioFeatures(
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            chunk_start=chunk_start_seconds,
            chunk_duration=chunk_duration,
            speech_window_count=speech_window_count,
            speech_duration=speech_duration,
            expected_language=expected_language,
            previous_language=self.previous_clean_language,
            source=source,
        )

        chunk_started = time.perf_counter()
        attempts: list[ASRAttemptResult] = []
        best_attempt: ASRAttemptResult | None = None

        primary_options = self._build_primary_strategy()
        primary_attempt = self._run_attempt(
            chunk_input,
            options=primary_options,
            attempt_index=1,
            features=features,
            chunk_start_seconds=chunk_start_seconds,
            drop_overlap_before=drop_overlap_before,
        )
        attempts.append(primary_attempt)
        best_attempt = primary_attempt

        if primary_attempt.decision.status == QualityDecisionStatus.PASS:
            final_attempt = primary_attempt
        elif primary_attempt.decision.status == QualityDecisionStatus.SILENCE_DROP:
            final_attempt = primary_attempt
        elif not self._should_escalate(primary_attempt.decision):
            final_attempt = primary_attempt
            self._emit(
                "speed_governor",
                (
                    f"Skipped quality escalation for chunk {chunk_index + 1}/{total_chunks}; "
                    f"gate={primary_attempt.decision.status}, score={primary_attempt.decision.score}, "
                    f"current_rtf={self.current_rtf:.3f}."
                ),
            )
        else:
            retry_options = self._build_escalation_strategies(primary_attempt.decision)
            retry_total = len(retry_options)
            final_attempt = primary_attempt

            for retry_number, options in enumerate(retry_options, start=1):
                self._emit(
                    "retry",
                    f"ASR retry {retry_number}/{retry_total} for chunk {chunk_index + 1}/{total_chunks}: {options.strategy_name}.",
                )
                attempt = self._run_attempt(
                    chunk_input,
                    options=options,
                    attempt_index=len(attempts) + 1,
                    features=features,
                    chunk_start_seconds=chunk_start_seconds,
                    drop_overlap_before=drop_overlap_before,
                )
                attempts.append(attempt)

                if self._attempt_rank(attempt) < self._attempt_rank(best_attempt):
                    best_attempt = attempt
                    final_attempt = attempt

                if attempt.decision.status == QualityDecisionStatus.PASS:
                    final_attempt = attempt
                    break
                if attempt.decision.status == QualityDecisionStatus.SILENCE_DROP:
                    final_attempt = attempt
                    break

        if best_attempt is not None and self._attempt_rank(best_attempt) < self._attempt_rank(final_attempt):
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
            self._emit(
                "context_guard",
                f"Skipped prompt context update after chunk {chunk_index + 1}/{total_chunks}; gate={final_decision.status}, score={final_decision.score}.",
            )

        chunk_wall = time.perf_counter() - chunk_started
        self._update_speed_governor(chunk_duration, chunk_wall)

        total_attempt_inference = sum(float(attempt.stats.get("inference_seconds", 0.0) or 0.0) for attempt in attempts)
        combined_stats = {
            **final_attempt.stats,
            "inference_seconds": round(total_attempt_inference, 4),
            "orchestrator": {
                "cascade_enabled": self.cascade_enabled,
                "target_rtf": self.target_rtf,
                "current_rtf": round(self.current_rtf, 6),
                "speed_governor_active": self.speed_governor_active,
                "selected_strategy": final_attempt.strategy_name,
                "selected_attempt": final_attempt.attempt_index,
                "attempt_count": len(attempts),
                "primary_strategy": primary_attempt.strategy_name,
                "primary_decision": primary_attempt.decision.to_dict(),
                "dropped_as_silence": dropped_as_silence,
                "final_decision": final_decision.to_dict(),
                "chunk_wall_seconds": round(chunk_wall, 4),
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

    @property
    def current_rtf(self) -> float:
        if self.processed_audio_seconds <= 0:
            return 0.0
        return self.decode_wall_seconds / self.processed_audio_seconds

    @property
    def speed_governor_active(self) -> bool:
        return (
            self.cascade_enabled
            and self.processed_chunks >= self.throttle_after_chunks
            and self.current_rtf > self.target_rtf
        )

    def _run_attempt(
        self,
        chunk_input: Any,
        *,
        options: ASRDecodeOptions,
        attempt_index: int,
        features: ChunkQualityAudioFeatures,
        chunk_start_seconds: float,
        drop_overlap_before: float,
    ) -> ASRAttemptResult:
        segments, detected_language, language_probability, stats = self.engine.transcribe_chunk(
            chunk_input,
            chunk_start_seconds=chunk_start_seconds,
            drop_overlap_before=drop_overlap_before,
            decode_options=options,
        )
        decision_features = ChunkQualityAudioFeatures(
            chunk_index=features.chunk_index,
            total_chunks=features.total_chunks,
            chunk_start=features.chunk_start,
            chunk_duration=features.chunk_duration,
            speech_window_count=features.speech_window_count,
            speech_duration=features.speech_duration,
            expected_language=features.expected_language,
            previous_language=features.previous_language,
            detected_language=detected_language,
            language_probability=language_probability,
            source=features.source,
        )
        decision = evaluate_chunk_quality(segments, decision_features)
        self._apply_gate_flags(segments, decision, options.strategy_name)

        stats = {
            **stats,
            "orchestrator_strategy": options.strategy_name,
            "orchestrator_attempt": attempt_index,
            "quality_gate": decision.to_dict(),
        }
        return ASRAttemptResult(
            attempt_index=attempt_index,
            strategy_name=options.strategy_name,
            segments=segments,
            decision=decision,
            detected_language=detected_language,
            language_probability=language_probability,
            stats=stats,
        )

    def _build_primary_strategy(self) -> ASRDecodeOptions:
        if self.cascade_enabled:
            fast_beam = 1 if self.speed_governor_active else min(max(1, int(self.runtime.beam_size)), 2)
            return ASRDecodeOptions(
                strategy_name="primary_realtime_fast",
                temperature=0.0,
                beam_size=fast_beam,
                best_of=1,
                patience=1.0,
                condition_on_previous_text=False,
                initial_prompt=self._build_prompt(include_context=False),
            )

        return ASRDecodeOptions(
            strategy_name="primary_contextual",
            temperature=self.runtime.temperature,
            beam_size=max(1, int(self.runtime.beam_size)),
            best_of=max(1, int(self.runtime.best_of)),
            patience=self.runtime.patience,
            condition_on_previous_text=self.runtime.condition_on_previous_text,
            initial_prompt=self._build_prompt(include_context=True),
        )

    def _build_escalation_strategies(self, decision: QualityDecision) -> list[ASRDecodeOptions]:
        retry_beam = self._quality_retry_beam()
        severe = self._is_severe_decision(decision)

        if self.cascade_enabled and self.speed_governor_active and not severe:
            # Only one precise retry for marginal warnings when speed is already
            # above target. Danger/silence-like chunks still get full escalation.
            return [
                ASRDecodeOptions(
                    strategy_name="quality_escalation_precise",
                    temperature=0.0,
                    beam_size=retry_beam,
                    best_of=min(3, retry_beam),
                    condition_on_previous_text=False,
                    initial_prompt=self._build_prompt(include_context=False),
                )
            ]

        strategies = [
            ASRDecodeOptions(
                strategy_name="quality_escalation_precise",
                temperature=0.0,
                beam_size=retry_beam,
                best_of=max(3, retry_beam),
                condition_on_previous_text=False,
                initial_prompt=self._build_prompt(include_context=False),
            ),
            ASRDecodeOptions(
                strategy_name="quality_escalation_no_prompt",
                temperature=0.0,
                beam_size=retry_beam,
                best_of=max(3, retry_beam),
                condition_on_previous_text=False,
                initial_prompt="",
            ),
        ]

        if severe or float(self.runtime.temperature or 0.0) <= 0.05:
            strategies.append(
                ASRDecodeOptions(
                    strategy_name="anti_loop_temperature",
                    temperature=0.2,
                    beam_size=retry_beam,
                    best_of=max(3, retry_beam),
                    condition_on_previous_text=False,
                    initial_prompt="",
                )
            )

        return strategies

    def _should_escalate(self, decision: QualityDecision) -> bool:
        if decision.status != QualityDecisionStatus.NEEDS_RETRY:
            return False

        if not self.cascade_enabled:
            return True

        # In realtime mode, avoid expensive retries for mild warnings once the
        # speed governor is active. Severe chunks still escalate.
        if self.speed_governor_active and not self._is_severe_decision(decision) and decision.score >= 82:
            return False
        return True

    def _quality_retry_beam(self) -> int:
        configured = self.config.confidence_retry_beam_size
        if configured is not None:
            return max(1, int(configured))
        if self.cascade_enabled:
            return 5 if self.runtime.device == "cpu" else max(5, int(self.runtime.beam_size))
        return max(int(self.runtime.beam_size), int(self.runtime.beam_size) + 1)

    def _is_realtime_cascade_enabled(self) -> bool:
        if not bool(getattr(self.config, "realtime_quality_cascade", True)):
            return False
        return self.runtime.profile_name == "realtime_quality" or self.config.profile == "realtime_quality"

    @staticmethod
    def _is_severe_decision(decision: QualityDecision) -> bool:
        if decision.status == QualityDecisionStatus.SILENCE_DROP:
            return True
        if decision.score < 70:
            return True
        return any(str(issue.severity) == str(QualityIssueSeverity.DANGER) for issue in decision.issues)

    def _update_speed_governor(self, chunk_duration: float, wall_seconds: float) -> None:
        self.processed_chunks += 1
        self.processed_audio_seconds += max(0.05, float(chunk_duration))
        self.decode_wall_seconds += max(0.0, float(wall_seconds))

        if self.processed_chunks == self.throttle_after_chunks and self.current_rtf > self.target_rtf:
            self._emit(
                "speed_governor",
                f"Realtime speed governor activated: current_rtf={self.current_rtf:.3f}, target_rtf={self.target_rtf:.3f}.",
            )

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
        return (status_penalty, -attempt.decision.score, segment_risk, attempt.attempt_index)

    @staticmethod
    def _apply_gate_flags(segments: list[TranscriptSegment], decision: QualityDecision, strategy_name: str) -> None:
        gate_flags = set(decision.flags)
        primary_names = {"primary_contextual", "primary_realtime_fast"}
        if strategy_name not in primary_names:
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
