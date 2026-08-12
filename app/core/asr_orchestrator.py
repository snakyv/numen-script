from __future__ import annotations

import logging
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from app.core.config import AppConfig
from app.core.language_policy import LanguagePolicySnapshot, SlidingLanguageWindow
from app.core.models import (
    ASRAttemptResult,
    ASRChunkResult,
    ASRDecodeOptions,
    ChunkQualityAudioFeatures,
    QualityDecision,
    QualityDecisionStatus,
    QualityGateSeverity,
    QualityIssueSeverity,
    RetryBudget,
    RuntimeSettings,
    RuntimeSpeedState,
    TranscriptSegment,
)
from app.planning import ResolvedExecutionPlan
from app.postprocess.quality_checker import (
    evaluate_chunk_quality,
    expected_scripts_for_language,
    segment_risk_score,
)
from app.postprocess.text_normalizer import normalize_text
from app.repair import (
    RepairAction,
    RepairCancelledError,
    RepairCandidate,
    RepairCoordinator,
    RepairInstruction,
    RepairOutcome,
    RepairStatePersistenceError,
)

_WHISPER_LANGUAGE_CODE_RE = re.compile(r"^[a-z]{2,3}$")


class ASROrchestrator:
    """Strict-budget ASR cascade controller.

    The pipeline delegates all per-chunk retry decisions to this object. The
    policy is intentionally latency-first for realtime_quality:

    * primary pass is cheap and deterministic;
    * quality gate is severity-aware;
    * escalation runs only for danger-level chunks;
    * RetryBudget caps total expensive decodes for the job;
    * RuntimeSpeedState turns the governor on once RTF drifts beyond target.

    Timestamp alignment remains owned by the ASR engine. Every attempt receives
    the same chunk_start_seconds/drop_overlap_before pair.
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
        execution_plan: ResolvedExecutionPlan | None = None,
        repair_coordinator: RepairCoordinator | None = None,
        max_context_chars: int = 900,
        max_context_segments: int = 8,
    ) -> None:
        self.engine = engine
        self.runtime = runtime
        self.config = config
        self.logger = logger
        self.base_initial_prompt = normalize_text(base_initial_prompt or "") or None
        self.event_callback = event_callback
        self.execution_plan = execution_plan
        self.repair_coordinator = repair_coordinator
        if self.repair_coordinator is None and execution_plan is not None:
            self.repair_coordinator = RepairCoordinator(execution_plan=execution_plan)
        self.max_context_chars = max_context_chars
        self.clean_context: deque[str] = deque(maxlen=max_context_segments)
        self.previous_clean_language: str | None = None
        decoding = execution_plan.decoding if execution_plan is not None else None
        repair = execution_plan.repair if execution_plan is not None else None
        self.language_window = SlidingLanguageWindow(
            enabled=(
                decoding.dynamic_language_policy
                if decoding is not None
                else bool(getattr(config, "dynamic_language_policy", True))
            ),
            max_size=max(
                1,
                decoding.language_window_size
                if decoding is not None
                else int(getattr(config, "language_window_size", 5) or 5),
            ),
            min_probability=(
                decoding.language_window_min_probability
                if decoding is not None
                else float(getattr(config, "language_window_min_probability", 0.72) or 0.72)
            ),
        )
        cpu_fast = None if execution_plan is None else execution_plan.cpu_fast_path
        self.cpu_fast_path_enabled = bool(cpu_fast is not None and cpu_fast.enabled)
        self.language_pinning_enabled = bool(
            self.cpu_fast_path_enabled
            and cpu_fast is not None
            and cpu_fast.language_pinning_enabled
            and runtime.language == "auto"
        )
        self.language_probe_min_probability = (
            float(cpu_fast.language_probe_min_probability)
            if cpu_fast is not None
            else 1.0
        )
        self._pinned_language: str | None = None
        self._pinned_language_probability: float | None = None
        self._language_pin_source: str | None = None
        self._language_switch_count = 0

        self.cascade_enabled = self._is_realtime_cascade_enabled()
        self.throttle_after_chunks = max(
            1,
            repair.throttle_after_chunks
            if repair is not None
            else int(getattr(config, "realtime_throttle_after_chunks", 2) or 2),
        )
        self.governor_multiplier = max(
            0.1,
            repair.rtf_governor_multiplier
            if repair is not None
            else float(getattr(config, "realtime_rtf_governor_multiplier", 1.75) or 1.75),
        )
        self.speed_state = RuntimeSpeedState(
            target_rtf=max(
                0.05,
                repair.target_rtf
                if repair is not None
                else float(getattr(config, "realtime_target_rtf", 0.85) or 0.85),
            )
        )
        if self.repair_coordinator is not None:
            # Compatibility alias for existing telemetry and tests. The object is
            # the single global budget shared with slice repair.
            self.retry_budget = self.repair_coordinator.budget
        else:
            self.retry_budget = RetryBudget(
                max_chunk_retries=max(
                    0,
                    repair.max_chunk_retries_per_chunk
                    if repair is not None
                    else int(getattr(config, "realtime_max_orchestrator_retries_per_chunk", 1) or 0),
                ),
                max_job_retries=max(
                    0,
                    repair.max_chunk_retries_per_job
                    if repair is not None
                    else int(getattr(config, "realtime_max_orchestrator_retries_per_job", 2) or 0),
                ),
                retry_only_danger=(
                    repair.retry_only_danger
                    if repair is not None
                    else bool(getattr(config, "realtime_retry_only_danger", True))
                ),
            )
            if not self.cascade_enabled:
                self.retry_budget = RetryBudget(
                    max_chunk_retries=3,
                    max_job_retries=999,
                    retry_only_danger=False,
                )

    def current_language_policy(self) -> dict[str, Any]:
        """Return the current dynamic language-policy snapshot for downstream stages."""

        payload = self._language_policy_snapshot().to_dict()
        payload.update(
            {
                "pinning_enabled": self.language_pinning_enabled,
                "pinned_language": self._pinned_language,
                "pinned_language_probability": self._pinned_language_probability,
                "pin_source": self._language_pin_source,
                "accepted_language_switches": self._language_switch_count,
            }
        )
        return payload

    def seed_language(
        self,
        language: str | None,
        probability: float | None,
        *,
        source: str,
    ) -> bool:
        """Seed one file-level CPU language pin from a probe or resumed chunk."""

        if not self.language_pinning_enabled:
            return False
        normalized = (language or "").strip().lower()
        if not _WHISPER_LANGUAGE_CODE_RE.fullmatch(normalized):
            return False
        if probability is not None and float(probability) < self.language_probe_min_probability:
            return False
        self._pinned_language = normalized
        self._pinned_language_probability = None if probability is None else float(probability)
        self._language_pin_source = source
        self.previous_clean_language = normalized
        self.language_window.observe(
            language=normalized,
            probability=probability,
            chunk_index=-1,
            accepted=True,
        )
        return True

    def _language_policy_snapshot(self) -> LanguagePolicySnapshot:
        explicit_language = None if self.runtime.language == "auto" else self.runtime.language
        snapshot = self.language_window.snapshot(
            explicit_language=explicit_language,
            previous_language=self.previous_clean_language,
        )
        if explicit_language is None and self.language_pinning_enabled and self._pinned_language:
            return LanguagePolicySnapshot(
                expected_language=self._pinned_language,
                expected_scripts=expected_scripts_for_language(self._pinned_language),
                source=self._language_pin_source or "cpu_language_pin",
                observations=snapshot.observations,
                distribution=snapshot.distribution,
            )
        return snapshot

    @property
    def current_rtf(self) -> float:
        return self.speed_state.current_rtf

    @property
    def speed_governor_active(self) -> bool:
        return bool(self.speed_state.governor_active)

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
        internal_vad_allowed: bool | None = None,
    ) -> ASRChunkResult:
        if internal_vad_allowed is None:
            internal_vad_allowed = bool(
                self.execution_plan.segmentation.internal_asr_vad_enabled
                if self.execution_plan is not None
                else self.runtime.vad_filter
            )
        language_policy = self._language_policy_snapshot()
        features = ChunkQualityAudioFeatures(
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            chunk_start=chunk_start_seconds,
            chunk_duration=chunk_duration,
            speech_window_count=speech_window_count,
            speech_duration=speech_duration,
            expected_language=language_policy.expected_language,
            previous_language=self.previous_clean_language,
            expected_scripts=language_policy.expected_scripts,
            language_policy_source=language_policy.source,
            source=source,
        )

        chunk_started = time.perf_counter()
        attempts: list[ASRAttemptResult] = []

        primary_options = self._build_primary_strategy(
            internal_vad_allowed,
            pinned_language=language_policy.expected_language,
        )
        primary_attempt = self._run_attempt(
            chunk_input,
            options=primary_options,
            attempt_index=1,
            features=features,
            chunk_start_seconds=chunk_start_seconds,
            drop_overlap_before=drop_overlap_before,
        )
        attempts.append(primary_attempt)
        final_attempt = primary_attempt

        if self.repair_coordinator is not None:
            chunk_id = f"chunk:{chunk_index:06d}"
            primary_candidate = self.repair_coordinator.candidate_from_attempt(
                chunk_id=chunk_id,
                attempt=primary_attempt,
                features=features,
                action=RepairAction.PRIMARY_DECODE,
                parent_candidate_id=None,
                decode_options=primary_options.to_dict(),
            )
            candidates = [primary_candidate]
            attempt_by_candidate = {primary_candidate.candidate_id: primary_attempt}
            instructions = self.repair_coordinator.chunk_instructions(
                primary_candidate,
                internal_vad_allowed=internal_vad_allowed,
                retry_beam_size=self._quality_retry_beam(),
                retry_best_of=self._quality_retry_best_of(),
                initial_prompt=self._build_prompt(include_context=False),
            )
            for instruction in instructions:
                instruction = self._adapt_language_retry_instruction(instruction)
                authorization = self.repair_coordinator.authorize(
                    instruction,
                    speed_governor_active=self.speed_governor_active,
                )
                if (
                    not authorization.allowed
                    and authorization.blocked_reason == "already_completed"
                    and authorization.existing_candidate_id is not None
                ):
                    existing_candidate = self.repair_coordinator.candidate_by_id(
                        authorization.existing_candidate_id
                    )
                    if existing_candidate is None:
                        raise RuntimeError(
                            "Repair resume state referenced a missing completed candidate."
                        )
                    existing_attempt = self._attempt_from_repair_candidate(existing_candidate)
                    attempts.append(existing_attempt)
                    candidates.append(existing_candidate)
                    attempt_by_candidate[existing_candidate.candidate_id] = existing_attempt
                    if existing_candidate.outcome in {
                        RepairOutcome.ACCEPTED,
                        RepairOutcome.CONFIRMED_SILENCE,
                    }:
                        break
                    continue
                if not authorization.allowed or authorization.reservation is None:
                    primary_attempt.decision.retry_blocked_reason = (
                        authorization.blocked_reason or "global_repair_budget"
                    )
                    break
                attempt_started = time.perf_counter()
                try:
                    self.repair_coordinator.ensure_not_cancelled()
                    options = instruction.to_decode_options()
                    attempt = self._run_attempt(
                        chunk_input,
                        options=options,
                        attempt_index=len(attempts) + 1,
                        features=features,
                        chunk_start_seconds=chunk_start_seconds,
                        drop_overlap_before=drop_overlap_before,
                    )
                    attempts.append(attempt)
                    candidate = self.repair_coordinator.candidate_from_attempt(
                        chunk_id=chunk_id,
                        attempt=attempt,
                        features=features,
                        action=instruction.action,
                        parent_candidate_id=instruction.parent_candidate_id,
                        reason=instruction.reason,
                        decode_options=options.to_dict(),
                    )
                    self.repair_coordinator.commit_attempt(
                        reservation=authorization.reservation,
                        candidate=candidate,
                        wall_seconds=time.perf_counter() - attempt_started,
                        instruction=instruction,
                    )
                    candidates.append(candidate)
                    attempt_by_candidate[candidate.candidate_id] = attempt
                    if candidate.outcome in {
                        RepairOutcome.ACCEPTED,
                        RepairOutcome.CONFIRMED_SILENCE,
                    }:
                        break
                except RepairStatePersistenceError:
                    # The ASR attempt and budget commit succeeded in memory. Rolling
                    # the reservation back here would corrupt accounting and allow a
                    # duplicate paid retry on resume. Fail the run instead.
                    raise
                except RepairCancelledError:
                    if self.repair_coordinator.budget.is_pending(authorization.reservation):
                        self.repair_coordinator.rollback_attempt(
                            reservation=authorization.reservation,
                            explanation="Repair reservation released after cancellation.",
                        )
                    raise
                except Exception as exc:
                    if self.repair_coordinator.budget.is_pending(authorization.reservation):
                        self.repair_coordinator.rollback_attempt(
                            reservation=authorization.reservation,
                            explanation=f"Repair attempt failed: {type(exc).__name__}: {exc}",
                        )
                    self.logger.debug("Unified repair attempt failed", exc_info=True)
                    continue
            selection = self.repair_coordinator.select(chunk_id=chunk_id, candidates=candidates)
            final_attempt = attempt_by_candidate[selection.selected.candidate_id]
            selected_repair_outcome = selection.final_outcome
        else:
            selected_repair_outcome = None
            best_attempt = primary_attempt
            match str(primary_attempt.decision.status):
                case "PASS" | "REVIEW_ONLY" | "MICRO_RESCUE_CANDIDATE" | "SILENCE_DROP":
                    final_attempt = primary_attempt
                case "NEEDS_RETRY":
                    if self._should_escalate(primary_attempt.decision):
                        final_attempt = self._run_escalation_attempts(
                            chunk_input=chunk_input,
                            attempts=attempts,
                            primary_decision=primary_attempt.decision,
                            features=features,
                            chunk_start_seconds=chunk_start_seconds,
                            drop_overlap_before=drop_overlap_before,
                            chunk_index=chunk_index,
                            total_chunks=total_chunks,
                            internal_vad_allowed=internal_vad_allowed,
                        )
                        best_attempt = min(attempts, key=self._attempt_rank)
                    else:
                        primary_attempt.decision.retry_blocked_reason = self._retry_block_reason(
                            primary_attempt.decision
                        )
                        final_attempt = primary_attempt
                case _:
                    final_attempt = primary_attempt

            if self._attempt_rank(best_attempt) < self._attempt_rank(final_attempt):
                final_attempt = best_attempt

        final_decision = final_attempt.decision
        dropped_as_silence = (
            selected_repair_outcome is RepairOutcome.CONFIRMED_SILENCE
            or str(final_decision.status) == QualityDecisionStatus.SILENCE_DROP.value
        )
        final_segments = [] if dropped_as_silence else list(final_attempt.segments)
        self._apply_final_flags(
            final_segments,
            final_decision,
            len(attempts),
            final_attempt.strategy_name,
        )

        if final_decision.is_clean:
            self._update_language_pin(final_attempt, chunk_index=chunk_index)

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

        self.language_window.observe(
            language=final_attempt.detected_language,
            probability=final_attempt.language_probability,
            chunk_index=chunk_index,
            accepted=final_decision.is_clean,
        )

        chunk_wall = time.perf_counter() - chunk_started
        self._update_speed_state(chunk_duration, chunk_wall)

        primary_inference = sum(
            float(attempt.stats.get("inference_seconds", 0.0) or 0.0)
            for attempt in attempts
            if attempt.attempt_index == 1
        )
        retry_inference = sum(
            float(attempt.stats.get("inference_seconds", 0.0) or 0.0)
            for attempt in attempts
            if attempt.attempt_index > 1
        )
        total_attempt_inference = primary_inference + retry_inference

        combined_stats = {
            **final_attempt.stats,
            "inference_seconds": round(total_attempt_inference, 4),
            "orchestrator": {
                "cascade_enabled": self.cascade_enabled,
                "retry_budget": self.retry_budget.to_dict(),
                "speed_state": self.speed_state.to_dict(),
                "language_policy": language_policy.to_dict(),
                "language_window": self.language_window.to_dict(),
                "cpu_fast_path_enabled": self.cpu_fast_path_enabled,
                "language_pin": {
                    "enabled": self.language_pinning_enabled,
                    "language": self._pinned_language,
                    "probability": self._pinned_language_probability,
                    "source": self._language_pin_source,
                    "accepted_switches": self._language_switch_count,
                },
                "target_rtf": self.speed_state.target_rtf,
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
                "primary_inference_seconds": round(primary_inference, 4),
                "retry_inference_seconds": round(retry_inference, 4),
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

    def _adapt_language_retry_instruction(
        self,
        instruction: RepairInstruction,
    ) -> RepairInstruction:
        if not self.language_pinning_enabled or instruction.action is not RepairAction.LANGUAGE_RETRY:
            return instruction
        # A language-instability signal under a forced language token must be
        # re-evaluated with automatic detection. Repeating the same pinned token
        # would make code-switch recovery impossible.
        return replace(
            instruction,
            strategy_name="cpu_language_auto_retry_v1",
            language="auto",
        )

    def _update_language_pin(
        self,
        attempt: ASRAttemptResult,
        *,
        chunk_index: int,
    ) -> None:
        if not self.language_pinning_enabled:
            return
        normalized = (attempt.detected_language or "").strip().lower()
        probability = attempt.language_probability
        if not _WHISPER_LANGUAGE_CODE_RE.fullmatch(normalized):
            return
        if probability is not None and float(probability) < self.language_probe_min_probability:
            return
        if self._pinned_language is None:
            self.seed_language(normalized, probability, source="first_clean_chunk")
            return
        if (
            attempt.strategy_name == "cpu_language_auto_retry_v1"
            and normalized != self._pinned_language
        ):
            previous = self._pinned_language
            self.language_window.clear()
            self._pinned_language = normalized
            self._pinned_language_probability = (
                None if probability is None else float(probability)
            )
            self._language_pin_source = "accepted_code_switch_reprobe"
            self._language_switch_count += 1
            self.previous_clean_language = normalized
            self.language_window.observe(
                language=normalized,
                probability=probability,
                chunk_index=chunk_index,
                accepted=True,
            )
            self._emit(
                "language_switch",
                f"Accepted language switch after automatic re-probe: {previous} -> {normalized}.",
            )

    @staticmethod
    def _attempt_from_repair_candidate(candidate: RepairCandidate) -> ASRAttemptResult:
        outcome_to_status = {
            RepairOutcome.ACCEPTED: QualityDecisionStatus.PASS,
            RepairOutcome.CONFIRMED_SILENCE: QualityDecisionStatus.SILENCE_DROP,
            RepairOutcome.REVIEW_REQUIRED: QualityDecisionStatus.REVIEW_ONLY,
            RepairOutcome.NEEDS_CHUNK_REPAIR: QualityDecisionStatus.NEEDS_RETRY,
            RepairOutcome.NEEDS_SLICE_REPAIR: QualityDecisionStatus.MICRO_RESCUE_CANDIDATE,
            RepairOutcome.NEEDS_LANGUAGE_RETRY: QualityDecisionStatus.NEEDS_RETRY,
            RepairOutcome.BUDGET_EXHAUSTED: QualityDecisionStatus.REVIEW_ONLY,
            RepairOutcome.CANCELLED: QualityDecisionStatus.REVIEW_ONLY,
            RepairOutcome.FAILED: QualityDecisionStatus.REVIEW_ONLY,
        }
        status = outcome_to_status[candidate.outcome]
        evidence = candidate.evidence
        decision = QualityDecision(
            status=status,
            severity=(
                QualityGateSeverity.PASS
                if status is QualityDecisionStatus.PASS
                else QualityGateSeverity.SILENCE_DROP
                if status is QualityDecisionStatus.SILENCE_DROP
                else QualityGateSeverity.REVIEW_ONLY
                if status in {
                    QualityDecisionStatus.REVIEW_ONLY,
                    QualityDecisionStatus.MICRO_RESCUE_CANDIDATE,
                }
                else QualityGateSeverity.NEEDS_RETRY
            ),
            score=evidence.quality_score,
            reasons=["restored_from_repair_ledger"],
            flags=list(evidence.quality_flags),
            avg_logprob=evidence.avg_logprob,
            no_speech_prob=evidence.no_speech_probability,
            compression_ratio=evidence.compression_ratio,
            detected_language=evidence.detected_language,
            language_probability=evidence.language_probability,
            word_count=evidence.token_count,
            repetition_score=evidence.repetition_ratio,
            retry_recommended=status is QualityDecisionStatus.NEEDS_RETRY,
            silence_drop=status is QualityDecisionStatus.SILENCE_DROP,
            danger_retry=status is QualityDecisionStatus.NEEDS_RETRY,
            review_only=status in {
                QualityDecisionStatus.REVIEW_ONLY,
                QualityDecisionStatus.MICRO_RESCUE_CANDIDATE,
            },
        )
        return ASRAttemptResult(
            attempt_index=candidate.attempt_index,
            strategy_name=candidate.strategy_name,
            segments=list(candidate.segments),
            decision=decision,
            detected_language=candidate.language,
            language_probability=candidate.language_probability,
            stats={
                "inference_seconds": candidate.processing_seconds,
                "repair_candidate_id": candidate.candidate_id,
                "reused_from_repair_state": True,
            },
        )

    def _run_escalation_attempts(
        self,
        *,
        chunk_input: Any,
        attempts: list[ASRAttemptResult],
        primary_decision: QualityDecision,
        features: ChunkQualityAudioFeatures,
        chunk_start_seconds: float,
        drop_overlap_before: float,
        chunk_index: int,
        total_chunks: int,
        internal_vad_allowed: bool,
    ) -> ASRAttemptResult:
        final_attempt = attempts[0]
        strategies = self._build_escalation_strategies(primary_decision, internal_vad_allowed)
        for retry_number, options in enumerate(strategies, start=1):
            if retry_number > self.retry_budget.max_chunk_retries:
                break
            if self.retry_budget.exhausted:
                break
            self.retry_budget.consume(1)
            self._emit(
                "retry",
                f"ASR retry {retry_number}/{len(strategies)} for chunk {chunk_index + 1}/{total_chunks}: {options.strategy_name}; budget={self.retry_budget.used_job_retries}/{self.retry_budget.max_job_retries}.",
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
            if self._attempt_rank(attempt) < self._attempt_rank(final_attempt):
                final_attempt = attempt
            if str(attempt.decision.status) in {
                QualityDecisionStatus.PASS.value,
                QualityDecisionStatus.REVIEW_ONLY.value,
                QualityDecisionStatus.SILENCE_DROP.value,
            }:
                break
        return final_attempt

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
        language_reprobe = options.strategy_name == "cpu_language_auto_retry_v1"
        decision = evaluate_chunk_quality(
            segments,
            ChunkQualityAudioFeatures(
                chunk_index=features.chunk_index,
                total_chunks=features.total_chunks,
                chunk_start=features.chunk_start,
                chunk_duration=features.chunk_duration,
                speech_window_count=features.speech_window_count,
                speech_duration=features.speech_duration,
                expected_language=None if language_reprobe else features.expected_language,
                previous_language=None if language_reprobe else features.previous_language,
                expected_scripts=() if language_reprobe else features.expected_scripts,
                language_policy_source=(
                    "cpu_language_auto_reprobe"
                    if language_reprobe
                    else features.language_policy_source
                ),
                detected_language=detected_language,
                language_probability=language_probability,
                source=features.source,
            ),
        )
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

    def _build_primary_strategy(
        self,
        internal_vad_allowed: bool,
        *,
        pinned_language: str | None = None,
    ) -> ASRDecodeOptions:
        if self.cpu_fast_path_enabled:
            cpu_fast = self.execution_plan.cpu_fast_path if self.execution_plan is not None else None
            return ASRDecodeOptions(
                strategy_name="primary_cpu_adaptive_fast_v1",
                temperature=0.0,
                beam_size=max(1, cpu_fast.primary_beam_size if cpu_fast is not None else 1),
                best_of=1,
                patience=1.0,
                condition_on_previous_text=False,
                initial_prompt=self._build_prompt(include_context=False),
                vad_filter=internal_vad_allowed,
                language=(
                    pinned_language
                    if self.language_pinning_enabled and pinned_language
                    else None
                ),
            )
        if self.cascade_enabled:
            return ASRDecodeOptions(
                strategy_name="primary_realtime_fast",
                temperature=0.0,
                beam_size=max(
                    1,
                    self.execution_plan.repair.primary_beam_size
                    if self.execution_plan is not None
                    else int(getattr(self.config, "realtime_primary_beam_size", 1) or 1),
                ),
                best_of=max(
                    1,
                    self.execution_plan.repair.primary_best_of
                    if self.execution_plan is not None
                    else int(getattr(self.config, "realtime_primary_best_of", 1) or 1),
                ),
                patience=1.0,
                condition_on_previous_text=False,
                initial_prompt=self._build_prompt(include_context=False),
                vad_filter=internal_vad_allowed,
            )
        return ASRDecodeOptions(
            strategy_name="primary_contextual",
            temperature=self.runtime.temperature,
            beam_size=max(1, int(self.runtime.beam_size)),
            best_of=max(1, int(self.runtime.best_of)),
            patience=self.runtime.patience,
            condition_on_previous_text=self.runtime.condition_on_previous_text,
            initial_prompt=self._build_prompt(include_context=True),
            vad_filter=internal_vad_allowed,
        )

    def _build_escalation_strategies(
        self,
        decision: QualityDecision,
        internal_vad_allowed: bool,
    ) -> list[ASRDecodeOptions]:
        retry_beam = self._quality_retry_beam()
        retry_best_of = (
            self._quality_retry_best_of()
            if self.cascade_enabled or self.cpu_fast_path_enabled
            else max(1, retry_beam)
        )
        strategies = [
            ASRDecodeOptions(
                strategy_name="quality_escalation_precise",
                temperature=0.0,
                beam_size=retry_beam,
                best_of=retry_best_of,
                patience=1.0,
                condition_on_previous_text=False,
                initial_prompt=self._build_prompt(include_context=False),
                vad_filter=internal_vad_allowed,
            )
        ]
        # A second strategy is only useful outside strict realtime, or when the
        # per-chunk budget explicitly allows it.
        if self.retry_budget.max_chunk_retries >= 2:
            strategies.append(
                ASRDecodeOptions(
                    strategy_name="anti_loop_temperature",
                    temperature=0.2,
                    beam_size=retry_beam,
                    best_of=retry_best_of,
                    patience=1.0,
                    condition_on_previous_text=False,
                    initial_prompt="",
                    vad_filter=internal_vad_allowed,
                )
            )
        return strategies

    def _should_escalate(self, decision: QualityDecision) -> bool:
        if str(decision.status) != QualityDecisionStatus.NEEDS_RETRY.value:
            return False
        danger = self._is_danger_decision(decision)
        allowed = self.retry_budget.allow_retry(danger=danger, governor_active=self.speed_governor_active)
        if not allowed:
            decision.retry_blocked_reason = self._retry_block_reason(decision)
        return allowed

    def _retry_block_reason(self, decision: QualityDecision) -> str:
        if self.speed_governor_active:
            return "rtf_governor_active"
        if self.retry_budget.exhausted:
            return "retry_budget_exhausted"
        if self.retry_budget.retry_only_danger and not self._is_danger_decision(decision):
            return "not_danger_severity"
        if self.retry_budget.max_chunk_retries <= 0 or self.retry_budget.max_job_retries <= 0:
            return "retry_budget_disabled"
        return "not_retryable"

    def _quality_retry_beam(self) -> int:
        if self.cpu_fast_path_enabled and self.execution_plan is not None:
            cpu_fast = self.execution_plan.cpu_fast_path
            if cpu_fast is not None:
                return max(1, cpu_fast.retry_beam_size)
        if self.cascade_enabled:
            return max(
                1,
                self.execution_plan.repair.escalation_beam_size
                if self.execution_plan is not None
                else int(getattr(self.config, "realtime_escalation_beam_size", 4) or 4),
            )
        configured = (
            self.execution_plan.repair.confidence_retry_beam_size
            if self.execution_plan is not None
            else self.config.confidence_retry_beam_size
        )
        if configured is not None:
            return max(1, int(configured))
        return max(1, int(self.runtime.beam_size) + 1)

    def _quality_retry_best_of(self) -> int:
        if self.cpu_fast_path_enabled and self.execution_plan is not None:
            cpu_fast = self.execution_plan.cpu_fast_path
            if cpu_fast is not None:
                return max(1, cpu_fast.retry_best_of)
        if self.execution_plan is not None:
            return max(1, self.execution_plan.repair.escalation_best_of)
        return max(1, int(getattr(self.config, "realtime_escalation_best_of", 1) or 1))

    def _is_realtime_cascade_enabled(self) -> bool:
        enabled = (
            self.execution_plan.repair.quality_cascade_enabled
            if self.execution_plan is not None
            else bool(getattr(self.config, "realtime_quality_cascade", True))
        )
        selected_profile = (
            self.execution_plan.model.selected_profile
            if self.execution_plan is not None
            else self.runtime.profile_name
        )
        return enabled and selected_profile == "realtime_quality"

    @staticmethod
    def _is_danger_decision(decision: QualityDecision) -> bool:
        if str(decision.status) == QualityDecisionStatus.SILENCE_DROP.value:
            return True
        if str(decision.severity) == QualityGateSeverity.NEEDS_RETRY.value:
            return True
        if decision.danger_retry:
            return True
        return any(str(issue.severity) == str(QualityIssueSeverity.DANGER) for issue in decision.issues)

    def _update_speed_state(self, chunk_duration: float, wall_seconds: float) -> None:
        processed_chunks = int(getattr(self, "_processed_chunks", 0)) + 1
        processed_audio = float(getattr(self, "_processed_audio_seconds", 0.0)) + max(
            0.05, float(chunk_duration)
        )
        elapsed = float(getattr(self, "_decode_wall_seconds", 0.0)) + max(0.0, float(wall_seconds))
        self._processed_chunks = processed_chunks
        self._processed_audio_seconds = processed_audio
        self._decode_wall_seconds = elapsed

        if self.cpu_fast_path_enabled:
            # CPU v1 already has a strict job-wide repair budget. The realtime
            # target (0.85 by default) is unattainable on the supported low-end
            # CPU and would otherwise suppress every quality retry after chunk 2.
            self.speed_state.update(
                processed_audio_seconds=processed_audio,
                elapsed_seconds=elapsed,
                multiplier=999999.0,
            )
            return

        if processed_chunks >= self.throttle_after_chunks:
            was_active = self.speed_state.governor_active
            self.speed_state.update(
                processed_audio_seconds=processed_audio,
                elapsed_seconds=elapsed,
                multiplier=self.governor_multiplier,
            )
            if self.speed_state.governor_active and not was_active:
                self._emit(
                    "speed_governor",
                    f"Realtime RTF governor activated: {self.speed_state.activation_reason}; retry escalation disabled.",
                )
        else:
            self.speed_state.update(
                processed_audio_seconds=processed_audio, elapsed_seconds=elapsed, multiplier=999999.0
            )

    def _build_prompt(self, *, include_context: bool) -> str | None:
        parts: list[str] = []
        if self.base_initial_prompt:
            parts.append(self.base_initial_prompt)
        if include_context and self.clean_context:
            parts.append(" ".join(self.clean_context))
        prompt = normalize_text(" ".join(part for part in parts if part))
        if not prompt:
            return None
        return prompt if len(prompt) <= self.max_context_chars else prompt[-self.max_context_chars :].lstrip()

    @staticmethod
    def _attempt_rank(attempt: ASRAttemptResult) -> tuple[int, int, int, int]:
        status_value = str(attempt.decision.status)
        match status_value:
            case "PASS":
                status_penalty = 0
            case "REVIEW_ONLY":
                status_penalty = 1
            case "MICRO_RESCUE_CANDIDATE":
                status_penalty = 1
            case "NEEDS_RETRY":
                status_penalty = 2
            case "SILENCE_DROP":
                status_penalty = 0
            case _:
                status_penalty = 2
        segment_risk = sum(segment_risk_score(segment) for segment in attempt.segments)
        return (status_penalty, -attempt.decision.score, segment_risk, attempt.attempt_index)

    @staticmethod
    def _apply_gate_flags(
        segments: list[TranscriptSegment], decision: QualityDecision, strategy_name: str
    ) -> None:
        gate_flags = set(decision.flags)
        cpu_window_no_speech_only = bool(
            strategy_name == "primary_cpu_adaptive_fast_v1"
            and gate_flags
            and gate_flags <= {
                "possible_no_speech_hallucination",
                "borderline_silence_hallucination",
            }
        )
        if cpu_window_no_speech_only:
            # Faster-Whisper reports no_speech_prob for a decoder window, not for
            # each sentence later split from it. Keep the chunk decision in
            # telemetry; local VAD calibration assigns segment flags downstream.
            return
        if strategy_name not in {
            "primary_contextual",
            "primary_realtime_fast",
            "primary_cpu_adaptive_fast_v1",
        }:
            gate_flags.add("orchestrator_retry_used")
        if str(decision.status) == QualityDecisionStatus.REVIEW_ONLY.value:
            gate_flags.add("orchestrator_review")
        if str(decision.status) == QualityDecisionStatus.MICRO_RESCUE_CANDIDATE.value:
            gate_flags.add("orchestrator_review")
            gate_flags.add("micro_rescue_candidate")
        if str(decision.status) == QualityDecisionStatus.NEEDS_RETRY.value:
            gate_flags.add("orchestrator_retry_candidate")
        if str(decision.status) == QualityDecisionStatus.SILENCE_DROP.value:
            gate_flags.add("silence_drop_candidate")
        if not gate_flags:
            return
        for segment in segments:
            segment.quality_flags = sorted(set(segment.quality_flags + list(gate_flags)))

    @staticmethod
    def _apply_final_flags(
        segments: list[TranscriptSegment],
        decision: QualityDecision,
        attempt_count: int,
        strategy_name: str,
    ) -> None:
        if not segments:
            return
        decision_flags = set(decision.flags)
        if (
            attempt_count == 1
            and strategy_name == "primary_cpu_adaptive_fast_v1"
            and decision_flags
            and decision_flags
            <= {
                "possible_no_speech_hallucination",
                "borderline_silence_hallucination",
            }
        ):
            return
        final_flags: set[str] = set()
        if attempt_count > 1:
            final_flags.add("orchestrator_retry_used")
        if str(decision.status) == QualityDecisionStatus.REVIEW_ONLY.value:
            final_flags.add("orchestrator_review")
        elif str(decision.status) == QualityDecisionStatus.MICRO_RESCUE_CANDIDATE.value:
            final_flags.add("orchestrator_review")
            final_flags.add("micro_rescue_candidate")
        elif str(decision.status) == QualityDecisionStatus.NEEDS_RETRY.value:
            final_flags.add("orchestrator_danger")
            if decision.retry_blocked_reason:
                final_flags.add(f"retry_blocked_{decision.retry_blocked_reason}")
        if not final_flags:
            return
        for segment in segments:
            segment.quality_flags = sorted(set(segment.quality_flags + list(final_flags)))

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
            self.logger.debug(
                "ASR orchestrator event callback failed: %s | %s", stage, message, exc_info=True
            )
