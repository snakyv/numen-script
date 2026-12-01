from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from app.core.config import AppConfig
from app.core.models import (
    ASRDecodeOptions,
    ChunkQualityAudioFeatures,
    MicroRescueBudget,
    MicroRescueCandidate,
    MicroRescueDecision,
    MicroRescueReport,
    RuntimeSpeedState,
    TargetLanguagePolicy,
    TranscriptSegment,
)
from app.core.resource_contract import ResourceUnavailableError
from app.media.decoder import slice_audio_array
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError
from app.planning import ResolvedExecutionPlan
from app.postprocess.quality_checker import (
    add_quality_flags,
    build_target_language_policy,
    dominant_script,
    evaluate_chunk_quality,
    evaluate_micro_rescue_candidate,
    segment_risk_score,
)
from app.postprocess.text_normalizer import normalize_segments_text
from app.repair import (
    RepairAction,
    RepairAuthorization,
    RepairCancelledError,
    RepairCandidate,
    RepairCoordinator,
    RepairInstruction,
    RepairOutcome,
    RepairReason,
    RepairStatePersistenceError,
    SilenceConsensusContext,
)


@dataclass(frozen=True, slots=True)
class _UnifiedSliceRepairContext:
    original_candidate: RepairCandidate
    instruction: RepairInstruction
    authorization: RepairAuthorization
    reused_candidate: RepairCandidate | None = None


class MicroRescueController:
    """Wall-clock governed segment-level rescue for Realtime Quality Cascade.

    This controller is intentionally conservative on CPU:

    * audio is sliced from an existing in-memory NumPy array only;
    * FFmpeg is never called from this layer;
    * absolute segment timestamps are never changed;
    * rescue is attempted only for high-risk language-drift candidates;
    * if the ASR RTF governor is already active, rescue is skipped unless a
      single candidate is extreme enough to justify spending budget;
    * wall-clock time is tracked with ``time.perf_counter()`` so a slow first
      rescue prevents a second slow rescue from destroying realtime behavior.
    """

    NORMAL_MIN_RISK_SCORE = 18
    GOVERNOR_MIN_RISK_SCORE = 20
    GOVERNOR_HIGH_NO_SPEECH_THRESHOLD = 0.45

    def __init__(
        self,
        *,
        engine,
        config: AppConfig,
        logger: logging.Logger,
        execution_plan: ResolvedExecutionPlan | None = None,
        repair_coordinator: RepairCoordinator | None = None,
    ) -> None:
        self.engine = engine
        self.config = config
        self.logger = logger
        self.execution_plan = execution_plan
        self.repair_coordinator = repair_coordinator
        if self.repair_coordinator is None and execution_plan is not None:
            self.repair_coordinator = RepairCoordinator(execution_plan=execution_plan)

    def build_budget(self) -> MicroRescueBudget:
        repair = self.execution_plan.repair if self.execution_plan is not None else None
        return MicroRescueBudget(
            max_rescues_per_job=max(
                0,
                repair.max_slice_repairs
                if repair is not None
                else int(getattr(self.config, "realtime_max_micro_rescues_per_job", 2) or 0),
            ),
            max_total_audio_seconds=max(
                0.0,
                repair.max_extra_decode_seconds
                if repair is not None
                else float(getattr(self.config, "realtime_max_micro_rescue_seconds_total", 8.0) or 0.0),
            ),
            max_segment_seconds=max(
                0.25,
                repair.micro_rescue_max_segment_seconds
                if repair is not None
                else float(getattr(self.config, "realtime_max_micro_rescue_segment_seconds", 4.5) or 4.5),
            ),
            max_wall_seconds=max(
                0.0,
                repair.max_repair_wall_seconds
                if repair is not None
                else float(getattr(self.config, "realtime_micro_rescue_max_wall_seconds", 15.0) or 0.0),
            ),
        )

    def run(
        self,
        *,
        audio: np.ndarray | None,
        sample_rate: int,
        segments: list[TranscriptSegment],
        file_language: str | None,
        language_probability: float | None,
        budget: MicroRescueBudget | None = None,
        speed_state: RuntimeSpeedState | None = None,
        candidates_override: list[MicroRescueCandidate] | None = None,
        audio_slicer: Callable[[float, float], np.ndarray] | None = None,
    ) -> tuple[list[TranscriptSegment], MicroRescueReport]:
        started = time.perf_counter()
        policy = build_target_language_policy(file_language, language_probability)
        active_budget = budget or self.build_budget()
        realtime_enabled = (
            self.execution_plan.repair.micro_rescue_enabled
            if self.execution_plan is not None
            else bool(getattr(self.config, "realtime_micro_rescue", True))
        )
        hallucination_safe = candidates_override is not None
        cpu_safety_enabled = bool(
            hallucination_safe
            and self.execution_plan is not None
            and self.execution_plan.cpu_fast_path is not None
            and self.execution_plan.cpu_fast_path.enabled
            and self.execution_plan.cpu_fast_path.hallucination_rescue_enabled
        )
        enabled = realtime_enabled or cpu_safety_enabled

        report = MicroRescueReport(
            enabled=(
                enabled
                and (audio is not None or audio_slicer is not None)
                and (policy.enabled or hallucination_safe)
            ),
            budget=self._budget_payload(active_budget),
            target_language_policy=policy.to_dict()
            | {"rescue_mode": "hallucination_safe" if hallucination_safe else "language_drift"},
        )

        if not report.enabled:
            report.skipped = len(segments)
            report.seconds_total = time.perf_counter() - started
            return segments, report

        if candidates_override is None:
            candidates = self._select_candidates(segments, policy, active_budget)
        else:
            candidates = [
                candidate
                for candidate in candidates_override
                if 0.0 < candidate.duration <= active_budget.max_segment_seconds
            ]
            candidates.sort(key=lambda item: (item.risk_score, -item.duration), reverse=True)
            candidates = candidates[: max(0, active_budget.max_rescues_per_job)]
        report.candidates = len(candidates)
        if not candidates:
            report.skipped = len(segments)
            report.seconds_total = time.perf_counter() - started
            return segments, report

        governor_active = bool(speed_state and speed_state.governor_active)
        if governor_active:
            candidates = self._apply_governor_filter(candidates, segments, report)
            if not candidates:
                report.budget = self._budget_payload(active_budget)
                report.seconds_total = time.perf_counter() - started
                return segments, report

        by_id: dict[int, MicroRescueDecision] = {}
        for idx, candidate in enumerate(candidates):
            segment = self._find_segment(segments, candidate.segment_id)
            if segment is None:
                decision = self._skipped_decision(candidate, "segment_not_found")
                by_id[candidate.segment_id] = decision
                report.skipped += 1
                report.items.append(decision.to_dict())
                continue

            repair_context = None
            if self.repair_coordinator is not None:
                repair_context = self._authorize_unified_slice_repair(
                    segment=segment,
                    candidate=candidate,
                    policy=policy,
                )
                if repair_context is None:
                    decision = self._skipped_decision(candidate, "global_repair_budget_exhausted")
                    by_id[candidate.segment_id] = decision
                    report.skipped += 1
                    report.skipped_due_to_budget += 1
                    report.items.append(decision.to_dict())
                    continue
            else:
                if not active_budget.allow(candidate.duration):
                    decision = self._skipped_decision(candidate, "micro_rescue_budget_exhausted")
                    by_id[candidate.segment_id] = decision
                    report.skipped += 1
                    report.skipped_due_to_budget += 1
                    report.items.append(decision.to_dict())
                    self._mark_remaining_skipped_due_to_budget(
                        candidates[idx + 1 :], by_id, report, "micro_rescue_budget_exhausted"
                    )
                    break

                if not active_budget.check_wall_time(0.0):
                    decision = self._skipped_decision(candidate, "micro_rescue_wall_time_budget_exhausted")
                    by_id[candidate.segment_id] = decision
                    report.skipped += 1
                    report.skipped_due_to_budget += 1
                    report.items.append(decision.to_dict())
                    self._mark_remaining_skipped_due_to_budget(
                        candidates[idx + 1 :], by_id, report, "micro_rescue_wall_time_budget_exhausted"
                    )
                    break

            attempt_started = time.perf_counter()
            decision = self._attempt_rescue(
                audio=audio,
                audio_slicer=audio_slicer,
                sample_rate=sample_rate,
                segment=segment,
                candidate=candidate,
                policy=policy,
                repair_context=repair_context,
            )
            attempt_wall_seconds = time.perf_counter() - attempt_started
            if self.repair_coordinator is None:
                active_budget.consume(candidate.duration, wall_seconds=attempt_wall_seconds)

            report.attempted += 1
            # ``inference_seconds`` tracks native ASR work only.  A completed
            # slice can be restored from durable repair state without another
            # model call; do not turn the tiny orchestration overhead of that
            # replay into apparent inference time.
            report.inference_seconds += max(0.0, decision.inference_seconds)
            by_id[candidate.segment_id] = decision

            match decision.status:
                case "improved":
                    report.replaced += 1
                case "dropped":
                    report.dropped += 1
                case "rejected":
                    report.rejected += 1
                case _:
                    report.skipped += 1
            report.items.append(decision.to_dict())

            if active_budget.wall_exhausted:
                self.logger.info(
                    "Micro-rescue wall budget exhausted after segment %s: used_wall=%.3fs limit=%.3fs",
                    candidate.segment_id,
                    active_budget.used_wall_seconds,
                    active_budget.max_wall_seconds,
                )
                self._mark_remaining_skipped_due_to_budget(
                    candidates[idx + 1 :],
                    by_id,
                    report,
                    "micro_rescue_wall_time_budget_exhausted_after_attempt",
                )
                break

        updated: list[TranscriptSegment] = []
        for segment in segments:
            decision = by_id.get(segment.id)
            if decision is None:
                updated.append(segment)
                continue
            if decision.status == "dropped":
                continue
            if decision.status == "improved" and decision.rescue_text:
                updated.append(self._replace_text_preserving_time(segment, decision))
            elif decision.status == "skipped":
                # Skipped candidates remain reviewable without adding a rejection flag.
                updated.append(segment)
            else:
                segment.quality_flags = sorted(set(segment.quality_flags + ["micro_rescue_rejected"]))
                updated.append(segment)

        for new_id, segment in enumerate(updated, start=1):
            segment.id = new_id

        report.budget = self._budget_payload(active_budget)
        report.seconds_total = time.perf_counter() - started
        return updated, report

    def _budget_payload(self, fallback: MicroRescueBudget) -> dict[str, object]:
        return (
            self.repair_coordinator.budget.to_dict()
            if self.repair_coordinator is not None
            else fallback.to_dict()
        )

    def _select_candidates(
        self,
        segments: list[TranscriptSegment],
        policy: TargetLanguagePolicy,
        budget: MicroRescueBudget,
    ) -> list[MicroRescueCandidate]:
        candidates: list[MicroRescueCandidate] = []
        for segment in segments:
            candidate = evaluate_micro_rescue_candidate(
                segment,
                policy,
                max_segment_seconds=budget.max_segment_seconds,
            )
            if candidate is not None and candidate.risk_score >= self.NORMAL_MIN_RISK_SCORE:
                candidates.append(candidate)
        candidates.sort(key=lambda item: (item.risk_score, -item.duration), reverse=True)
        return candidates[: max(0, budget.max_rescues_per_job)]

    def _apply_governor_filter(
        self,
        candidates: list[MicroRescueCandidate],
        segments: list[TranscriptSegment],
        report: MicroRescueReport,
    ) -> list[MicroRescueCandidate]:
        """When ASR is already slow, spend at most one rescue on extreme risk."""

        extreme: list[MicroRescueCandidate] = []
        for candidate in candidates:
            segment = self._find_segment(segments, candidate.segment_id)
            if segment is not None and self._is_extreme_candidate(candidate, segment):
                extreme.append(candidate)
            else:
                decision = self._skipped_decision(candidate, "rtf_governor_active_non_extreme_candidate")
                report.skipped += 1
                report.skipped_due_to_budget += 1
                report.items.append(decision.to_dict())

        if not extreme:
            self.logger.info(
                "Micro-rescue skipped: RTF governor active and no extreme candidates were found."
            )
            return []

        extreme.sort(key=lambda item: (item.risk_score, -item.duration), reverse=True)
        if len(extreme) > 1:
            for candidate in extreme[1:]:
                decision = self._skipped_decision(candidate, "rtf_governor_active_one_candidate_limit")
                report.skipped += 1
                report.skipped_due_to_budget += 1
                report.items.append(decision.to_dict())
        self.logger.info("Micro-rescue governor mode: allowing one extreme candidate only.")
        return extreme[:1]

    @staticmethod
    def _find_segment(segments: list[TranscriptSegment], segment_id: int) -> TranscriptSegment | None:
        return next((segment for segment in segments if segment.id == segment_id), None)

    @classmethod
    def _is_extreme_candidate(cls, candidate: MicroRescueCandidate, segment: TranscriptSegment) -> bool:
        flags = set(segment.quality_flags)
        if "silence_drop_candidate" in flags or "possible_no_speech_hallucination" in flags:
            return True
        if candidate.risk_score >= cls.GOVERNOR_MIN_RISK_SCORE:
            return True
        no_speech = segment.no_speech_prob or 0.0
        avg = segment.avg_logprob if segment.avg_logprob is not None else 0.0
        return (
            no_speech >= cls.GOVERNOR_HIGH_NO_SPEECH_THRESHOLD
            and avg <= -0.9
            and candidate.dominant_script is not None
        )

    @staticmethod
    def _skipped_decision(candidate: MicroRescueCandidate, reason: str) -> MicroRescueDecision:
        return MicroRescueDecision(
            segment_id=candidate.segment_id,
            status="skipped",
            original_text=candidate.text,
            reason=reason,
            candidate=candidate,
        )

    def _mark_remaining_skipped_due_to_budget(
        self,
        remaining: list[MicroRescueCandidate],
        by_id: dict[int, MicroRescueDecision],
        report: MicroRescueReport,
        reason: str,
    ) -> None:
        for candidate in remaining:
            if candidate.segment_id in by_id:
                continue
            decision = self._skipped_decision(candidate, reason)
            by_id[candidate.segment_id] = decision
            report.skipped += 1
            report.skipped_due_to_budget += 1
            report.items.append(decision.to_dict())

    def _authorize_unified_slice_repair(
        self,
        *,
        segment: TranscriptSegment,
        candidate: MicroRescueCandidate,
        policy: TargetLanguagePolicy,
    ) -> _UnifiedSliceRepairContext | None:
        if self.repair_coordinator is None:
            return None
        local_speech_seconds = self._candidate_speech_seconds(segment, candidate)
        features = ChunkQualityAudioFeatures(
            chunk_index=0,
            total_chunks=1,
            chunk_start=segment.start,
            chunk_duration=segment.duration,
            speech_window_count=int(local_speech_seconds >= 0.18),
            speech_duration=local_speech_seconds,
            expected_language=policy.file_language,
            detected_language=candidate.detected_language,
            language_probability=candidate.language_probability,
            source="merged_segment",
        )
        baseline_segment = replace(
            segment,
            quality_flags=list(
                dict.fromkeys([*segment.quality_flags, "micro_rescue_candidate"])
            ),
        )
        original_decision = evaluate_chunk_quality([baseline_segment], features)
        original_candidate = self.repair_coordinator.create_candidate(
            chunk_id=f"segment:{segment.id}",
            action=RepairAction.BASELINE_EVALUATION,
            parent_candidate_id=None,
            reason=RepairReason.LOCALIZED_DEFECT,
            segments=[baseline_segment],
            decision=original_decision,
            features=features,
            language=candidate.detected_language,
            language_probability=candidate.language_probability,
            decode_options={"strategy_name": "merged_segment_baseline"},
            processing_seconds=0.0,
            extra_audio_seconds=0.0,
            attempt_index=1,
            strategy_name="merged_segment_baseline",
        )
        repair = self.execution_plan.repair if self.execution_plan is not None else None
        before = repair.micro_rescue_padding_before_seconds if repair is not None else 0.25
        after = repair.micro_rescue_padding_after_seconds if repair is not None else 0.35
        instruction, authorization = self.repair_coordinator.authorize_slice(
            candidate=original_candidate,
            audio_start=max(0.0, segment.start - before),
            audio_end=segment.end + after,
            beam_size=self._rescue_beam_size(candidate),
            best_of=self._rescue_best_of(candidate),
        )
        if instruction is None:
            return None
        if (
            not authorization.allowed
            and authorization.blocked_reason == "already_completed"
            and authorization.existing_candidate_id is not None
        ):
            reused = self.repair_coordinator.candidate_by_id(
                authorization.existing_candidate_id
            )
            if reused is None:
                raise RuntimeError(
                    "Repair resume state referenced a missing slice candidate."
                )
            return _UnifiedSliceRepairContext(
                original_candidate=original_candidate,
                instruction=instruction,
                authorization=authorization,
                reused_candidate=reused,
            )
        if not authorization.allowed or authorization.reservation is None:
            return None
        return _UnifiedSliceRepairContext(
            original_candidate=original_candidate,
            instruction=instruction,
            authorization=authorization,
        )

    def _attempt_rescue(
        self,
        *,
        audio: np.ndarray | None,
        sample_rate: int,
        segment: TranscriptSegment,
        candidate: MicroRescueCandidate,
        policy: TargetLanguagePolicy,
        repair_context: _UnifiedSliceRepairContext | None = None,
        audio_slicer: Callable[[float, float], np.ndarray] | None = None,
    ) -> MicroRescueDecision:
        repair = self.execution_plan.repair if self.execution_plan is not None else None
        padding_before = (
            repair.micro_rescue_padding_before_seconds
            if repair is not None
            else float(getattr(self.config, "realtime_micro_rescue_padding_before_seconds", 0.25) or 0.25)
        )
        padding_after = (
            repair.micro_rescue_padding_after_seconds
            if repair is not None
            else float(getattr(self.config, "realtime_micro_rescue_padding_after_seconds", 0.35) or 0.35)
        )
        rescue_start = max(0.0, segment.start - padding_before)
        rescue_end = segment.end + padding_after
        rescue_duration = max(0.25, rescue_end - rescue_start)
        inference_started = time.perf_counter()

        decision = MicroRescueDecision(
            segment_id=segment.id,
            status="rejected",
            original_text=segment.text,
            reason="not_better",
            original_avg_logprob=segment.avg_logprob,
            original_no_speech_prob=segment.no_speech_prob,
            candidate=candidate,
        )

        if repair_context is not None and repair_context.reused_candidate is not None:
            return self._decision_from_unified_candidates(
                segment=segment,
                hallucination_candidate=candidate,
                decision=decision,
                original_candidate=repair_context.original_candidate,
                rescue_candidate=repair_context.reused_candidate,
                reused=True,
            )

        try:
            if self.repair_coordinator is not None and repair_context is not None:
                self.repair_coordinator.ensure_not_cancelled()
            if audio_slicer is not None:
                audio_slice = audio_slicer(rescue_start, rescue_duration)
            elif audio is not None:
                audio_slice = slice_audio_array(
                    audio,
                    start_seconds=rescue_start,
                    duration_seconds=rescue_duration,
                    sample_rate=sample_rate,
                )
            else:
                raise RuntimeError("Micro-rescue audio source is unavailable.")
            if self.repair_coordinator is not None and repair_context is not None:
                self.repair_coordinator.ensure_not_cancelled()
            rescue_options = ASRDecodeOptions(
                strategy_name=(
                    "cpu_hallucination_safe_rescue_v2"
                    if candidate.kind == "hallucination_safe"
                    else "micro_rescue_language_locked"
                ),
                temperature=(
                    repair.micro_rescue_temperature
                    if repair is not None
                    else float(
                        getattr(self.config, "realtime_micro_rescue_temperature", 0.0)
                        or 0.0
                    )
                ),
                beam_size=max(1, self._rescue_beam_size(candidate)),
                best_of=max(1, self._rescue_best_of(candidate)),
                patience=1.0,
                condition_on_previous_text=False,
                initial_prompt=None,
                vad_filter=False,
                language=policy.file_language,
            )
            rescue_segments, rescue_language, rescue_probability, stats = self.engine.transcribe_chunk(
                audio_slice,
                chunk_start_seconds=rescue_start,
                drop_overlap_before=0.0,
                decode_options=rescue_options,
            )
            decision.inference_seconds = float(
                stats.get("inference_seconds", 0.0) or (time.perf_counter() - inference_started)
            )
            decision.rescue_language = rescue_language
            decision.rescue_language_probability = rescue_probability

            rescue_segments = normalize_segments_text(rescue_segments)
            rescue_segments = add_quality_flags(rescue_segments)
            rescue_segments = [item for item in rescue_segments if item.text and item.text.strip()]
            if candidate.kind == "hallucination_safe":
                rescue_segments = self._segments_overlapping_target(rescue_segments, segment)

            rescue_text = " ".join(item.text.strip() for item in rescue_segments if item.text.strip()).strip()
            decision.rescue_text = rescue_text or None

            rescue_decision = evaluate_chunk_quality(
                rescue_segments,
                ChunkQualityAudioFeatures(
                    chunk_index=0,
                    total_chunks=1,
                    chunk_start=rescue_start,
                    chunk_duration=rescue_duration,
                    speech_window_count=int(
                        self._candidate_speech_seconds(segment, candidate) >= 0.18
                    ),
                    speech_duration=self._candidate_speech_seconds(segment, candidate),
                    expected_language=policy.file_language,
                    detected_language=rescue_language,
                    language_probability=rescue_probability,
                    source="micro_rescue",
                ),
            )

            rescue_avg = rescue_decision.avg_logprob
            rescue_no_speech = rescue_decision.no_speech_prob
            decision.rescue_avg_logprob = rescue_avg
            decision.rescue_no_speech_prob = rescue_no_speech

            if self.repair_coordinator is not None and repair_context is not None:
                original_candidate = repair_context.original_candidate
                instruction = repair_context.instruction
                authorization = repair_context.authorization
                if authorization.reservation is None:
                    raise RuntimeError("Slice repair authorization has no reservation.")
                local_speech_seconds = self._candidate_speech_seconds(segment, candidate)
                rescue_candidate = self.repair_coordinator.create_candidate(
                    chunk_id=f"segment:{segment.id}",
                    action=RepairAction.SLICE_REPAIR,
                    parent_candidate_id=original_candidate.candidate_id,
                    reason=instruction.reason,
                    segments=rescue_segments,
                    decision=rescue_decision,
                    features=ChunkQualityAudioFeatures(
                        chunk_index=0,
                        total_chunks=1,
                        chunk_start=rescue_start,
                        chunk_duration=rescue_duration,
                        speech_window_count=int(local_speech_seconds >= 0.18),
                        speech_duration=local_speech_seconds,
                        expected_language=policy.file_language,
                        detected_language=rescue_language,
                        language_probability=rescue_probability,
                        source="slice_repair",
                    ),
                    language=rescue_language,
                    language_probability=rescue_probability,
                    decode_options=rescue_options.to_dict(),
                    processing_seconds=decision.inference_seconds,
                    extra_audio_seconds=rescue_duration,
                    attempt_index=2,
                    strategy_name=rescue_options.strategy_name,
                )
                self.repair_coordinator.commit_attempt(
                    reservation=authorization.reservation,
                    candidate=rescue_candidate,
                    wall_seconds=time.perf_counter() - inference_started,
                    instruction=instruction,
                )
                decision = self._decision_from_unified_candidates(
                    segment=segment,
                    hallucination_candidate=candidate,
                    decision=decision,
                    original_candidate=original_candidate,
                    rescue_candidate=rescue_candidate,
                )
            elif not rescue_segments or not rescue_text:
                if self._is_probable_silence_hallucination(segment, candidate):
                    decision.status = "dropped"
                    decision.reason = "empty_rescue_confirmed_probable_silence_hallucination"
                else:
                    decision.status = "rejected"
                    decision.reason = "empty_rescue_result"
            elif self._accept_rescue(
                segment,
                rescue_text,
                rescue_avg,
                rescue_no_speech,
                rescue_language,
                policy,
                rescue_decision.score,
            ):
                decision.status = "improved"
                decision.reason = "language_locked_rescue_improved_quality"
            else:
                decision.status = "rejected"
                decision.reason = "rescue_not_clearly_better"
            return decision
        except (RepairStatePersistenceError, PipelineCancelledError, PipelineOwnershipLostError):
            raise
        except RepairCancelledError:
            if (
                repair_context is not None
                and repair_context.authorization.reservation is not None
                and self.repair_coordinator is not None
                and self.repair_coordinator.budget.is_pending(
                    repair_context.authorization.reservation
                )
            ):
                self.repair_coordinator.rollback_attempt(
                    reservation=repair_context.authorization.reservation,
                    explanation="Slice repair reservation released after cancellation.",
                )
            raise
        except Exception as exc:
            if self.repair_coordinator is not None and repair_context is not None:
                authorization = repair_context.authorization
                if (
                    authorization.reservation is not None
                    and self.repair_coordinator.budget.is_pending(authorization.reservation)
                ):
                    self.repair_coordinator.rollback_attempt(
                        reservation=authorization.reservation,
                        explanation=f"Slice repair failed: {type(exc).__name__}: {exc}",
                    )
            if isinstance(exc, ResourceUnavailableError):
                raise
            decision.inference_seconds = time.perf_counter() - inference_started
            decision.status = "rejected"
            decision.reason = f"micro_rescue_failed: {exc}"
            self.logger.debug("Micro-rescue failed for segment %s", segment.id, exc_info=True)
            return decision

    def _rescue_beam_size(self, candidate: MicroRescueCandidate) -> int:
        if candidate.kind == "hallucination_safe" and self.execution_plan is not None:
            cpu_fast = self.execution_plan.cpu_fast_path
            if cpu_fast is not None and cpu_fast.enabled:
                return max(1, cpu_fast.retry_beam_size)
        if self.execution_plan is not None:
            return max(1, self.execution_plan.repair.micro_rescue_beam_size)
        return max(
            1,
            int(getattr(self.config, "realtime_micro_rescue_beam_size", 2) or 2),
        )

    def _rescue_best_of(self, candidate: MicroRescueCandidate) -> int:
        if candidate.kind == "hallucination_safe" and self.execution_plan is not None:
            cpu_fast = self.execution_plan.cpu_fast_path
            if cpu_fast is not None and cpu_fast.enabled:
                return max(1, cpu_fast.retry_best_of)
        if self.execution_plan is not None:
            return max(1, self.execution_plan.repair.micro_rescue_best_of)
        return max(
            1,
            int(getattr(self.config, "realtime_micro_rescue_best_of", 1) or 1),
        )

    @staticmethod
    def _candidate_speech_seconds(
        segment: TranscriptSegment,
        candidate: MicroRescueCandidate,
    ) -> float:
        if candidate.vad_overlap_seconds is not None:
            return min(segment.duration, max(0.0, candidate.vad_overlap_seconds))
        if candidate.vad_overlap_ratio is not None:
            return min(
                segment.duration,
                max(0.0, segment.duration * candidate.vad_overlap_ratio),
            )
        return max(0.0, segment.duration)

    @staticmethod
    def _segments_overlapping_target(
        rescue_segments: list[TranscriptSegment],
        target: TranscriptSegment,
    ) -> list[TranscriptSegment]:
        selected: list[TranscriptSegment] = []
        for segment in rescue_segments:
            overlap = max(
                0.0,
                min(segment.end, target.end) - max(segment.start, target.start),
            )
            midpoint = segment.start + segment.duration / 2.0
            if overlap >= 0.12 or target.start <= midpoint <= target.end:
                selected.append(segment)
        return selected

    def _decision_from_unified_candidates(
        self,
        *,
        segment: TranscriptSegment,
        hallucination_candidate: MicroRescueCandidate,
        decision: MicroRescueDecision,
        original_candidate: RepairCandidate,
        rescue_candidate: RepairCandidate,
        reused: bool = False,
    ) -> MicroRescueDecision:
        if self.repair_coordinator is None:
            raise RuntimeError("Unified repair selection requires a coordinator.")
        selection = self.repair_coordinator.select(
            chunk_id=f"segment:{segment.id}",
            candidates=[original_candidate, rescue_candidate],
            silence_consensus_context=(
                SilenceConsensusContext(
                    detector_version="cpu-hallucination-guard-v1",
                    risk_score=hallucination_candidate.risk_score,
                    vad_overlap_seconds=hallucination_candidate.vad_overlap_seconds,
                    vad_overlap_ratio=hallucination_candidate.vad_overlap_ratio,
                    chunk_tail_distance_seconds=(
                        hallucination_candidate.chunk_tail_distance_seconds
                    ),
                    known_pattern=hallucination_candidate.known_pattern,
                )
                if hallucination_candidate.kind == "hallucination_safe"
                else None
            ),
        )
        rescue_text = " ".join(
            item.text.strip() for item in rescue_candidate.segments if item.text.strip()
        ).strip()
        decision.rescue_text = rescue_text or None
        decision.rescue_avg_logprob = rescue_candidate.evidence.avg_logprob
        decision.rescue_no_speech_prob = rescue_candidate.evidence.no_speech_probability
        decision.rescue_language = rescue_candidate.language
        decision.rescue_language_probability = rescue_candidate.language_probability
        decision.inference_seconds = 0.0 if reused else rescue_candidate.processing_seconds
        if selection.final_outcome is RepairOutcome.CONFIRMED_SILENCE:
            decision.status = "dropped"
            consensus = "consensus_silence" in selection.improvement_signals or (
                "equivalent_independent_retry" in selection.improvement_signals
            )
            if consensus:
                decision.reason = (
                    "unified_repair_reused_consensus_silence"
                    if reused
                    else "unified_repair_consensus_silence"
                )
            else:
                decision.reason = (
                    "unified_repair_reused_confirmed_silence"
                    if reused
                    else "unified_repair_confirmed_silence"
                )
        elif selection.selected.candidate_id == rescue_candidate.candidate_id:
            if selection.final_outcome is RepairOutcome.ACCEPTED and rescue_text:
                decision.status = "improved"
                decision.reason = (
                    "unified_repair_reused_slice_candidate"
                    if reused
                    else "unified_repair_selected_slice_candidate"
                )
            else:
                decision.status = "rejected"
                decision.reason = "unified_repair_selected_empty_nonterminal_candidate"
        else:
            decision.status = "rejected"
            decision.reason = "unified_repair_kept_original_candidate"
        return decision

    def _accept_rescue(
        self,
        original: TranscriptSegment,
        rescue_text: str,
        rescue_avg_logprob: float | None,
        rescue_no_speech_prob: float | None,
        rescue_language: str | None,
        policy: TargetLanguagePolicy,
        rescue_score: int,
    ) -> bool:
        if not rescue_text.strip():
            return False

        rescue_script = dominant_script(rescue_text)
        if policy.expected_scripts and rescue_script and rescue_script not in set(policy.expected_scripts):
            return False

        if (
            policy.file_language
            and rescue_language
            and rescue_language.lower() not in {policy.file_language.lower(), "auto"}
        ):
            return False

        original_avg = original.avg_logprob
        original_no_speech = original.no_speech_prob
        avg_better = rescue_avg_logprob is not None and (
            original_avg is None or rescue_avg_logprob >= original_avg + 0.05
        )
        silence_better = rescue_no_speech_prob is not None and (
            original_no_speech is None or rescue_no_speech_prob <= original_no_speech - 0.03
        )

        original_risk = segment_risk_score(original)
        score_improvement = rescue_score - max(0, 100 - original_risk)
        min_score_improvement = max(
            0,
            self.execution_plan.repair.micro_rescue_min_score_improvement
            if self.execution_plan is not None
            else int(getattr(self.config, "realtime_micro_rescue_min_score_improvement", 8) or 8),
        )

        return (
            avg_better
            and silence_better
            and (score_improvement >= min_score_improvement or original_risk >= 9)
        )

    @staticmethod
    def _is_probable_silence_hallucination(
        segment: TranscriptSegment, candidate: MicroRescueCandidate
    ) -> bool:
        if candidate.kind == "hallucination_safe":
            low_vad = (
                candidate.vad_overlap_ratio is not None
                and candidate.vad_overlap_ratio <= 0.15
            )
            return bool(
                low_vad
                and (
                    candidate.known_pattern is not None
                    or (segment.no_speech_prob or 0.0) >= 0.72
                )
            )
        flags = set(segment.quality_flags)
        if "silence_drop_candidate" in flags or "possible_no_speech_hallucination" in flags:
            return True
        if (
            segment.no_speech_prob is not None
            and segment.no_speech_prob >= 0.62
            and segment.avg_logprob is not None
            and segment.avg_logprob < -0.9
        ):
            return True
        return candidate.risk_score >= 14 and (segment.no_speech_prob or 0.0) >= 0.55

    @staticmethod
    def _replace_text_preserving_time(
        segment: TranscriptSegment, decision: MicroRescueDecision
    ) -> TranscriptSegment:
        replacement = replace(
            segment,
            text=decision.rescue_text or segment.text,
            avg_logprob=decision.rescue_avg_logprob
            if decision.rescue_avg_logprob is not None
            else segment.avg_logprob,
            no_speech_prob=decision.rescue_no_speech_prob
            if decision.rescue_no_speech_prob is not None
            else segment.no_speech_prob,
            words=[],
        )
        replacement.quality_flags = sorted(
            (
                set(segment.quality_flags)
                - {
                    "language_drift_risk",
                    "orchestrator_review",
                    "micro_rescue_candidate",
                    "micro_rescue_rejected",
                    "cpu_hallucination_rescue_candidate",
                    "possible_no_speech_hallucination",
                    "silence_drop_candidate",
                }
            )
            | {"micro_rescue_improved"}
        )
        return replacement
