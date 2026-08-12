from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

from app.core.models import ASRAttemptResult, ChunkQualityAudioFeatures, QualityDecision, TranscriptSegment
from app.pipeline.errors import PipelineCancelledError
from app.planning import ResolvedExecutionPlan
from app.repair.budget import UnifiedRepairBudget
from app.repair.comparator import RepairCandidateComparator
from app.repair.contracts import (
    RepairAction,
    RepairAuthorization,
    RepairBudgetLimits,
    RepairCandidate,
    RepairDisposition,
    RepairInstruction,
    RepairOutcome,
    RepairPolicyDecision,
    RepairReason,
    RepairReport,
    RepairReservation,
    RepairSelection,
)
from app.repair.equivalence import (
    COMPARATOR_VERSION,
    CandidateEquivalence,
    classify_candidate_difference,
)
from app.repair.evidence import (
    EVIDENCE_VERSION,
    build_repair_evidence,
    classify_repair_outcome,
    infer_repair_reasons,
)
from app.repair.ledger import RepairLedger
from app.repair.policy import RepairPolicy
from app.repair.repetition import DETECTOR_VERSION
from app.repair.report import summarize_policy_decisions
from app.repair.silence_consensus import (
    SilenceConsensusContext,
    SilenceConsensusVerdict,
    consensus_selection,
    evaluate_silence_consensus,
)


class RepairCancelledError(RuntimeError):
    """Raised when durable job state requests repair cancellation."""


class RepairStatePersistenceError(RuntimeError):
    """Raised after an in-memory repair transition could not be persisted."""


class RepairCoordinator:
    """Single authority for every non-primary ASR call in one job run."""

    def __init__(
        self,
        *,
        execution_plan: ResolvedExecutionPlan,
        cancellation_check: Callable[[], bool] | None = None,
        state_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.execution_plan = execution_plan
        self.policy = RepairPolicy()
        self.comparator = RepairCandidateComparator()
        self.ledger = RepairLedger()
        self.cancellation_check = cancellation_check
        self.state_callback = state_callback
        repair = execution_plan.repair
        max_chunk_repairs = max(0, repair.max_chunk_retries_per_job)
        max_slice_repairs = max(0, repair.max_slice_repairs)
        max_language_retries = max(0, getattr(repair, "max_language_retries", 1))
        max_attempts_per_job = max(
            0,
            getattr(
                repair,
                "max_total_repair_attempts",
                max_chunk_repairs + max_slice_repairs + max_language_retries,
            ),
        )
        self.budget = UnifiedRepairBudget(
            RepairBudgetLimits(
                max_chunk_repairs=max_chunk_repairs,
                max_slice_repairs=max_slice_repairs,
                max_language_retries=max_language_retries,
                max_attempts_per_chunk=max(1, repair.max_chunk_retries_per_chunk),
                max_attempts_per_job=max_attempts_per_job,
                max_extra_audio_seconds=max(0.0, repair.max_extra_decode_seconds),
                max_wall_seconds=max(0.0, repair.max_repair_wall_seconds),
            )
        )
        self._completed_candidate_ids: set[str] = set()
        self._candidate_actions: dict[str, RepairAction] = {}
        self._accepted_candidates: dict[str, str] = {}
        self._accepted_outcomes: dict[str, RepairOutcome] = {}
        self._candidates: dict[str, RepairCandidate] = {}
        self._candidate_summaries: dict[str, dict[str, Any]] = {}
        self._instruction_results: dict[str, str] = {}
        self._reservation_instruction_ids: dict[str, str] = {}
        self._primary_count = 0
        self._candidate_count = 0
        self._policy_decisions: dict[str, RepairPolicyDecision] = {}
        self._selection_diagnostics: dict[str, dict[str, Any]] = {}

    @property
    def policy_version(self) -> str:
        return self.policy.VERSION

    def create_candidate(
        self,
        *,
        chunk_id: str,
        action: RepairAction,
        parent_candidate_id: str | None,
        reason: RepairReason,
        segments: list[TranscriptSegment] | tuple[TranscriptSegment, ...],
        decision: QualityDecision,
        features: ChunkQualityAudioFeatures,
        language: str | None,
        language_probability: float | None,
        decode_options: dict[str, Any],
        processing_seconds: float,
        extra_audio_seconds: float,
        attempt_index: int,
        strategy_name: str,
    ) -> RepairCandidate:
        evidence = build_repair_evidence(segments, decision, features)
        reasons = infer_repair_reasons(evidence, decision)
        selected_reason = reason if reason is not RepairReason.NONE else reasons[0]
        outcome = classify_repair_outcome(evidence, decision)
        candidate_id = _candidate_id(
            chunk_id=chunk_id,
            action=action,
            parent_candidate_id=parent_candidate_id,
            strategy_name=strategy_name,
            attempt_index=attempt_index,
            segments=segments,
            evidence=evidence.to_dict(),
            decode_options=decode_options,
        )
        candidate = RepairCandidate(
            candidate_id=candidate_id,
            parent_candidate_id=parent_candidate_id,
            chunk_id=chunk_id,
            action=action,
            reason=selected_reason,
            outcome=outcome,
            audio_start=features.chunk_start,
            audio_end=features.chunk_start + max(0.0, features.chunk_duration),
            model_identity=self.execution_plan.model.identity,
            decode_options_hash=_hash_payload(decode_options),
            language=language,
            language_probability=language_probability,
            segments=tuple(segments),
            evidence=evidence,
            processing_seconds=max(0.0, processing_seconds),
            extra_audio_seconds=max(0.0, extra_audio_seconds),
            attempt_index=attempt_index,
            strategy_name=strategy_name,
        )
        existing = self._candidates.get(candidate.candidate_id)
        if existing is not None:
            if existing != candidate:
                raise RuntimeError(f"Repair candidate hash collision for {candidate.candidate_id}.")
            return existing
        if action in {RepairAction.PRIMARY_DECODE, RepairAction.BASELINE_EVALUATION}:
            self._register_completed_candidate(candidate)
        return candidate

    def candidate_from_attempt(
        self,
        *,
        chunk_id: str,
        attempt: ASRAttemptResult,
        features: ChunkQualityAudioFeatures,
        action: RepairAction,
        parent_candidate_id: str | None,
        reason: RepairReason = RepairReason.NONE,
        decode_options: dict[str, Any] | None = None,
    ) -> RepairCandidate:
        return self.create_candidate(
            chunk_id=chunk_id,
            action=action,
            parent_candidate_id=parent_candidate_id,
            reason=reason,
            segments=attempt.segments,
            decision=attempt.decision,
            features=features,
            language=attempt.detected_language,
            language_probability=attempt.language_probability,
            decode_options=decode_options or {"strategy_name": attempt.strategy_name},
            processing_seconds=float(attempt.stats.get("inference_seconds", 0.0) or 0.0),
            extra_audio_seconds=0.0 if action is RepairAction.PRIMARY_DECODE else features.chunk_duration,
            attempt_index=attempt.attempt_index,
            strategy_name=attempt.strategy_name,
        )

    def chunk_instructions(
        self,
        candidate: RepairCandidate,
        *,
        internal_vad_allowed: bool,
        retry_beam_size: int,
        retry_best_of: int,
        initial_prompt: str | None,
    ) -> tuple[RepairInstruction, ...]:
        existing = self._policy_decisions.get(candidate.chunk_id)
        if existing is not None:
            if existing.candidate_id != candidate.candidate_id:
                raise RuntimeError(
                    f"Repair policy decision for {candidate.chunk_id} references another candidate."
                )
            instruction = self.policy.instruction_for_decision(
                candidate=candidate,
                decision=existing,
                internal_vad_allowed=internal_vad_allowed,
                retry_beam_size=retry_beam_size,
                retry_best_of=retry_best_of,
                initial_prompt=initial_prompt,
            )
            return () if instruction is None else (instruction,)

        decision, instructions = self.policy.build_chunk_plan(
            candidate,
            max_chunk_repairs=max(0, self.execution_plan.repair.max_chunk_retries_per_chunk),
            internal_vad_allowed=internal_vad_allowed,
            retry_beam_size=retry_beam_size,
            retry_best_of=retry_best_of,
            initial_prompt=initial_prompt,
            remaining_job_retries=self.budget.remaining_job_retries,
            max_job_retries=self.budget.limits.max_attempts_per_job,
        )
        self._policy_decisions[candidate.chunk_id] = decision
        self._notify_state_changed()
        return instructions

    def authorize(
        self,
        instruction: RepairInstruction,
        *,
        speed_governor_active: bool = False,
    ) -> RepairAuthorization:
        self.ensure_not_cancelled()
        existing_candidate_id = self._instruction_results.get(instruction.instruction_id)
        if existing_candidate_id is not None:
            return RepairAuthorization(
                allowed=False,
                blocked_reason="already_completed",
                existing_candidate_id=existing_candidate_id,
            )
        if speed_governor_active:
            snapshot = self.budget.snapshot()
            self.ledger.append(
                chunk_id=instruction.chunk_id,
                action=instruction.action,
                reason=instruction.reason,
                candidate_id=None,
                parent_candidate_id=instruction.parent_candidate_id,
                budget_before=snapshot,
                budget_after=snapshot,
                accepted=False,
                outcome=RepairOutcome.BUDGET_EXHAUSTED,
                explanation="Repair blocked because the runtime RTF governor is active.",
            )
            self._notify_state_changed()
            return RepairAuthorization(allowed=False, blocked_reason="rtf_governor_active")
        expected_wall_seconds = (
            instruction.audio_seconds
            * max(0.0, self.execution_plan.repair.target_rtf)
            * max(1.0, self.execution_plan.repair.rtf_governor_multiplier)
        )
        authorization = self.budget.try_reserve(
            chunk_id=instruction.chunk_id,
            action=instruction.action,
            reason=instruction.reason,
            audio_seconds=instruction.audio_seconds,
            expected_wall_seconds=expected_wall_seconds,
        )
        if authorization.allowed and authorization.reservation is not None:
            self._reservation_instruction_ids[authorization.reservation.reservation_id] = (
                instruction.instruction_id
            )
        if not authorization.allowed:
            snapshot = self.budget.snapshot()
            self.ledger.append(
                chunk_id=instruction.chunk_id,
                action=instruction.action,
                reason=instruction.reason,
                candidate_id=None,
                parent_candidate_id=instruction.parent_candidate_id,
                budget_before=snapshot,
                budget_after=snapshot,
                accepted=False,
                outcome=RepairOutcome.BUDGET_EXHAUSTED,
                explanation=f"Repair blocked by global budget: {authorization.blocked_reason}.",
            )
            self._notify_state_changed()
        return authorization

    def authorize_slice(
        self,
        *,
        candidate: RepairCandidate,
        audio_start: float,
        audio_end: float,
        beam_size: int | None = None,
        best_of: int | None = None,
    ) -> tuple[RepairInstruction | None, RepairAuthorization]:
        self.ensure_not_cancelled()
        decision = self._policy_decisions.get(candidate.chunk_id)
        if decision is None:
            decision = self.policy.decide(
                candidate,
                remaining_job_retries=self.budget.remaining_job_retries,
                max_job_retries=self.budget.limits.max_attempts_per_job,
            )
            self._policy_decisions[candidate.chunk_id] = decision
            self._notify_state_changed()
        elif decision.candidate_id != candidate.candidate_id:
            raise RuntimeError(
                f"Repair policy decision for {candidate.chunk_id} references another candidate."
            )

        instruction = self.policy.build_slice_instruction(
            candidate=candidate,
            decision=decision,
            audio_start=audio_start,
            audio_end=audio_end,
            beam_size=(
                self.execution_plan.repair.micro_rescue_beam_size
                if beam_size is None
                else max(1, int(beam_size))
            ),
            best_of=(
                self.execution_plan.repair.micro_rescue_best_of
                if best_of is None
                else max(1, int(best_of))
            ),
        )
        if instruction is None:
            return (
                None,
                RepairAuthorization(
                    allowed=False,
                    blocked_reason=f"policy_{decision.reason.value}",
                ),
            )
        return instruction, self.authorize(instruction)

    def commit_attempt(
        self,
        *,
        reservation: RepairReservation,
        candidate: RepairCandidate,
        wall_seconds: float,
        instruction: RepairInstruction | None = None,
    ) -> None:
        self._validate_candidate_registration(candidate)
        after = self.budget.commit(reservation, wall_seconds=wall_seconds)
        self._register_completed_candidate(candidate)
        instruction_id = (
            instruction.instruction_id
            if instruction is not None
            else self._reservation_instruction_ids.get(reservation.reservation_id)
        )
        if instruction_id is not None:
            self._instruction_results[instruction_id] = candidate.candidate_id
        self._reservation_instruction_ids.pop(reservation.reservation_id, None)
        self.ledger.append(
            chunk_id=reservation.chunk_id,
            action=reservation.action,
            reason=reservation.reason,
            candidate_id=candidate.candidate_id,
            parent_candidate_id=candidate.parent_candidate_id,
            budget_before=reservation.budget_before,
            budget_after=after,
            accepted=False,
            outcome=candidate.outcome,
            explanation=f"Executed {candidate.strategy_name}; candidate awaits deterministic comparison.",
        )
        self._notify_state_changed()
        # Cancellation observed after a paid decode must not erase the attempt
        # from the global budget or durable ledger.
        self.ensure_not_cancelled()

    def rollback_attempt(
        self,
        *,
        reservation: RepairReservation,
        explanation: str,
    ) -> None:
        after = self.budget.rollback(reservation)
        self._reservation_instruction_ids.pop(reservation.reservation_id, None)
        self.ledger.append(
            chunk_id=reservation.chunk_id,
            action=reservation.action,
            reason=reservation.reason,
            candidate_id=None,
            parent_candidate_id=None,
            budget_before=reservation.budget_before,
            budget_after=after,
            accepted=False,
            outcome=RepairOutcome.FAILED,
            explanation=explanation,
        )
        self._notify_state_changed()

    def select(
        self,
        *,
        chunk_id: str,
        candidates: list[RepairCandidate],
        silence_consensus_context: SilenceConsensusContext | None = None,
    ) -> RepairSelection:
        self.ensure_not_cancelled()
        uncommitted = [
            candidate.candidate_id
            for candidate in candidates
            if candidate.action
            in {
                RepairAction.CHUNK_RETRY,
                RepairAction.LANGUAGE_RETRY,
                RepairAction.SLICE_REPAIR,
            }
            and candidate.candidate_id not in self._completed_candidate_ids
        ]
        if uncommitted:
            raise RuntimeError(
                "Repair selection received candidates without a committed budget reservation: "
                + ", ".join(sorted(uncommitted))
            )
        accepted_candidate_id = self._accepted_candidates.get(chunk_id)
        if accepted_candidate_id is not None:
            accepted = next(
                (item for item in candidates if item.candidate_id == accepted_candidate_id),
                self._candidates.get(accepted_candidate_id),
            )
            if accepted is None:
                raise RuntimeError(f"Repair selection for {chunk_id!r} references a missing candidate.")
            diagnostic = self._selection_diagnostics.get(chunk_id, {})
            return RepairSelection(
                selected=accepted,
                candidates=tuple(candidates),
                final_outcome=self._accepted_outcomes.get(
                    chunk_id,
                    self._resolve_final_outcome(accepted),
                ),
                explanation="Reused the durable repair selection restored from the ledger.",
                candidate_equivalence=str(
                    diagnostic.get("candidate_equivalence", CandidateEquivalence.EXACT.value)
                ),
                material_improvement=bool(diagnostic.get("material_improvement", False)),
                improvement_signals=tuple(
                    str(item) for item in diagnostic.get("improvement_signals", ())
                ),
            )
        consensus_verdict = self._silence_consensus_verdict(
            candidates=candidates,
            context=silence_consensus_context,
        )
        if consensus_verdict is not None and consensus_verdict.confirmed:
            retry = max(candidates, key=lambda candidate: candidate.attempt_index)
            provisional = consensus_selection(
                retry=retry,
                verdict=consensus_verdict,
                candidates=tuple(candidates),
            )
        else:
            provisional = self.comparator.select(candidates)
        final_outcome = (
            RepairOutcome.CONFIRMED_SILENCE
            if provisional.final_outcome is RepairOutcome.CONFIRMED_SILENCE
            else self._resolve_final_outcome(provisional.selected)
        )
        explanation = provisional.explanation
        if final_outcome is RepairOutcome.REVIEW_REQUIRED and provisional.selected.outcome in {
            RepairOutcome.NEEDS_CHUNK_REPAIR,
            RepairOutcome.NEEDS_SLICE_REPAIR,
            RepairOutcome.NEEDS_LANGUAGE_RETRY,
        }:
            explanation = f"{explanation} Further repair was not justified; human review is required."
        elif final_outcome is RepairOutcome.BUDGET_EXHAUSTED:
            explanation = (
                f"{explanation} Global repair budget was exhausted before a terminal candidate was found."
            )
        selection = RepairSelection(
            selected=provisional.selected,
            candidates=provisional.candidates,
            final_outcome=final_outcome,
            explanation=explanation,
            candidate_equivalence=provisional.candidate_equivalence,
            material_improvement=provisional.material_improvement,
            improvement_signals=provisional.improvement_signals,
        )
        self._selection_diagnostics[chunk_id] = {
            "candidate_equivalence": selection.candidate_equivalence,
            "material_improvement": selection.material_improvement,
            "improvement_signals": list(selection.improvement_signals),
            "selected_candidate_id": selection.selected.candidate_id,
            "final_outcome": selection.final_outcome.value,
            "explanation": selection.explanation,
            "silence_consensus": (
                None if consensus_verdict is None else consensus_verdict.to_dict()
            ),
        }
        self._accepted_candidates[chunk_id] = selection.selected.candidate_id
        self._accepted_outcomes[chunk_id] = final_outcome
        snapshot = self.budget.snapshot()
        self.ledger.append(
            chunk_id=chunk_id,
            action=(
                RepairAction.CONFIRM_SILENCE
                if final_outcome is RepairOutcome.CONFIRMED_SILENCE
                else RepairAction.REVIEW
                if final_outcome in {RepairOutcome.REVIEW_REQUIRED, RepairOutcome.BUDGET_EXHAUSTED}
                else RepairAction.ACCEPT
            ),
            reason=(
                RepairReason.CONFIRMED_SILENCE
                if final_outcome is RepairOutcome.CONFIRMED_SILENCE
                else selection.selected.reason
            ),
            candidate_id=selection.selected.candidate_id,
            parent_candidate_id=selection.selected.parent_candidate_id,
            budget_before=snapshot,
            budget_after=snapshot,
            accepted=True,
            outcome=final_outcome,
            explanation=selection.explanation,
        )
        self._notify_state_changed()
        return selection

    def ensure_not_cancelled(self) -> None:
        if self.cancellation_check is not None and self.cancellation_check():
            raise RepairCancelledError("Repair cancelled by durable job state.")

    def state_dict(self) -> dict[str, Any]:
        payload = self._state_payload()
        payload["state_hash"] = _hash_payload(payload)
        return payload

    def _state_payload(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "comparator_version": COMPARATOR_VERSION,
            "ledger": self.ledger.to_dict(),
            "ledger_hash": self.ledger.hash,
            "budget": self.budget.snapshot().to_dict(),
            "completed_candidate_ids": sorted(self._completed_candidate_ids),
            "accepted_candidates": dict(sorted(self._accepted_candidates.items())),
            "accepted_outcomes": {key: value.value for key, value in sorted(self._accepted_outcomes.items())},
            "candidate_actions": {key: value.value for key, value in sorted(self._candidate_actions.items())},
            "candidates": {
                key: value.to_dict(include_segments=True) for key, value in sorted(self._candidates.items())
            },
            "candidate_summaries": {key: value for key, value in sorted(self._candidate_summaries.items())},
            "instruction_results": dict(sorted(self._instruction_results.items())),
            "primary_count": self._primary_count,
            "candidate_count": self._candidate_count,
            "policy_decisions": {
                key: value.to_dict() for key, value in sorted(self._policy_decisions.items())
            },
            "selection_diagnostics": {
                key: value for key, value in sorted(self._selection_diagnostics.items())
            },
        }

    def restore(self, payload: dict[str, Any]) -> None:
        state = dict(payload)
        expected_state_hash = state.pop("state_hash", None)
        if expected_state_hash is None:
            raise RuntimeError("Repair state hash is missing; resume state may be incomplete.")
        if str(expected_state_hash) != _hash_payload(state):
            raise RuntimeError("Repair state hash mismatch; resume state may be corrupted.")
        policy_version = state.get("policy_version")
        if policy_version != self.policy_version:
            raise RuntimeError(
                f"Repair policy mismatch: checkpoint={policy_version!r}, current={self.policy_version!r}."
            )
        comparator_version = state.get("comparator_version")
        if comparator_version != COMPARATOR_VERSION:
            raise RuntimeError(
                "Repair comparator mismatch: "
                f"checkpoint={comparator_version!r}, current={COMPARATOR_VERSION!r}."
            )

        budget_payload = dict(state.get("budget", {}))
        if int(budget_payload.get("reservations_active", 0) or 0) != 0:
            raise RuntimeError("Repair resume state contains an unfinished reservation.")
        restored_budget = UnifiedRepairBudget(self.budget.limits)
        restored_budget.restore(budget_payload)
        restored_ledger = RepairLedger()
        restored_ledger.restore(dict(state.get("ledger", {})))
        expected_ledger_hash = state.get("ledger_hash")
        if expected_ledger_hash is not None and expected_ledger_hash != restored_ledger.hash:
            raise RuntimeError("Repair ledger hash mismatch during resume.")

        completed_candidate_ids = {str(item) for item in state.get("completed_candidate_ids", [])}
        accepted_candidates = {
            str(key): str(value) for key, value in dict(state.get("accepted_candidates", {})).items()
        }
        accepted_outcomes = {
            str(key): RepairOutcome(str(value))
            for key, value in dict(state.get("accepted_outcomes", {})).items()
        }
        candidate_actions = {
            str(key): RepairAction(str(value))
            for key, value in dict(state.get("candidate_actions", {})).items()
        }
        candidates = {
            str(key): RepairCandidate.from_dict(dict(value))
            for key, value in dict(state.get("candidates", {})).items()
        }
        candidate_summaries = {
            str(key): dict(value) for key, value in dict(state.get("candidate_summaries", {})).items()
        }
        instruction_results = {
            str(key): str(value) for key, value in dict(state.get("instruction_results", {})).items()
        }
        primary_count = max(0, int(state.get("primary_count", 0) or 0))
        candidate_count = max(0, int(state.get("candidate_count", 0) or 0))
        policy_decisions = {
            str(key): _policy_decision_from_dict(dict(value))
            for key, value in dict(state.get("policy_decisions", {})).items()
        }
        selection_diagnostics = {
            str(key): dict(value) for key, value in dict(state.get("selection_diagnostics", {})).items()
        }

        if not set(candidates).issubset(completed_candidate_ids):
            raise RuntimeError("Repair candidate cache contains unknown candidate IDs.")
        if not set(candidate_summaries).issubset(completed_candidate_ids):
            raise RuntimeError("Repair candidate summaries contain unknown candidate IDs.")
        if not set(instruction_results.values()).issubset(set(candidates)):
            raise RuntimeError("Repair instruction results reference missing candidates.")
        if not set(accepted_candidates.values()).issubset(completed_candidate_ids):
            raise RuntimeError("Repair selections reference incomplete candidates.")
        if set(accepted_outcomes) != set(accepted_candidates):
            raise RuntimeError("Repair selection outcomes do not match accepted candidates.")
        if set(candidate_actions) != completed_candidate_ids:
            raise RuntimeError("Repair action provenance does not match completed candidates.")
        if primary_count > candidate_count:
            raise RuntimeError("Repair state primary candidate count is inconsistent.")
        if candidate_count != len(completed_candidate_ids):
            raise RuntimeError("Repair state candidate count does not match completed candidates.")
        ledger_candidate_ids = {
            entry.candidate_id for entry in restored_ledger.entries if entry.candidate_id is not None
        }
        if not ledger_candidate_ids.issubset(completed_candidate_ids):
            raise RuntimeError("Repair ledger references incomplete candidates.")
        if restored_ledger.entries:
            ledger_budget = restored_ledger.entries[-1].budget_after.to_dict()
            if ledger_budget != restored_budget.snapshot().to_dict():
                raise RuntimeError("Repair ledger budget snapshot does not match durable budget state.")
        decision_ids: set[str] = set()
        for chunk_id, decision in policy_decisions.items():
            if decision.chunk_id != chunk_id:
                raise RuntimeError("Repair policy decision is stored under the wrong chunk ID.")
            if decision.candidate_id not in completed_candidate_ids:
                raise RuntimeError("Repair policy decision references an incomplete candidate.")
            if decision.decision_id in decision_ids:
                raise RuntimeError("Repair policy decision IDs are not unique.")
            decision_ids.add(decision.decision_id)
        for chunk_id, diagnostic in selection_diagnostics.items():
            selected_id = diagnostic.get("selected_candidate_id")
            if selected_id is not None and str(selected_id) not in completed_candidate_ids:
                raise RuntimeError("Repair selection diagnostics reference an incomplete candidate.")
            if chunk_id in accepted_candidates and str(selected_id) != accepted_candidates[chunk_id]:
                raise RuntimeError("Repair selection diagnostics disagree with the durable selection.")

        self.budget = restored_budget
        self.ledger = restored_ledger
        self._completed_candidate_ids = completed_candidate_ids
        self._accepted_candidates = accepted_candidates
        self._accepted_outcomes = accepted_outcomes
        self._candidate_actions = candidate_actions
        self._candidates = candidates
        self._candidate_summaries = candidate_summaries
        self._instruction_results = instruction_results
        self._reservation_instruction_ids.clear()
        self._primary_count = primary_count
        self._candidate_count = candidate_count
        self._policy_decisions = policy_decisions
        self._selection_diagnostics = selection_diagnostics

    def candidate_for_instruction(self, instruction: RepairInstruction) -> RepairCandidate | None:
        candidate_id = self._instruction_results.get(instruction.instruction_id)
        if candidate_id is None:
            return None
        return self._candidates.get(candidate_id)

    def candidate_by_id(self, candidate_id: str) -> RepairCandidate | None:
        return self._candidates.get(candidate_id)

    def checkpoint_chunk(self, chunk_id: str) -> None:
        """Prune heavy candidate payloads after the chunk output is durable.

        The append-only ledger, counters, action provenance and accepted ID are
        retained for the final report. Full segments are kept only while a
        chunk may need crash-resume inside the small window between a paid
        repair and its regular chunk checkpoint.
        """

        candidate_ids = {
            candidate_id
            for candidate_id, candidate in self._candidates.items()
            if candidate.chunk_id == chunk_id
        }
        if not candidate_ids:
            return
        for candidate_id in candidate_ids:
            self._candidates.pop(candidate_id, None)
        self._instruction_results = {
            instruction_id: candidate_id
            for instruction_id, candidate_id in self._instruction_results.items()
            if candidate_id not in candidate_ids
        }
        self._notify_state_changed()

    def build_report(self) -> RepairReport:
        entries = self.ledger.entries
        accepted_ids = set(self._accepted_candidates.values())
        repair_actions = {
            RepairAction.CHUNK_RETRY,
            RepairAction.LANGUAGE_RETRY,
            RepairAction.SLICE_REPAIR,
        }
        accepted_repairs = sum(
            1 for candidate_id in accepted_ids if self._candidate_actions.get(candidate_id) in repair_actions
        )
        rejected_repairs = sum(
            1
            for candidate_id, action in self._candidate_actions.items()
            if action in repair_actions and candidate_id not in accepted_ids
        )

        # Policy counters and event payloads must be derived from the same
        # immutable snapshot.  Reading the mutable coordinator mapping in
        # several independent comprehensions can produce a report whose
        # subset counters disagree on a real production path.
        policy_decision_items = tuple(sorted(self._policy_decisions.items()))
        policy_decisions = tuple(value for _, value in policy_decision_items)
        policy_decision_by_chunk = dict(policy_decision_items)
        policy_counters = summarize_policy_decisions(policy_decisions)
        repair_events = self._build_repair_events(
            policy_decisions=policy_decision_by_chunk,
        )

        report = RepairReport(
            policy_version=self.policy_version,
            primary_candidates=self._primary_count,
            extra_decode_attempts=self.budget.snapshot().attempts_used,
            chunk_repairs=self.budget.snapshot().chunk_repairs_used,
            slice_repairs=self.budget.snapshot().slice_repairs_used,
            language_retries=self.budget.snapshot().language_retries_used,
            confirmed_silence=sum(
                1
                for outcome in self._accepted_outcomes.values()
                if outcome is RepairOutcome.CONFIRMED_SILENCE
            ),
            review_required=sum(
                1 for outcome in self._accepted_outcomes.values() if outcome is RepairOutcome.REVIEW_REQUIRED
            ),
            budget_exhausted=sum(
                1 for outcome in self._accepted_outcomes.values() if outcome is RepairOutcome.BUDGET_EXHAUSTED
            ),
            accepted_repairs=accepted_repairs,
            rejected_repairs=rejected_repairs,
            budget=self.budget.to_dict(),
            ledger_hash=self.ledger.hash,
            completed_candidate_ids=sorted(self._completed_candidate_ids),
            accepted_candidates=dict(sorted(self._accepted_candidates.items())),
            final_outcomes={key: value.value for key, value in sorted(self._accepted_outcomes.items())},
            candidate_summaries=[value for _, value in sorted(self._candidate_summaries.items())],
            decisions=[entry.to_dict() for entry in entries],
            evidence_version=EVIDENCE_VERSION,
            detector_version=DETECTOR_VERSION,
            comparator_version=COMPARATOR_VERSION,
            policy_decisions=[value.to_dict() for value in policy_decisions],
            repair_events=repair_events,
            policy_triggered_repairs=policy_counters.triggered,
            policy_suppressed_repairs=policy_counters.suppressed,
            natural_repetition_suppressed=(policy_counters.natural_repetition_suppressed),
            shadow_disagreements=policy_counters.shadow_disagreements,
            equivalent_retry_candidates=sum(
                1
                for item in self._selection_diagnostics.values()
                if item.get("candidate_equivalence")
                in {
                    CandidateEquivalence.EXACT.value,
                    CandidateEquivalence.TEXT_EQUIVALENT.value,
                    CandidateEquivalence.PUNCTUATION_ONLY.value,
                    CandidateEquivalence.NUMERICAL_FORMAT_ONLY.value,
                    CandidateEquivalence.MINOR_NONMATERIAL.value,
                }
                and len(self._candidates_for_chunk_durable(item.get("selected_candidate_id"))) > 1
            ),
            no_op_retry_attempts=self._no_op_retry_attempts(repair_events),
            material_retry_candidates=self._material_retry_candidates(repair_events),
            expected_utility_blocks=policy_counters.expected_utility_blocks,
        )
        return report

    @staticmethod
    def _silence_consensus_verdict(
        *,
        candidates: list[RepairCandidate],
        context: SilenceConsensusContext | None,
    ) -> SilenceConsensusVerdict | None:
        if context is None or len(candidates) != 2:
            return None
        ordered = sorted(candidates, key=lambda candidate: candidate.attempt_index)
        return evaluate_silence_consensus(
            primary=ordered[0],
            retry=ordered[1],
            context=context,
        )

    def _build_repair_events(
        self,
        *,
        policy_decisions: dict[str, RepairPolicyDecision] | None = None,
    ) -> list[dict[str, Any]]:
        decisions = self._policy_decisions if policy_decisions is None else policy_decisions
        events: list[dict[str, Any]] = []
        chunks = sorted(
            set(decisions)
            | set(self._accepted_candidates)
            | {str(item.get("chunk_id", "")) for item in self._candidate_summaries.values()}
        )
        for chunk_id in chunks:
            summaries = sorted(
                [
                    dict(item)
                    for item in self._candidate_summaries.values()
                    if str(item.get("chunk_id")) == chunk_id
                ],
                key=lambda item: int(item.get("attempt_index", 1) or 1),
            )
            primary = next(
                (
                    item
                    for item in summaries
                    if item.get("action") in {"primary_decode", "baseline_evaluation"}
                ),
                None,
            )
            retries = [
                item
                for item in summaries
                if item.get("action") in {"chunk_retry", "language_retry", "slice_repair"}
            ]
            selected_id = self._accepted_candidates.get(chunk_id)
            selected = next(
                (item for item in summaries if item.get("candidate_id") == selected_id),
                None,
            )
            decision = decisions.get(chunk_id)
            events.append(
                {
                    "event_schema_version": 1,
                    "event_id": _hash_payload(
                        {
                            "chunk_id": chunk_id,
                            "primary_candidate_id": None if primary is None else primary.get("candidate_id"),
                            "selected_candidate_id": selected_id,
                            "policy_version": self.policy_version,
                        }
                    ),
                    "chunk_id": chunk_id,
                    "policy_version": self.policy_version,
                    "detector_version": DETECTOR_VERSION,
                    "comparator_version": COMPARATOR_VERSION,
                    "primary_candidate": primary,
                    "policy_decision": None if decision is None else decision.to_dict(),
                    "retry_candidates": retries,
                    "selected_candidate": selected,
                    "selection": self._selection_diagnostics.get(chunk_id),
                    "decode_cost_seconds": round(
                        sum(float(item.get("processing_seconds", 0.0) or 0.0) for item in retries),
                        4,
                    ),
                    "extra_audio_seconds": round(
                        sum(float(item.get("extra_audio_seconds", 0.0) or 0.0) for item in retries),
                        4,
                    ),
                    "human_label": None,
                    "actual_quality_delta": None,
                }
            )
        return events

    def _no_op_retry_attempts(
        self,
        events: list[dict[str, Any]] | None = None,
    ) -> int:
        count = 0
        source_events = self._build_repair_events() if events is None else events
        for event in source_events:
            primary = event.get("primary_candidate")
            if not isinstance(primary, dict):
                continue
            primary_text = str(primary.get("text", ""))
            for retry in event.get("retry_candidates", []):
                difference = classify_candidate_difference(primary_text, str(retry.get("text", "")))
                if not difference.material:
                    count += 1
        return count

    def _material_retry_candidates(
        self,
        events: list[dict[str, Any]] | None = None,
    ) -> int:
        count = 0
        source_events = self._build_repair_events() if events is None else events
        for event in source_events:
            primary = event.get("primary_candidate")
            if not isinstance(primary, dict):
                continue
            primary_text = str(primary.get("text", ""))
            for retry in event.get("retry_candidates", []):
                if classify_candidate_difference(primary_text, str(retry.get("text", ""))).material:
                    count += 1
        return count

    def _candidates_for_chunk_durable(self, candidate_id: object) -> list[dict[str, Any]]:
        if candidate_id is None:
            return []
        selected = self._candidate_summaries.get(str(candidate_id))
        if selected is None:
            return []
        chunk_id = selected.get("chunk_id")
        return [item for item in self._candidate_summaries.values() if item.get("chunk_id") == chunk_id]

    @staticmethod
    def _candidate_summary(candidate: RepairCandidate) -> dict[str, Any]:
        return {
            "candidate_id": candidate.candidate_id,
            "parent_candidate_id": candidate.parent_candidate_id,
            "chunk_id": candidate.chunk_id,
            "action": candidate.action.value,
            "reason": candidate.reason.value,
            "outcome": candidate.outcome.value,
            "audio_start": round(candidate.audio_start, 4),
            "audio_end": round(candidate.audio_end, 4),
            "language": candidate.language,
            "language_probability": candidate.language_probability,
            "processing_seconds": round(candidate.processing_seconds, 4),
            "extra_audio_seconds": round(candidate.extra_audio_seconds, 4),
            "attempt_index": candidate.attempt_index,
            "strategy_name": candidate.strategy_name,
            "evidence": candidate.evidence.to_dict(),
            "text": " ".join(segment.text.strip() for segment in candidate.segments if segment.text.strip()),
        }

    def set_state_callback(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        self.state_callback = callback

    def _validate_candidate_registration(self, candidate: RepairCandidate) -> None:
        existing = self._candidates.get(candidate.candidate_id)
        if existing is not None and existing != candidate:
            raise RuntimeError(f"Repair candidate hash collision for {candidate.candidate_id}.")
        known_action = self._candidate_actions.get(candidate.candidate_id)
        if known_action is not None and known_action is not candidate.action:
            raise RuntimeError(f"Repair candidate action mismatch for {candidate.candidate_id}.")

    def _register_completed_candidate(self, candidate: RepairCandidate) -> RepairCandidate:
        self._validate_candidate_registration(candidate)
        existing = self._candidates.get(candidate.candidate_id)
        if existing is not None:
            return existing
        self._candidate_count += 1
        if candidate.action is RepairAction.PRIMARY_DECODE:
            self._primary_count += 1
        self._completed_candidate_ids.add(candidate.candidate_id)
        self._candidate_actions[candidate.candidate_id] = candidate.action
        self._candidates[candidate.candidate_id] = candidate
        self._candidate_summaries[candidate.candidate_id] = self._candidate_summary(candidate)
        return candidate

    def _resolve_final_outcome(self, candidate: RepairCandidate) -> RepairOutcome:
        unresolved = {
            RepairOutcome.NEEDS_CHUNK_REPAIR,
            RepairOutcome.NEEDS_SLICE_REPAIR,
            RepairOutcome.NEEDS_LANGUAGE_RETRY,
            RepairOutcome.REVIEW_REQUIRED,
        }
        if candidate.outcome not in unresolved:
            return candidate.outcome
        if self.budget.exhausted or any(
            entry.chunk_id == candidate.chunk_id and entry.outcome is RepairOutcome.BUDGET_EXHAUSTED
            for entry in self.ledger.entries
        ):
            return RepairOutcome.BUDGET_EXHAUSTED
        return RepairOutcome.REVIEW_REQUIRED

    def _notify_state_changed(self) -> None:
        if self.state_callback is None:
            return
        try:
            self.state_callback(self.state_dict())
        except PipelineCancelledError:
            raise
        except Exception as exc:
            raise RepairStatePersistenceError(
                f"Failed to persist durable repair state: {type(exc).__name__}: {exc}"
            ) from exc


def _policy_decision_from_dict(payload: dict[str, Any]) -> RepairPolicyDecision:
    return RepairPolicyDecision(
        decision_id=str(payload["decision_id"]),
        policy_version=str(payload["policy_version"]),
        detector_version=str(payload.get("detector_version", DETECTOR_VERSION)),
        chunk_id=str(payload["chunk_id"]),
        candidate_id=str(payload["candidate_id"]),
        effective_disposition=RepairDisposition(str(payload["effective_disposition"])),
        legacy_disposition=RepairDisposition(str(payload["legacy_disposition"])),
        reason=RepairReason(str(payload["reason"])),
        categories=tuple(str(item) for item in payload.get("categories", ())),
        supporting_signals=tuple(str(item) for item in payload.get("supporting_signals", ())),
        opposing_signals=tuple(str(item) for item in payload.get("opposing_signals", ())),
        independent_signal_count=max(0, int(payload.get("independent_signal_count", 0) or 0)),
        expected_quality_gain=float(payload.get("expected_quality_gain", 0.0) or 0.0),
        expected_decode_cost=float(payload.get("expected_decode_cost", 0.0) or 0.0),
        harmful_change_risk=float(payload.get("harmful_change_risk", 0.0) or 0.0),
        opportunity_cost=float(payload.get("opportunity_cost", 0.0) or 0.0),
        expected_utility=float(payload.get("expected_utility", 0.0) or 0.0),
        authorized=bool(payload.get("authorized", False)),
        shadow_disagreement=bool(payload.get("shadow_disagreement", False)),
        explanation=str(payload.get("explanation", "")),
    )


def _candidate_id(
    *,
    chunk_id: str,
    action: RepairAction,
    parent_candidate_id: str | None,
    strategy_name: str,
    attempt_index: int,
    segments: list[TranscriptSegment] | tuple[TranscriptSegment, ...],
    evidence: dict[str, Any],
    decode_options: dict[str, Any],
) -> str:
    payload = {
        "chunk_id": chunk_id,
        "action": action.value,
        "parent_candidate_id": parent_candidate_id,
        "strategy_name": strategy_name,
        "attempt_index": attempt_index,
        "segments": [segment.to_dict() for segment in segments],
        "evidence": evidence,
        "decode_options": decode_options,
    }
    return _hash_payload(payload)


def _hash_payload(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
