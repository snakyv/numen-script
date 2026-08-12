from __future__ import annotations

import hashlib
import json

from app.repair.contracts import (
    RepairAction,
    RepairCandidate,
    RepairDisposition,
    RepairEvidenceCategory,
    RepairInstruction,
    RepairOutcome,
    RepairPolicyDecision,
    RepairReason,
)
from app.repair.repetition import DETECTOR_VERSION


class RepairPolicy:
    VERSION = "repair-policy-v3"
    MINIMUM_RETRY_UTILITY = 0.14
    MINIMUM_INDEPENDENT_SIGNALS = 2
    STRONG_LOOP_THRESHOLD = 0.62
    NATURAL_REPETITION_GUARD = 0.50

    def decide(
        self,
        candidate: RepairCandidate,
        *,
        remaining_job_retries: int | None = None,
        max_job_retries: int | None = None,
    ) -> RepairPolicyDecision:
        return self.decide_evidence(
            chunk_id=candidate.chunk_id,
            candidate_id=candidate.candidate_id,
            evidence=candidate.evidence,
            outcome=candidate.outcome,
            reason=candidate.reason,
            duration_seconds=candidate.duration_seconds,
            remaining_job_retries=remaining_job_retries,
            max_job_retries=max_job_retries,
        )

    def decide_evidence(
        self,
        *,
        chunk_id: str,
        candidate_id: str,
        evidence,
        outcome: RepairOutcome,
        reason: RepairReason,
        duration_seconds: float,
        remaining_job_retries: int | None = None,
        max_job_retries: int | None = None,
    ) -> RepairPolicyDecision:
        categories = {str(item) for item in evidence.categories}
        support = list(evidence.supporting_signals)
        opposition = list(evidence.opposing_signals)
        legacy = _legacy_disposition(evidence, outcome, reason)
        disposition, selected_reason = self._effective_disposition(
            categories=categories,
            evidence=evidence,
            outcome=outcome,
            reason=reason,
        )

        expected_gain = _expected_quality_gain(disposition, categories, evidence)
        expected_cost = min(1.0, max(0.0, duration_seconds) / 45.0)
        harm_risk = _harm_risk(disposition, categories, evidence)
        opportunity_cost = _budget_opportunity_cost(
            disposition,
            remaining_job_retries=remaining_job_retries,
            max_job_retries=max_job_retries,
        )
        utility = expected_gain - 0.32 * expected_cost - harm_risk - opportunity_cost

        authorized = disposition in _RETRY_DISPOSITIONS
        if authorized and utility < self.MINIMUM_RETRY_UTILITY:
            opposition.append("expected_utility_below_retry_threshold")
            disposition = (
                RepairDisposition.REVIEW_ONLY
                if evidence.quality_score < 70
                else RepairDisposition.ACCEPT_PRIMARY
            )
            selected_reason = RepairReason.EXPECTED_UTILITY_TOO_LOW
            authorized = False
        if (
            authorized
            and evidence.independent_signal_count < self.MINIMUM_INDEPENDENT_SIGNALS
            and not _has_one_strong_signal(categories, evidence)
        ):
            opposition.append("insufficient_independent_evidence")
            disposition = (
                RepairDisposition.REVIEW_ONLY
                if evidence.quality_score < 70
                else RepairDisposition.ACCEPT_PRIMARY
            )
            selected_reason = RepairReason.INSUFFICIENT_EVIDENCE
            authorized = False

        explanation = _decision_explanation(
            disposition=disposition,
            reason=selected_reason,
            evidence=evidence,
            support=tuple(support),
            opposition=tuple(opposition),
            utility=utility,
        )
        payload = {
            "policy_version": self.VERSION,
            "detector_version": DETECTOR_VERSION,
            "chunk_id": chunk_id,
            "candidate_id": candidate_id,
            "effective_disposition": disposition.value,
            "legacy_disposition": legacy.value,
            "reason": selected_reason.value,
            "categories": sorted(categories),
            "supporting_signals": support,
            "opposing_signals": opposition,
            "expected_utility": round(utility, 6),
        }
        decision_id = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return RepairPolicyDecision(
            decision_id=decision_id,
            policy_version=self.VERSION,
            detector_version=DETECTOR_VERSION,
            chunk_id=chunk_id,
            candidate_id=candidate_id,
            effective_disposition=disposition,
            legacy_disposition=legacy,
            reason=selected_reason,
            categories=tuple(sorted(categories)),
            supporting_signals=tuple(dict.fromkeys(support)),
            opposing_signals=tuple(dict.fromkeys(opposition)),
            independent_signal_count=evidence.independent_signal_count,
            expected_quality_gain=round(expected_gain, 6),
            expected_decode_cost=round(expected_cost, 6),
            harmful_change_risk=round(harm_risk, 6),
            opportunity_cost=round(opportunity_cost, 6),
            expected_utility=round(utility, 6),
            authorized=authorized,
            shadow_disagreement=disposition is not legacy,
            explanation=explanation,
        )

    def build_chunk_plan(
        self,
        candidate: RepairCandidate,
        *,
        max_chunk_repairs: int,
        internal_vad_allowed: bool,
        retry_beam_size: int,
        retry_best_of: int,
        initial_prompt: str | None,
        remaining_job_retries: int | None = None,
        max_job_retries: int | None = None,
    ) -> tuple[RepairPolicyDecision, tuple[RepairInstruction, ...]]:
        decision = self.decide(
            candidate,
            remaining_job_retries=remaining_job_retries,
            max_job_retries=max_job_retries,
        )
        if max_chunk_repairs <= 0 or not decision.authorized:
            return decision, ()

        instruction = self._instruction_for_decision(
            candidate=candidate,
            decision=decision,
            internal_vad_allowed=internal_vad_allowed,
            retry_beam_size=retry_beam_size,
            retry_best_of=retry_best_of,
            initial_prompt=initial_prompt,
        )
        return decision, (() if instruction is None else (instruction,))

    def build_chunk_instructions(
        self,
        candidate: RepairCandidate,
        *,
        max_chunk_repairs: int,
        internal_vad_allowed: bool,
        retry_beam_size: int,
        retry_best_of: int,
        initial_prompt: str | None,
        remaining_job_retries: int | None = None,
        max_job_retries: int | None = None,
    ) -> tuple[RepairInstruction, ...]:
        _, instructions = self.build_chunk_plan(
            candidate,
            max_chunk_repairs=max_chunk_repairs,
            internal_vad_allowed=internal_vad_allowed,
            retry_beam_size=retry_beam_size,
            retry_best_of=retry_best_of,
            initial_prompt=initial_prompt,
            remaining_job_retries=remaining_job_retries,
            max_job_retries=max_job_retries,
        )
        return instructions

    @staticmethod
    def slice_reason(candidate: RepairCandidate) -> RepairReason | None:
        categories = {str(item) for item in candidate.evidence.categories}
        if "language_instability" in categories:
            return RepairReason.LANGUAGE_UNCERTAINTY
        if "acoustic_uncertainty" in categories:
            return RepairReason.LOW_CONFIDENCE
        if "hallucination_risk" in categories:
            return RepairReason.HALLUCINATION_PATTERN
        if "micro_rescue_candidate" in set(candidate.evidence.quality_flags):
            return RepairReason.LOCALIZED_DEFECT
        return None

    @staticmethod
    def _effective_disposition(
        *,
        categories: set[str],
        evidence,
        outcome: RepairOutcome,
        reason: RepairReason,
    ) -> tuple[RepairDisposition, RepairReason]:
        if RepairEvidenceCategory.CONFIRMED_SILENCE.value in categories:
            return RepairDisposition.CONFIRM_SILENCE, RepairReason.CONFIRMED_SILENCE
        if "micro_rescue_candidate" in set(evidence.quality_flags):
            return RepairDisposition.RETRY_SLICE, RepairReason.LOCALIZED_DEFECT
        if RepairEvidenceCategory.LANGUAGE_INSTABILITY.value in categories:
            return RepairDisposition.RETRY_LANGUAGE, RepairReason.LANGUAGE_UNCERTAINTY
        actionable_categories = {
            RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY.value,
            RepairEvidenceCategory.POSSIBLE_DELETION.value,
            RepairEvidenceCategory.HALLUCINATION_RISK.value,
            RepairEvidenceCategory.LANGUAGE_INSTABILITY.value,
            RepairEvidenceCategory.BOUNDARY_DAMAGE.value,
            RepairEvidenceCategory.CONFIRMED_SILENCE.value,
        }
        if (
            RepairEvidenceCategory.NATURAL_REPETITION.value in categories
            and evidence.natural_repetition_score >= RepairPolicy.NATURAL_REPETITION_GUARD
            and RepairEvidenceCategory.DECODER_LOOP.value not in categories
            and categories.isdisjoint(actionable_categories)
        ):
            return RepairDisposition.ACCEPT_PRIMARY, RepairReason.NATURAL_REPETITION
        if (
            RepairEvidenceCategory.DECODER_LOOP.value in categories
            and evidence.decoder_loop_score >= RepairPolicy.STRONG_LOOP_THRESHOLD
        ):
            return RepairDisposition.RETRY_CHUNK, RepairReason.REPETITION
        if RepairEvidenceCategory.POSSIBLE_DELETION.value in categories:
            return RepairDisposition.RETRY_CHUNK, RepairReason.EMPTY_WITH_EXPECTED_SPEECH
        if RepairEvidenceCategory.HALLUCINATION_RISK.value in categories:
            return RepairDisposition.RETRY_CHUNK, RepairReason.HALLUCINATION_PATTERN
        if RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY.value in categories:
            return RepairDisposition.RETRY_CHUNK, RepairReason.LOW_CONFIDENCE
        if RepairEvidenceCategory.BOUNDARY_DAMAGE.value in categories:
            return RepairDisposition.REVIEW_ONLY, RepairReason.BOUNDARY_DEFECT
        if RepairEvidenceCategory.INSUFFICIENT_EVIDENCE.value in categories:
            return RepairDisposition.ACCEPT_PRIMARY, RepairReason.INSUFFICIENT_EVIDENCE
        if outcome is RepairOutcome.REVIEW_REQUIRED:
            return RepairDisposition.REVIEW_ONLY, reason
        return RepairDisposition.ACCEPT_PRIMARY, reason

    def instruction_for_decision(
        self,
        *,
        candidate: RepairCandidate,
        decision: RepairPolicyDecision,
        internal_vad_allowed: bool,
        retry_beam_size: int,
        retry_best_of: int,
        initial_prompt: str | None,
    ) -> RepairInstruction | None:
        return self._instruction_for_decision(
            candidate=candidate,
            decision=decision,
            internal_vad_allowed=internal_vad_allowed,
            retry_beam_size=retry_beam_size,
            retry_best_of=retry_best_of,
            initial_prompt=initial_prompt,
        )

    def build_slice_instruction(
        self,
        *,
        candidate: RepairCandidate,
        decision: RepairPolicyDecision,
        audio_start: float,
        audio_end: float,
        beam_size: int,
        best_of: int,
    ) -> RepairInstruction | None:
        if (
            not decision.authorized
            or decision.effective_disposition is not RepairDisposition.RETRY_SLICE
        ):
            return None
        return RepairInstruction(
            chunk_id=candidate.chunk_id,
            action=RepairAction.SLICE_REPAIR,
            reason=decision.reason,
            strategy_name="evidence_slice_repair_v2",
            parent_candidate_id=candidate.candidate_id,
            audio_start=max(0.0, audio_start),
            audio_end=max(max(0.0, audio_start), audio_end),
            temperature=0.0,
            beam_size=max(1, beam_size),
            best_of=max(1, best_of),
            patience=1.0,
            condition_on_previous_text=False,
            initial_prompt=None,
            vad_filter=False,
            language=None,
            expected_utility=decision.expected_utility,
            policy_decision_id=decision.decision_id,
            authorization_explanation=decision.explanation,
        )

    @staticmethod
    def _instruction_for_decision(
        *,
        candidate: RepairCandidate,
        decision: RepairPolicyDecision,
        internal_vad_allowed: bool,
        retry_beam_size: int,
        retry_best_of: int,
        initial_prompt: str | None,
    ) -> RepairInstruction | None:
        if decision.effective_disposition is RepairDisposition.RETRY_LANGUAGE:
            if not candidate.evidence.expected_language or candidate.evidence.expected_language == "auto":
                return None
            return RepairInstruction(
                chunk_id=candidate.chunk_id,
                action=RepairAction.LANGUAGE_RETRY,
                reason=RepairReason.LANGUAGE_UNCERTAINTY,
                strategy_name="language_locked_retry_v2",
                parent_candidate_id=candidate.candidate_id,
                audio_start=candidate.audio_start,
                audio_end=candidate.audio_end,
                temperature=0.0,
                beam_size=max(1, retry_beam_size),
                best_of=max(1, retry_best_of),
                patience=1.0,
                condition_on_previous_text=False,
                initial_prompt=initial_prompt,
                vad_filter=internal_vad_allowed,
                language=candidate.evidence.expected_language,
                expected_utility=decision.expected_utility,
                policy_decision_id=decision.decision_id,
                authorization_explanation=decision.explanation,
            )
        if decision.effective_disposition is RepairDisposition.RETRY_SLICE:
            return None
        if decision.effective_disposition is not RepairDisposition.RETRY_CHUNK:
            return None
        anti_loop = decision.reason is RepairReason.REPETITION
        return RepairInstruction(
            chunk_id=candidate.chunk_id,
            action=RepairAction.CHUNK_RETRY,
            reason=decision.reason,
            strategy_name="structural_loop_retry_v2" if anti_loop else "evidence_quality_retry_v2",
            parent_candidate_id=candidate.candidate_id,
            audio_start=candidate.audio_start,
            audio_end=candidate.audio_end,
            temperature=0.2 if anti_loop else 0.0,
            beam_size=max(1, retry_beam_size),
            best_of=max(1, retry_best_of),
            patience=1.0,
            condition_on_previous_text=False,
            initial_prompt="" if anti_loop else initial_prompt,
            vad_filter=internal_vad_allowed,
            expected_utility=decision.expected_utility,
            policy_decision_id=decision.decision_id,
            authorization_explanation=decision.explanation,
        )


_RETRY_DISPOSITIONS = {
    RepairDisposition.RETRY_CHUNK,
    RepairDisposition.RETRY_SLICE,
    RepairDisposition.RETRY_LANGUAGE,
}



def _budget_opportunity_cost(
    disposition: RepairDisposition,
    *,
    remaining_job_retries: int | None,
    max_job_retries: int | None,
) -> float:
    if disposition not in _RETRY_DISPOSITIONS:
        return 0.0
    if remaining_job_retries is None or max_job_retries is None or max_job_retries <= 0:
        return 0.08
    remaining = min(max(0, int(remaining_job_retries)), int(max_job_retries))
    remaining_ratio = remaining / max(1, int(max_job_retries))
    # The final units of global repair capacity are deliberately more valuable:
    # spending them on weak evidence may starve a later chunk with a proven
    # deletion or decoder loop. Full budget remains inexpensive, while the
    # opportunity cost rises smoothly as capacity is consumed.
    return round(0.04 + 0.18 * (1.0 - remaining_ratio), 6)

def _legacy_disposition(evidence, outcome: RepairOutcome, reason: RepairReason) -> RepairDisposition:
    if outcome is RepairOutcome.CONFIRMED_SILENCE:
        return RepairDisposition.CONFIRM_SILENCE
    if outcome is RepairOutcome.NEEDS_LANGUAGE_RETRY:
        return RepairDisposition.RETRY_LANGUAGE
    if outcome is RepairOutcome.NEEDS_SLICE_REPAIR:
        return RepairDisposition.RETRY_SLICE
    if (
        evidence.repetition_ratio >= 0.18
        or evidence.hallucination_flags
        or (evidence.speech_expected and not evidence.text_present)
        or (evidence.avg_logprob is not None and evidence.avg_logprob < -0.95)
        or outcome is RepairOutcome.NEEDS_CHUNK_REPAIR
    ):
        return RepairDisposition.RETRY_CHUNK
    if outcome is RepairOutcome.REVIEW_REQUIRED:
        return RepairDisposition.REVIEW_ONLY
    return RepairDisposition.ACCEPT_PRIMARY


def _expected_quality_gain(disposition: RepairDisposition, categories: set[str], evidence) -> float:
    if disposition is RepairDisposition.RETRY_LANGUAGE:
        return 0.76
    if disposition is RepairDisposition.RETRY_SLICE:
        if "cpu_hallucination_rescue_candidate" in set(evidence.quality_flags):
            return 0.90
        return 0.68
    if disposition is not RepairDisposition.RETRY_CHUNK:
        return 0.0
    gain = 0.0
    if RepairEvidenceCategory.DECODER_LOOP.value in categories:
        gain = max(gain, 0.72 + 0.22 * evidence.decoder_loop_score)
    if RepairEvidenceCategory.POSSIBLE_DELETION.value in categories:
        gain = max(gain, 0.92)
    if RepairEvidenceCategory.HALLUCINATION_RISK.value in categories:
        gain = max(gain, 0.78)
    if RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY.value in categories:
        gain = max(gain, 0.42 + min(0.35, max(0, 70 - evidence.quality_score) / 100.0))
    return min(1.0, gain)


def _harm_risk(disposition: RepairDisposition, categories: set[str], evidence) -> float:
    if disposition not in _RETRY_DISPOSITIONS:
        return 0.0
    risk = 0.08
    if RepairEvidenceCategory.NATURAL_REPETITION.value in categories:
        risk += 0.42
    if evidence.avg_logprob is not None and evidence.avg_logprob > -0.55:
        risk += 0.14
    if evidence.quality_score >= 90:
        risk += 0.12
    if evidence.independent_signal_count <= 1:
        risk += 0.18
    return min(0.85, risk)


def _has_one_strong_signal(categories: set[str], evidence) -> bool:
    if (
        "micro_rescue_candidate" in set(evidence.quality_flags)
        and (
            evidence.quality_score <= 70
            or (evidence.avg_logprob is not None and evidence.avg_logprob <= -0.9)
            or (
                evidence.no_speech_probability is not None
                and evidence.no_speech_probability >= 0.65
            )
            or RepairEvidenceCategory.LANGUAGE_INSTABILITY.value in categories
        )
    ):
        return True
    if (
        RepairEvidenceCategory.DECODER_LOOP.value in categories
        and evidence.decoder_loop_score >= RepairPolicy.STRONG_LOOP_THRESHOLD
        and evidence.max_cycle_repetitions >= 3
    ):
        return True
    if RepairEvidenceCategory.POSSIBLE_DELETION.value in categories:
        return True
    if (
        RepairEvidenceCategory.HALLUCINATION_RISK.value in categories
        and evidence.no_speech_probability is not None
        and evidence.no_speech_probability >= 0.82
    ):
        return True
    return evidence.avg_logprob is not None and evidence.avg_logprob <= -1.35


def _decision_explanation(
    *,
    disposition: RepairDisposition,
    reason: RepairReason,
    evidence,
    support: tuple[str, ...],
    opposition: tuple[str, ...],
    utility: float,
) -> str:
    if disposition is RepairDisposition.ACCEPT_PRIMARY and reason is RepairReason.NATURAL_REPETITION:
        return (
            "Primary candidate retained: repetition has contextual progression and no "
            "structural decoder-loop evidence."
        )
    if disposition is RepairDisposition.ACCEPT_PRIMARY:
        return "Primary candidate retained because evidence does not justify a paid decode."
    if disposition is RepairDisposition.REVIEW_ONLY:
        return "Candidate requires review, but expected decode utility is insufficient."
    support_text = ", ".join(support) if support else "one strong structural signal"
    opposition_text = ", ".join(opposition) if opposition else "none"
    return (
        f"Authorized {disposition.value} for {reason.value}; support={support_text}; "
        f"opposition={opposition_text}; expected_utility={utility:.4f}."
    )
