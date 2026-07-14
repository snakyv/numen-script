from __future__ import annotations

from app.repair.contracts import RepairCandidate, RepairOutcome, RepairSelection
from app.repair.equivalence import (
    COMPARATOR_VERSION,
    CandidateEquivalence,
    classify_candidate_difference,
)


class RepairCandidateComparator:
    """Deterministic arbitration with a minimum material-improvement gate."""

    VERSION = COMPARATOR_VERSION
    _OUTCOME_PENALTY = {
        RepairOutcome.CONFIRMED_SILENCE: 0,
        RepairOutcome.ACCEPTED: 1,
        RepairOutcome.REVIEW_REQUIRED: 3,
        RepairOutcome.NEEDS_LANGUAGE_RETRY: 4,
        RepairOutcome.NEEDS_SLICE_REPAIR: 4,
        RepairOutcome.NEEDS_CHUNK_REPAIR: 5,
        RepairOutcome.BUDGET_EXHAUSTED: 6,
        RepairOutcome.CANCELLED: 8,
        RepairOutcome.FAILED: 9,
    }

    def select(
        self,
        candidates: list[RepairCandidate] | tuple[RepairCandidate, ...],
    ) -> RepairSelection:
        if not candidates:
            raise ValueError("At least one repair candidate is required.")
        primary = min(candidates, key=lambda candidate: candidate.attempt_index)
        ranked = min(candidates, key=self.rank)
        if ranked.candidate_id == primary.candidate_id:
            return RepairSelection(
                selected=primary,
                candidates=tuple(candidates),
                final_outcome=primary.outcome,
                explanation=self.explain(primary=primary, selected=primary),
                candidate_equivalence=CandidateEquivalence.EXACT.value,
                material_improvement=False,
                improvement_signals=(),
            )

        difference = classify_candidate_difference(
            _candidate_text(primary),
            _candidate_text(ranked),
        )
        signals = self.material_improvement_signals(primary=primary, candidate=ranked)
        terminal_silence = (
            ranked.outcome is RepairOutcome.CONFIRMED_SILENCE
            and primary.outcome is not RepairOutcome.CONFIRMED_SILENCE
        )
        material_improvement = terminal_silence or (difference.material and bool(signals))
        selected = ranked if material_improvement else primary
        if selected is primary:
            explanation = (
                "Primary candidate retained because retry was "
                f"{difference.equivalence.value} and did not prove material acoustic improvement."
            )
        else:
            explanation = self.explain(primary=primary, selected=ranked, signals=signals)
        return RepairSelection(
            selected=selected,
            candidates=tuple(candidates),
            final_outcome=selected.outcome,
            explanation=explanation,
            candidate_equivalence=difference.equivalence.value,
            material_improvement=material_improvement,
            improvement_signals=signals,
        )

    def rank(self, candidate: RepairCandidate) -> tuple[object, ...]:
        evidence = candidate.evidence
        timestamp_penalty = len(evidence.timestamp_flags)
        hallucination_penalty = len(evidence.hallucination_flags)
        boundary_penalty = len(evidence.boundary_flags)
        speech_mismatch_penalty = int(evidence.speech_expected and not evidence.text_present)
        language_mismatch_penalty = int(
            bool(
                evidence.expected_language
                and evidence.detected_language
                and evidence.detected_language not in {evidence.expected_language, "auto"}
            )
        )
        avg_logprob_penalty = -(
            evidence.avg_logprob if evidence.avg_logprob is not None else -10.0
        )
        no_speech_penalty = (
            evidence.no_speech_probability
            if evidence.speech_expected and evidence.no_speech_probability is not None
            else 0.0
        )
        return (
            self._OUTCOME_PENALTY[candidate.outcome],
            speech_mismatch_penalty,
            timestamp_penalty,
            hallucination_penalty,
            boundary_penalty,
            round(evidence.decoder_loop_score, 6),
            language_mismatch_penalty,
            -evidence.quality_score,
            round(no_speech_penalty, 6),
            round(avg_logprob_penalty, 6),
            -evidence.token_count,
            round(candidate.processing_seconds, 6),
            candidate.attempt_index,
            candidate.candidate_id,
        )

    def is_better(self, candidate: RepairCandidate, baseline: RepairCandidate) -> bool:
        if self.rank(candidate) >= self.rank(baseline):
            return False
        difference = classify_candidate_difference(
            _candidate_text(baseline),
            _candidate_text(candidate),
        )
        return candidate.outcome is RepairOutcome.CONFIRMED_SILENCE or (
            difference.material
            and bool(self.material_improvement_signals(primary=baseline, candidate=candidate))
        )

    @staticmethod
    def material_improvement_signals(
        *,
        primary: RepairCandidate,
        candidate: RepairCandidate,
    ) -> tuple[str, ...]:
        before = primary.evidence
        after = candidate.evidence
        signals: list[str] = []
        if candidate.outcome is RepairOutcome.CONFIRMED_SILENCE:
            signals.append("independently_confirmed_silence")
        if len(after.hallucination_flags) < len(before.hallucination_flags):
            signals.append("fewer_hallucination_signals")
        if before.decoder_loop_score - after.decoder_loop_score >= 0.18:
            signals.append("decoder_loop_removed")
        if len(after.timestamp_flags) < len(before.timestamp_flags):
            signals.append("timestamp_anomaly_removed")
        if len(after.boundary_flags) < len(before.boundary_flags):
            signals.append("boundary_damage_removed")
        if (
            before.avg_logprob is not None
            and after.avg_logprob is not None
            and after.avg_logprob - before.avg_logprob >= 0.15
        ):
            signals.append("material_confidence_gain")
        if after.quality_score - before.quality_score >= 8:
            signals.append("material_quality_score_gain")
        if before.speech_expected and not before.text_present and after.text_present:
            signals.append("missing_speech_recovered")
        if before.token_count > 0 and after.token_count >= before.token_count:
            token_growth = (after.token_count - before.token_count) / before.token_count
            if 0.08 <= token_growth <= 0.50:
                signals.append("plausible_speech_coverage_gain")
        if (
            primary.outcome in {
                RepairOutcome.NEEDS_CHUNK_REPAIR,
                RepairOutcome.NEEDS_LANGUAGE_RETRY,
                RepairOutcome.NEEDS_SLICE_REPAIR,
            }
            and candidate.outcome is RepairOutcome.ACCEPTED
            and (
                after.independent_signal_count < before.independent_signal_count
                or after.quality_score >= before.quality_score + 5
            )
        ):
            signals.append("terminal_candidate_resolved_evidence")
        return tuple(dict.fromkeys(signals))

    def explain(
        self,
        *,
        primary: RepairCandidate,
        selected: RepairCandidate,
        signals: tuple[str, ...] = (),
    ) -> str:
        if selected.candidate_id == primary.candidate_id:
            if selected.outcome is RepairOutcome.CONFIRMED_SILENCE:
                return "Primary result was accepted as independently confirmed silence."
            return "Primary candidate remained best after material-improvement arbitration."
        reason = ", ".join(signals) if signals else "material evidence improvement"
        return f"Selected {selected.strategy_name} over primary candidate because it had {reason}."


def _candidate_text(candidate: RepairCandidate) -> str:
    return " ".join(segment.text.strip() for segment in candidate.segments if segment.text.strip())
