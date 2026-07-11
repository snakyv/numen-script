from __future__ import annotations

from app.repair.contracts import RepairCandidate, RepairOutcome, RepairSelection


class RepairCandidateComparator:
    """Deterministic lexicographic candidate arbitration.

    Semantic validity is considered before confidence and compute cost. A
    confirmed-silence candidate is terminal only when evidence independently
    supports silence; it never competes as merely a low-scoring text candidate.
    """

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

    def select(self, candidates: list[RepairCandidate] | tuple[RepairCandidate, ...]) -> RepairSelection:
        if not candidates:
            raise ValueError("At least one repair candidate is required.")
        selected = min(candidates, key=self.rank)
        primary = min(candidates, key=lambda candidate: candidate.attempt_index)
        explanation = self.explain(primary=primary, selected=selected)
        return RepairSelection(
            selected=selected,
            candidates=tuple(candidates),
            final_outcome=selected.outcome,
            explanation=explanation,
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
            round(evidence.repetition_ratio, 6),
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
        return self.rank(candidate) < self.rank(baseline)

    def explain(self, *, primary: RepairCandidate, selected: RepairCandidate) -> str:
        if selected.candidate_id == primary.candidate_id:
            if selected.outcome is RepairOutcome.CONFIRMED_SILENCE:
                return "Primary result was accepted as independently confirmed silence."
            return "Primary candidate remained best after deterministic repair arbitration."
        before = primary.evidence
        after = selected.evidence
        changes: list[str] = []
        if len(after.hallucination_flags) < len(before.hallucination_flags):
            changes.append("fewer hallucination signals")
        if after.repetition_ratio < before.repetition_ratio:
            changes.append("lower repetition")
        if after.quality_score > before.quality_score:
            changes.append("higher quality score")
        if (
            before.avg_logprob is not None
            and after.avg_logprob is not None
            and after.avg_logprob > before.avg_logprob
        ):
            changes.append("stronger ASR confidence")
        if after.token_count > before.token_count and before.speech_expected:
            changes.append("better speech coverage")
        reason = ", ".join(changes) if changes else "better lexicographic quality rank"
        return f"Selected {selected.strategy_name} over primary candidate because it had {reason}."
