from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from app.repair.contracts import (
    RepairEvidence,
    RepairEvidenceCategory,
    RepairOutcome,
    RepairReason,
)
from app.repair.equivalence import classify_candidate_difference
from app.repair.events import events_from_repair_report, read_repair_events_jsonl
from app.repair.policy import RepairPolicy
from app.repair.repetition import RepetitionKind, analyze_repetition


@dataclass(frozen=True, slots=True)
class RepairReplaySummary:
    event_count: int
    old_retry_count: int
    new_retry_count: int
    suppressed_retry_count: int
    newly_authorized_retry_count: int
    shadow_disagreements: int
    equivalent_retry_candidates: int
    estimated_decode_seconds_saved: float
    decisions: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["decisions"] = list(self.decisions)
        return payload


def replay_repair_events(
    events: list[dict[str, Any]],
    *,
    policy: RepairPolicy | None = None,
) -> RepairReplaySummary:
    active_policy = policy or RepairPolicy()
    decisions: list[dict[str, Any]] = []
    old_retries = 0
    new_retries = 0
    suppressed = 0
    newly_authorized = 0
    disagreements = 0
    equivalent = 0
    saved = 0.0

    for event in events:
        primary = event.get("primary_candidate")
        if not isinstance(primary, dict):
            continue
        evidence = _upgrade_legacy_evidence(
            RepairEvidence.from_dict(dict(primary.get("evidence", {}))),
            str(primary.get("text", primary.get("text_preview", ""))),
        )
        try:
            outcome = RepairOutcome(str(primary.get("outcome", "accepted")))
        except ValueError:
            outcome = RepairOutcome.ACCEPTED
        try:
            reason = RepairReason(str(primary.get("reason", "none")))
        except ValueError:
            reason = RepairReason.NONE
        decision = active_policy.decide_evidence(
            chunk_id=str(event.get("chunk_id", primary.get("chunk_id", ""))),
            candidate_id=str(primary.get("candidate_id", "legacy-primary")),
            evidence=evidence,
            outcome=outcome,
            reason=reason,
            duration_seconds=max(
                0.0,
                float(primary.get("audio_end", 0.0) or 0.0)
                - float(primary.get("audio_start", 0.0) or 0.0),
            ),
        )
        retries = [item for item in event.get("retry_candidates", []) if isinstance(item, dict)]
        old_retry = bool(retries)
        new_retry = decision.authorized
        old_retries += int(old_retry)
        new_retries += int(new_retry)
        if old_retry and not new_retry:
            suppressed += 1
            saved += float(event.get("decode_cost_seconds", 0.0) or 0.0)
        elif new_retry and not old_retry:
            newly_authorized += 1
        disagreements += int(decision.shadow_disagreement)

        primary_text = str(primary.get("text", primary.get("text_preview", "")))
        equivalences: list[dict[str, Any]] = []
        for retry in retries:
            difference = classify_candidate_difference(
                primary_text,
                str(retry.get("text", retry.get("text_preview", ""))),
            )
            equivalences.append(difference.to_dict())
            equivalent += int(not difference.material)
        decisions.append(
            {
                "event_id": event.get("event_id"),
                "chunk_id": event.get("chunk_id"),
                "old_retry_executed": old_retry,
                "new_policy_decision": decision.to_dict(),
                "retry_equivalence": equivalences,
                "decode_cost_seconds": float(event.get("decode_cost_seconds", 0.0) or 0.0),
            }
        )

    return RepairReplaySummary(
        event_count=len(decisions),
        old_retry_count=old_retries,
        new_retry_count=new_retries,
        suppressed_retry_count=suppressed,
        newly_authorized_retry_count=newly_authorized,
        shadow_disagreements=disagreements,
        equivalent_retry_candidates=equivalent,
        estimated_decode_seconds_saved=round(saved, 4),
        decisions=tuple(decisions),
    )


def _upgrade_legacy_evidence(evidence: RepairEvidence, text: str) -> RepairEvidence:
    if evidence.evidence_version == "repair-evidence-v2" and evidence.categories:
        return evidence
    analysis = analyze_repetition(
        text,
        compression_ratio=evidence.compression_ratio,
        avg_logprob=evidence.avg_logprob,
        timestamp_flags=evidence.timestamp_flags,
        legacy_flags=tuple(
            flag
            for flag in evidence.quality_flags
            if flag in {"repetition_loop", "repeated_ngram"}
        ),
    )
    categories: list[str] = []
    if analysis.kind is RepetitionKind.DECODER_LOOP:
        categories.append(RepairEvidenceCategory.DECODER_LOOP.value)
    elif analysis.kind is RepetitionKind.NATURAL_REPETITION:
        categories.append(RepairEvidenceCategory.NATURAL_REPETITION.value)
    if evidence.speech_expected and not evidence.text_present:
        categories.append(RepairEvidenceCategory.POSSIBLE_DELETION.value)
    if evidence.avg_logprob is not None and evidence.avg_logprob <= -0.95:
        categories.append(RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY.value)
    if evidence.hallucination_flags and not set(evidence.hallucination_flags).issubset(
        {"repetition_loop", "repeated_ngram"}
    ):
        categories.append(RepairEvidenceCategory.HALLUCINATION_RISK.value)
    independent = int(analysis.kind is RepetitionKind.DECODER_LOOP)
    independent += int(RepairEvidenceCategory.ACOUSTIC_UNCERTAINTY.value in categories)
    independent += int(RepairEvidenceCategory.POSSIBLE_DELETION.value in categories)
    return replace(
        evidence,
        evidence_version="repair-evidence-v2",
        categories=tuple(dict.fromkeys(categories)),
        decoder_loop_score=analysis.decoder_loop_score,
        natural_repetition_score=analysis.natural_repetition_score,
        unigram_repetition_ratio=analysis.unigram_repetition_ratio,
        repeated_ngram_ratio=analysis.repeated_ngram_ratio,
        repeated_span_ratio=analysis.repeated_span_ratio,
        context_progression_ratio=analysis.context_progression_ratio,
        lexical_diversity=analysis.lexical_diversity,
        max_cycle_repetitions=analysis.max_cycle_repetitions,
        cycle_token_count=analysis.cycle_token_count,
        repeated_cycle=analysis.repeated_cycle,
        independent_signal_count=independent,
        supporting_signals=analysis.supporting_signals,
        opposing_signals=analysis.opposing_signals,
    )


def load_replay_source(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return read_repair_events_jsonl(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Repair replay JSON must contain an object.")
    return events_from_repair_report(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay repair decisions without ASR inference.")
    parser.add_argument("input", type=Path, help="repair_report.json or repair_events.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = replay_repair_events(load_replay_source(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Repair replay completed: {args.output}")
    print(f"Events: {summary.event_count}")
    print(f"Old retries: {summary.old_retry_count}")
    print(f"New retries: {summary.new_retry_count}")
    print(f"Estimated decode seconds saved: {summary.estimated_decode_seconds_saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
