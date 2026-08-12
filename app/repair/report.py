from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from app.repair.contracts import (
    RepairDisposition,
    RepairPolicyDecision,
    RepairReason,
    RepairReport,
)
from app.repair.events import EVENT_SCHEMA_VERSION

_RETRY_DISPOSITIONS = frozenset(
    {
        RepairDisposition.RETRY_CHUNK.value,
        RepairDisposition.RETRY_SLICE.value,
        RepairDisposition.RETRY_LANGUAGE.value,
    }
)


@dataclass(frozen=True, slots=True)
class RepairPolicyCounters:
    triggered: int = 0
    suppressed: int = 0
    natural_repetition_suppressed: int = 0
    shadow_disagreements: int = 0
    expected_utility_blocks: int = 0


def summarize_policy_decisions(
    decisions: Iterable[RepairPolicyDecision | Mapping[str, Any]],
) -> RepairPolicyCounters:
    """Derive all policy counters from one immutable decision snapshot.

    These counters are report projections, not independent mutable state.  A
    single pass prevents logically related values from being calculated from
    different coordinator states and also makes restored payloads behave the
    same as live ``RepairPolicyDecision`` objects.
    """

    triggered = 0
    suppressed = 0
    natural_suppressed = 0
    shadow_disagreements = 0
    expected_utility_blocks = 0

    for decision in tuple(decisions):
        effective = _decision_value(decision, "effective_disposition")
        legacy = _decision_value(decision, "legacy_disposition")
        reason = _decision_value(decision, "reason")
        authorized = bool(_decision_field(decision, "authorized", False))

        effective_retry = effective in _RETRY_DISPOSITIONS
        legacy_retry = legacy in _RETRY_DISPOSITIONS
        is_suppressed = legacy_retry and not effective_retry

        if authorized and effective_retry:
            triggered += 1
        if is_suppressed:
            suppressed += 1
            if reason == RepairReason.NATURAL_REPETITION.value:
                natural_suppressed += 1
            if reason == RepairReason.EXPECTED_UTILITY_TOO_LOW.value:
                expected_utility_blocks += 1
        if effective != legacy:
            shadow_disagreements += 1

    return RepairPolicyCounters(
        triggered=triggered,
        suppressed=suppressed,
        natural_repetition_suppressed=natural_suppressed,
        shadow_disagreements=shadow_disagreements,
        expected_utility_blocks=expected_utility_blocks,
    )


def validate_repair_report(report: RepairReport) -> None:
    """Validate compute, provenance, and Stage 8 decision invariants.

    A report is a release artifact and a replay dataset source.  It must not be
    published when counters, selections, policy decisions, or event identities
    disagree, even if the final transcript itself was produced successfully.
    """

    budget = report.budget
    limits = budget.get("limits", {})
    if report.extra_decode_attempts > int(limits.get("max_attempts_per_job", report.extra_decode_attempts)):
        raise RuntimeError("Repair report violates max_attempts_per_job.")
    if report.chunk_repairs > int(limits.get("max_chunk_repairs", report.chunk_repairs)):
        raise RuntimeError("Repair report violates max_chunk_repairs.")
    if report.slice_repairs > int(limits.get("max_slice_repairs", report.slice_repairs)):
        raise RuntimeError("Repair report violates max_slice_repairs.")
    if report.language_retries > int(limits.get("max_language_retries", report.language_retries)):
        raise RuntimeError("Repair report violates max_language_retries.")
    if report.extra_decode_attempts != (
        report.chunk_repairs + report.slice_repairs + report.language_retries
    ):
        raise RuntimeError("Repair attempt counters do not add up.")

    completed_ids = set(report.completed_candidate_ids)
    if len(completed_ids) != len(report.completed_candidate_ids):
        raise RuntimeError("Repair report contains duplicate completed candidate IDs.")
    if not set(report.accepted_candidates.values()).issubset(completed_ids):
        raise RuntimeError("Repair report selections reference incomplete candidates.")
    if set(report.final_outcomes) != set(report.accepted_candidates):
        raise RuntimeError("Repair report outcomes do not match selected chunks.")

    summaries_by_id = {
        str(item.get("candidate_id", "")): item
        for item in report.candidate_summaries
        if isinstance(item, dict)
    }
    summary_ids = set(summaries_by_id)
    if "" in summary_ids:
        raise RuntimeError("Repair report contains a candidate summary without an ID.")
    if not summary_ids.issubset(completed_ids):
        raise RuntimeError("Repair report candidate summaries reference incomplete candidates.")

    # A policy decision can be rooted either in a full chunk decode or in a
    # localized baseline evaluation created by micro-rescue.  The latter is a
    # policy-evaluable candidate, but deliberately does not increment
    # ``primary_candidates`` because that counter represents ASR chunks and is
    # used by silence/throughput metrics.  Validate against the actual eligible
    # candidate set instead of conflating those two independent counters.
    policy_candidate_ids = {
        candidate_id
        for candidate_id, summary in summaries_by_id.items()
        if str(summary.get("action", ""))
        in {"primary_decode", "baseline_evaluation"}
    }

    decision_ids: set[str] = set()
    decision_chunks: set[str] = set()
    for payload in report.policy_decisions:
        _validate_policy_decision(
            payload,
            completed_ids,
            policy_candidate_ids,
            decision_ids,
            decision_chunks,
        )

    decision_count = len(report.policy_decisions)
    if decision_count > len(policy_candidate_ids):
        raise RuntimeError(
            "Repair report has more policy decisions than policy-evaluable candidates."
        )

    derived_counters = summarize_policy_decisions(report.policy_decisions)
    _require_counter(
        "policy_triggered_repairs",
        report.policy_triggered_repairs,
        derived_counters.triggered,
    )
    _require_counter(
        "policy_suppressed_repairs",
        report.policy_suppressed_repairs,
        derived_counters.suppressed,
    )
    _require_counter(
        "natural_repetition_suppressed",
        report.natural_repetition_suppressed,
        derived_counters.natural_repetition_suppressed,
    )
    _require_counter(
        "shadow_disagreements",
        report.shadow_disagreements,
        derived_counters.shadow_disagreements,
    )
    _require_counter(
        "expected_utility_blocks",
        report.expected_utility_blocks,
        derived_counters.expected_utility_blocks,
    )
    if report.no_op_retry_attempts + report.material_retry_candidates > report.extra_decode_attempts:
        raise RuntimeError("Repair retry materiality counters exceed decode attempts.")
    if report.equivalent_retry_candidates > report.extra_decode_attempts:
        raise RuntimeError("Equivalent retry count exceeds decode attempts.")

    if report.event_schema_version != EVENT_SCHEMA_VERSION:
        raise RuntimeError("Repair report event schema version is unsupported.")
    event_ids: set[str] = set()
    event_chunks: set[str] = set()
    for event in report.repair_events:
        _validate_repair_event(
            event,
            report=report,
            completed_ids=completed_ids,
            event_ids=event_ids,
            event_chunks=event_chunks,
        )
    if decision_chunks - event_chunks:
        raise RuntimeError("Repair policy decisions are missing from the event dataset.")


def _require_counter(name: str, actual: int, expected: int) -> None:
    if actual != expected:
        raise RuntimeError(
            f"Repair report counter {name!r} is inconsistent: " f"reported={actual}, derived={expected}."
        )


def _decision_field(
    decision: RepairPolicyDecision | Mapping[str, Any],
    name: str,
    default: object = None,
) -> object:
    if isinstance(decision, Mapping):
        return decision.get(name, default)
    return getattr(decision, name, default)


def _decision_value(
    decision: RepairPolicyDecision | Mapping[str, Any],
    name: str,
) -> str:
    value = _decision_field(decision, name, "")
    enum_value = getattr(value, "value", value)
    return str(enum_value)


def _validate_policy_decision(
    payload: dict[str, Any],
    completed_ids: set[str],
    policy_candidate_ids: set[str],
    decision_ids: set[str],
    decision_chunks: set[str],
) -> None:
    decision_id = str(payload.get("decision_id", ""))
    chunk_id = str(payload.get("chunk_id", ""))
    candidate_id = str(payload.get("candidate_id", ""))
    if not decision_id or not chunk_id or not candidate_id:
        raise RuntimeError("Repair policy decision identity is incomplete.")
    if decision_id in decision_ids:
        raise RuntimeError("Repair policy decision IDs are not unique.")
    if chunk_id in decision_chunks:
        raise RuntimeError("Repair report contains multiple policy decisions for one chunk.")
    if candidate_id not in completed_ids:
        raise RuntimeError("Repair policy decision references an incomplete candidate.")
    if candidate_id not in policy_candidate_ids:
        raise RuntimeError(
            "Repair policy decision references a non-evaluable candidate action."
        )
    expected_utility = float(payload.get("expected_utility", 0.0) or 0.0)
    if not -2.0 <= expected_utility <= 2.0:
        raise RuntimeError("Repair policy expected utility is outside the valid range.")
    effective = str(payload.get("effective_disposition", ""))
    legacy = str(payload.get("legacy_disposition", ""))
    valid_dispositions = {item.value for item in RepairDisposition}
    if effective not in valid_dispositions or legacy not in valid_dispositions:
        raise RuntimeError("Repair policy decision contains an unknown disposition.")

    authorized = bool(payload.get("authorized"))
    effective_retry = effective in _RETRY_DISPOSITIONS
    if authorized != effective_retry:
        raise RuntimeError("Repair policy authorization disagrees with the effective disposition.")
    if bool(payload.get("shadow_disagreement")) != (effective != legacy):
        raise RuntimeError("Repair policy shadow flag disagrees with effective and legacy dispositions.")
    decision_ids.add(decision_id)
    decision_chunks.add(chunk_id)


def _validate_repair_event(
    event: dict[str, Any],
    *,
    report: RepairReport,
    completed_ids: set[str],
    event_ids: set[str],
    event_chunks: set[str],
) -> None:
    if int(event.get("event_schema_version", 0) or 0) != EVENT_SCHEMA_VERSION:
        raise RuntimeError("Repair event schema version is unsupported.")
    event_id = str(event.get("event_id", ""))
    chunk_id = str(event.get("chunk_id", ""))
    if not event_id or not chunk_id:
        raise RuntimeError("Repair event identity is incomplete.")
    if event_id in event_ids:
        raise RuntimeError("Repair event IDs are not unique.")
    if chunk_id in event_chunks:
        raise RuntimeError("Repair event dataset contains duplicate chunk events.")
    if str(event.get("policy_version", "")) != report.policy_version:
        raise RuntimeError("Repair event policy version differs from the report.")

    candidates: list[dict[str, Any]] = []
    primary = event.get("primary_candidate")
    if isinstance(primary, dict):
        candidates.append(primary)
    candidates.extend(item for item in event.get("retry_candidates", []) if isinstance(item, dict))
    selected = event.get("selected_candidate")
    if isinstance(selected, dict):
        candidates.append(selected)
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id", ""))
        if not candidate_id or candidate_id not in completed_ids:
            raise RuntimeError("Repair event references an incomplete candidate.")
        if str(candidate.get("chunk_id", "")) != chunk_id:
            raise RuntimeError("Repair event candidate belongs to another chunk.")

    decode_cost = float(event.get("decode_cost_seconds", 0.0) or 0.0)
    extra_audio = float(event.get("extra_audio_seconds", 0.0) or 0.0)
    if decode_cost < 0.0 or extra_audio < 0.0:
        raise RuntimeError("Repair event contains a negative decode cost.")
    event_ids.add(event_id)
    event_chunks.add(chunk_id)
