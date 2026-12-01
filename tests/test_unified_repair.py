from __future__ import annotations

import logging
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from app.core.asr_orchestrator import ASROrchestrator
from app.core.config import AppConfig
from app.core.micro_rescue import MicroRescueController
from app.core.models import (
    AudioQualityReport,
    ChunkQualityAudioFeatures,
    HardwareResources,
    QualityDecision,
    QualityDecisionStatus,
    TranscriptSegment,
)
from app.evaluation import RepairEvaluationSample, calculate_repair_evaluation_metrics
from app.planning import ExecutionPlanner
from app.postprocess.quality_checker import result_quality_summary
from app.repair import (
    RepairAction,
    RepairBudgetLimits,
    RepairCancelledError,
    RepairCoordinator,
    RepairInstruction,
    RepairOutcome,
    RepairReason,
    UnifiedRepairBudget,
)
from app.repair.ledger import RepairLedger


def _planning(tmp_path: Path):
    input_path = tmp_path / "sample.wav"
    input_path.write_bytes(b"unified-repair-audio")
    config = replace(
        AppConfig.from_env(),
        profile="realtime_quality",
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "jobs.sqlite3",
        explicit_overrides=(),
    )
    audio = AudioQualityReport(
        duration_seconds=120.0,
        mean_volume_db=-20.0,
        peak_volume_db=-2.0,
        sample_rate=16_000,
        channels=1,
        codec_name="pcm_s16le",
        format_name="wav",
        bit_rate=256_000,
        estimated_snr_db=18.0,
        speech_ratio=0.7,
        silence_ratio=0.3,
        clipping_risk=False,
        low_volume_risk=False,
        risk_level="low",
        recommendations=[],
    )
    hardware = HardwareResources(
        cuda_available=False,
        cuda_device_count=0,
        cpu_count=8,
        available_ram_bytes=8 * 1024**3,
        supported_compute_types={"cpu": ["float32", "int8"]},
    )
    return ExecutionPlanner().resolve(
        input_path=input_path,
        config=config,
        audio_quality=audio,
        hardware_resources=hardware,
        initial_prompt=None,
    )


def _features(*, chunk_index: int = 0, chunk_start: float = 0.0) -> ChunkQualityAudioFeatures:
    return ChunkQualityAudioFeatures(
        chunk_index=chunk_index,
        total_chunks=2,
        chunk_start=chunk_start,
        chunk_duration=5.0,
        speech_window_count=1,
        speech_duration=4.0,
        expected_language="en",
        detected_language="en",
        language_probability=0.99,
        source="test",
    )


def _candidate(
    coordinator: RepairCoordinator,
    *,
    chunk_id: str,
    action: RepairAction,
    status: QualityDecisionStatus,
    text: str,
    score: int,
    attempt_index: int,
    parent_candidate_id: str | None = None,
    no_speech: float | None = 0.1,
    avg_logprob: float | None = -0.2,
    flags: list[str] | None = None,
):
    segment = TranscriptSegment(
        id=1,
        start=0.0,
        end=1.0,
        text=text,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech,
        quality_flags=list(flags or []),
    )
    decision = QualityDecision(
        status=status,
        score=score,
        flags=list(flags or []),
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech,
        detected_language="en",
        language_probability=0.99,
        word_count=len(text.split()),
        repetition_score=0.5 if "repetition_loop" in (flags or []) else 0.0,
    )
    return coordinator.create_candidate(
        chunk_id=chunk_id,
        action=action,
        parent_candidate_id=parent_candidate_id,
        reason=RepairReason.NONE,
        segments=[] if not text else [segment],
        decision=decision,
        features=_features(chunk_index=attempt_index - 1),
        language="en",
        language_probability=0.99,
        decode_options={"strategy_name": action.value, "attempt": attempt_index},
        processing_seconds=0.1,
        extra_audio_seconds=0.0 if action is RepairAction.PRIMARY_DECODE else 5.0,
        attempt_index=attempt_index,
        strategy_name=action.value,
    )


def _instruction(
    *,
    chunk_id: str,
    action: RepairAction,
    parent_candidate_id: str,
    strategy: str,
) -> RepairInstruction:
    return RepairInstruction(
        chunk_id=chunk_id,
        action=action,
        reason=(
            RepairReason.LANGUAGE_UNCERTAINTY
            if action is RepairAction.LANGUAGE_RETRY
            else RepairReason.LOCALIZED_DEFECT
            if action is RepairAction.SLICE_REPAIR
            else RepairReason.LOW_CONFIDENCE
        ),
        strategy_name=strategy,
        parent_candidate_id=parent_candidate_id,
        audio_start=0.0,
        audio_end=5.0,
        temperature=0.0,
        beam_size=2,
        best_of=1,
        condition_on_previous_text=False,
        vad_filter=False,
        language="en" if action is RepairAction.LANGUAGE_RETRY else None,
    )


def test_global_budget_is_shared_by_all_repair_actions() -> None:
    budget = UnifiedRepairBudget(
        RepairBudgetLimits(
            max_chunk_repairs=1,
            max_slice_repairs=1,
            max_language_retries=1,
            max_attempts_per_chunk=1,
            max_attempts_per_job=2,
            max_extra_audio_seconds=20.0,
            max_wall_seconds=10.0,
        )
    )
    first = budget.try_reserve(
        chunk_id="chunk:1",
        action=RepairAction.CHUNK_RETRY,
        reason=RepairReason.LOW_CONFIDENCE,
        audio_seconds=5.0,
    )
    assert first.allowed and first.reservation is not None
    budget.commit(first.reservation, wall_seconds=1.0)

    second = budget.try_reserve(
        chunk_id="segment:2",
        action=RepairAction.SLICE_REPAIR,
        reason=RepairReason.LOCALIZED_DEFECT,
        audio_seconds=2.0,
    )
    assert second.allowed and second.reservation is not None
    budget.commit(second.reservation, wall_seconds=0.5)

    blocked = budget.try_reserve(
        chunk_id="chunk:3",
        action=RepairAction.LANGUAGE_RETRY,
        reason=RepairReason.LANGUAGE_UNCERTAINTY,
        audio_seconds=5.0,
    )
    assert blocked.allowed is False
    assert blocked.blocked_reason == "max_attempts_per_job"
    assert budget.snapshot().attempts_used == 2


def test_cancellation_after_decode_keeps_paid_attempt_accounted(tmp_path: Path) -> None:
    planning = _planning(tmp_path)
    cancelled = False
    coordinator = RepairCoordinator(
        execution_plan=planning.plan,
        cancellation_check=lambda: cancelled,
    )
    primary = _candidate(
        coordinator,
        chunk_id="chunk:cancel",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.NEEDS_RETRY,
        text="weak text",
        score=20,
        attempt_index=1,
        avg_logprob=-2.0,
        flags=["low_confidence"],
    )
    instruction = _instruction(
        chunk_id=primary.chunk_id,
        action=RepairAction.CHUNK_RETRY,
        parent_candidate_id=primary.candidate_id,
        strategy="quality_retry",
    )
    authorization = coordinator.authorize(instruction)
    assert authorization.allowed and authorization.reservation is not None

    cancelled = True
    repair = _candidate(
        coordinator,
        chunk_id=primary.chunk_id,
        action=RepairAction.CHUNK_RETRY,
        status=QualityDecisionStatus.PASS,
        text="better text",
        score=95,
        attempt_index=2,
        parent_candidate_id=primary.candidate_id,
    )
    with pytest.raises(RepairCancelledError):
        coordinator.commit_attempt(
            reservation=authorization.reservation,
            candidate=repair,
            wall_seconds=0.2,
            instruction=instruction,
        )
    snapshot = coordinator.budget.snapshot()
    assert snapshot.reservations_active == 0
    assert snapshot.attempts_used == 1
    assert coordinator.candidate_by_id(repair.candidate_id) == repair


def test_confirmed_silence_is_terminal_and_beats_hallucinated_text(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_planning(tmp_path).plan)
    hallucination = _candidate(
        coordinator,
        chunk_id="chunk:silence",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.NEEDS_RETRY,
        text="subscribe subscribe subscribe",
        score=10,
        attempt_index=1,
        no_speech=0.95,
        avg_logprob=-2.0,
        flags=["possible_no_speech_hallucination", "repetition_loop"],
    )
    instruction = _instruction(
        chunk_id=hallucination.chunk_id,
        action=RepairAction.CHUNK_RETRY,
        parent_candidate_id=hallucination.candidate_id,
        strategy="silence_confirmation_retry",
    )
    authorization = coordinator.authorize(instruction)
    assert authorization.allowed and authorization.reservation is not None
    silence = _candidate(
        coordinator,
        chunk_id="chunk:silence",
        action=RepairAction.CHUNK_RETRY,
        status=QualityDecisionStatus.SILENCE_DROP,
        text="",
        score=90,
        attempt_index=2,
        parent_candidate_id=hallucination.candidate_id,
        no_speech=0.98,
        flags=["silence_drop_candidate"],
    )
    coordinator.commit_attempt(
        reservation=authorization.reservation,
        candidate=silence,
        wall_seconds=0.1,
        instruction=instruction,
    )
    selection = coordinator.select(
        chunk_id="chunk:silence",
        candidates=[hallucination, silence],
    )
    assert silence.outcome is RepairOutcome.CONFIRMED_SILENCE
    assert selection.selected.candidate_id == silence.candidate_id


def test_repair_state_prevents_repeating_paid_instruction(tmp_path: Path) -> None:
    planning = _planning(tmp_path)
    first = RepairCoordinator(execution_plan=planning.plan)
    primary = _candidate(
        first,
        chunk_id="chunk:resume",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.NEEDS_RETRY,
        text="bad bad bad",
        score=15,
        attempt_index=1,
        avg_logprob=-1.8,
        flags=["repetition_loop"],
    )
    instruction = _instruction(
        chunk_id=primary.chunk_id,
        action=RepairAction.CHUNK_RETRY,
        parent_candidate_id=primary.candidate_id,
        strategy="anti_loop_retry",
    )
    authorization = first.authorize(instruction)
    assert authorization.allowed and authorization.reservation is not None
    repaired = _candidate(
        first,
        chunk_id=primary.chunk_id,
        action=RepairAction.CHUNK_RETRY,
        status=QualityDecisionStatus.PASS,
        text="good transcript",
        score=97,
        attempt_index=2,
        parent_candidate_id=primary.candidate_id,
    )
    first.commit_attempt(
        reservation=authorization.reservation,
        candidate=repaired,
        wall_seconds=0.2,
        instruction=instruction,
    )
    first.select(chunk_id=primary.chunk_id, candidates=[primary, repaired])
    state = first.state_dict()

    restored = RepairCoordinator(execution_plan=planning.plan)
    restored.restore(state)
    replay = restored.authorize(instruction)
    assert replay.allowed is False
    assert replay.blocked_reason == "already_completed"
    assert replay.existing_candidate_id == repaired.candidate_id
    assert restored.candidate_for_instruction(instruction) == repaired
    assert restored.budget.snapshot().attempts_used == 1

    restored.checkpoint_chunk(primary.chunk_id)
    pruned = restored.state_dict()
    assert pruned["candidates"] == {}
    assert pruned["instruction_results"] == {}
    assert pruned["accepted_candidates"][primary.chunk_id] == repaired.candidate_id


def test_ledger_restore_rejects_tampering(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_planning(tmp_path).plan)
    primary = _candidate(
        coordinator,
        chunk_id="chunk:ledger",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.PASS,
        text="clean",
        score=99,
        attempt_index=1,
    )
    coordinator.select(chunk_id=primary.chunk_id, candidates=[primary])
    payload = coordinator.ledger.to_dict()
    restored = RepairLedger()
    restored.restore(payload)
    assert restored.hash == coordinator.ledger.hash

    payload["entries"][0]["explanation"] = "tampered"
    with pytest.raises(RuntimeError, match="hash mismatch"):
        RepairLedger().restore(payload)


def test_orchestrator_reuses_durable_retry_candidate_after_resume(tmp_path: Path) -> None:
    planning = _planning(tmp_path)

    class FakeEngine:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe_chunk(self, _chunk: object, **kwargs: object):
            self.calls += 1
            options = kwargs["decode_options"]
            if getattr(options, "strategy_name", "").startswith("primary_"):
                return (
                    [
                        TranscriptSegment(
                            id=1,
                            start=0.0,
                            end=4.0,
                            text="echo echo echo echo echo echo",
                            avg_logprob=-2.0,
                            no_speech_prob=0.1,
                            compression_ratio=4.0,
                        )
                    ],
                    "en",
                    0.99,
                    {"inference_seconds": 0.1},
                )
            return (
                [
                    TranscriptSegment(
                        id=1,
                        start=0.0,
                        end=4.0,
                        text="clean transcript",
                        avg_logprob=-0.1,
                        no_speech_prob=0.01,
                        compression_ratio=1.1,
                    )
                ],
                "en",
                0.99,
                {"inference_seconds": 0.2},
            )

    first_engine = FakeEngine()
    first_coordinator = RepairCoordinator(execution_plan=planning.plan)
    first_orchestrator = ASROrchestrator(
        engine=first_engine,
        runtime=planning.runtime,
        config=planning.effective_config,
        logger=logging.getLogger("test.repair.resume.first"),
        execution_plan=planning.plan,
        repair_coordinator=first_coordinator,
    )
    first_result = first_orchestrator.transcribe_chunk(
        object(),
        chunk_start_seconds=0.0,
        chunk_duration=5.0,
        drop_overlap_before=0.0,
        speech_window_count=1,
        speech_duration=4.0,
        chunk_index=0,
        total_chunks=1,
        source="external_vad",
        internal_vad_allowed=False,
    )
    assert first_engine.calls >= 2
    assert "clean transcript" in " ".join(segment.text for segment in first_result.segments)

    restored_coordinator = RepairCoordinator(execution_plan=planning.plan)
    restored_coordinator.restore(first_coordinator.state_dict())
    second_engine = FakeEngine()
    second_orchestrator = ASROrchestrator(
        engine=second_engine,
        runtime=planning.runtime,
        config=planning.effective_config,
        logger=logging.getLogger("test.repair.resume.second"),
        execution_plan=planning.plan,
        repair_coordinator=restored_coordinator,
    )
    second_result = second_orchestrator.transcribe_chunk(
        object(),
        chunk_start_seconds=0.0,
        chunk_duration=5.0,
        drop_overlap_before=0.0,
        speech_window_count=1,
        speech_duration=4.0,
        chunk_index=0,
        total_chunks=1,
        source="external_vad",
        internal_vad_allowed=False,
    )
    assert second_engine.calls == 1
    assert "clean transcript" in " ".join(segment.text for segment in second_result.segments)
    assert restored_coordinator.budget.snapshot().attempts_used == 1


def test_empty_micro_rescue_finalizes_shared_reservation(tmp_path: Path) -> None:
    planning = _planning(tmp_path)
    coordinator = RepairCoordinator(execution_plan=planning.plan)

    class EmptyEngine:
        def transcribe_chunk(self, _audio: object, **_kwargs: object):
            return [], "ru", 0.99, {"inference_seconds": 0.01}

    controller = MicroRescueController(
        engine=EmptyEngine(),
        config=planning.effective_config,
        logger=logging.getLogger("test.repair.micro-empty"),
        execution_plan=planning.plan,
        repair_coordinator=coordinator,
    )
    segment = TranscriptSegment(
        id=1,
        start=0.5,
        end=1.5,
        text="unusual foreign fragment",
        avg_logprob=-1.5,
        no_speech_prob=0.8,
        quality_flags=["language_drift_risk", "orchestrator_review"],
    )
    _updated, report = controller.run(
        audio=np.zeros(32_000, dtype=np.float32),
        sample_rate=16_000,
        segments=[segment],
        file_language="ru",
        language_probability=0.99,
    )
    snapshot = coordinator.budget.snapshot()
    assert report.attempted == 1
    assert snapshot.reservations_active == 0
    assert snapshot.attempts_used == 1


def test_empty_transcript_requires_review_without_confirmed_silence() -> None:
    unexpected = result_quality_summary([], repair_report={"confirmed_silence": 0})
    assert unexpected["score"] == 0
    assert unexpected["quality_state"] == "review_required"

    silence = result_quality_summary(
        [],
        repair_report={
            "primary_candidates": 1,
            "confirmed_silence": 1,
            "review_required": 0,
            "budget_exhausted": 0,
        },
    )
    assert silence["score"] == 100
    assert silence["quality_state"] == "no_speech_confirmed"


def test_repair_evaluation_metrics_measure_quality_and_cost() -> None:
    metrics = calculate_repair_evaluation_metrics(
        [
            RepairEvaluationSample(
                accepted=True,
                reference_has_speech=True,
                predicted_silence=False,
                wer_before=0.5,
                wer_after=0.1,
                cer_before=0.3,
                cer_after=0.05,
                hallucination_signals_before=2,
                hallucination_signals_after=0,
                repetition_ratio_before=0.4,
                repetition_ratio_after=0.05,
            ),
            RepairEvaluationSample(
                accepted=True,
                reference_has_speech=True,
                predicted_silence=False,
                wer_before=0.1,
                wer_after=0.2,
            ),
            RepairEvaluationSample(
                accepted=True,
                reference_has_speech=False,
                predicted_silence=True,
            ),
        ],
        audio_duration_seconds=3600.0,
        extra_decode_audio_seconds=90.0,
        repair_wall_seconds=30.0,
        review_required_count=1,
        budget_exhausted_count=1,
        decision_count=10,
    )
    assert metrics.improved_repairs == 1
    assert metrics.harmful_repairs == 1
    assert metrics.repair_acceptance_precision == 0.5
    assert metrics.confirmed_silence_precision == 1.0
    assert metrics.hallucination_reduction_rate == 1.0
    assert metrics.extra_decode_seconds_per_audio_hour == 90.0
    assert metrics.repair_wall_seconds_per_audio_hour == 30.0
    assert metrics.review_required_rate == 0.1
    assert metrics.budget_exhaustion_rate == 0.1


def test_repair_plan_is_frozen_and_versions_are_advanced(tmp_path: Path) -> None:
    plan = _planning(tmp_path).plan
    assert plan.plan_version == "7"
    assert plan.planner_version == "execution-planner-v7"
    assert plan.repair.repair_policy_version == "repair-policy-v3"
    assert plan.repair.max_total_repair_attempts == (
        plan.repair.max_chunk_retries_per_job
        + plan.repair.max_slice_repairs
        + plan.repair.max_language_retries
    )
    readonly_field = "max_total_repair_attempts"
    with pytest.raises(FrozenInstanceError):
        setattr(plan.repair, readonly_field, 999)


def test_repair_state_hash_rejects_budget_tampering(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_planning(tmp_path).plan)
    primary = _candidate(
        coordinator,
        chunk_id="chunk:state-hash",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.PASS,
        text="stable transcript",
        score=98,
        attempt_index=1,
    )
    coordinator.select(chunk_id=primary.chunk_id, candidates=[primary])
    state = coordinator.state_dict()
    assert state["comparator_version"] == "repair-candidate-comparator-v3"
    state["budget"]["attempts_used"] = 1

    restored_path = tmp_path / "restored"
    restored_path.mkdir()
    with pytest.raises(RuntimeError, match="state hash mismatch"):
        RepairCoordinator(execution_plan=_planning(restored_path).plan).restore(state)


def test_persistence_failure_after_commit_does_not_reopen_reservation(tmp_path: Path) -> None:
    from app.repair import RepairStatePersistenceError

    planning = _planning(tmp_path)
    coordinator = RepairCoordinator(
        execution_plan=planning.plan,
        state_callback=lambda _state: (_ for _ in ()).throw(OSError("disk unavailable")),
    )
    primary = _candidate(
        coordinator,
        chunk_id="chunk:persistence",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.NEEDS_RETRY,
        text="weak transcript",
        score=20,
        attempt_index=1,
        flags=["low_confidence"],
    )
    instruction = _instruction(
        chunk_id=primary.chunk_id,
        action=RepairAction.CHUNK_RETRY,
        parent_candidate_id=primary.candidate_id,
        strategy="quality_retry",
    )
    authorization = coordinator.authorize(instruction)
    assert authorization.allowed and authorization.reservation is not None
    candidate = _candidate(
        coordinator,
        chunk_id=primary.chunk_id,
        action=RepairAction.CHUNK_RETRY,
        status=QualityDecisionStatus.PASS,
        text="better transcript",
        score=95,
        attempt_index=2,
        parent_candidate_id=primary.candidate_id,
    )

    with pytest.raises(RepairStatePersistenceError, match="disk unavailable"):
        coordinator.commit_attempt(
            reservation=authorization.reservation,
            candidate=candidate,
            wall_seconds=0.2,
            instruction=instruction,
        )

    assert coordinator.budget.is_pending(authorization.reservation) is False
    assert coordinator.budget.snapshot().attempts_used == 1
    assert coordinator.candidate_by_id(candidate.candidate_id) == candidate


def test_unresolved_candidate_finishes_as_review_or_budget_exhausted(tmp_path: Path) -> None:
    planning = _planning(tmp_path)
    review_coordinator = RepairCoordinator(execution_plan=planning.plan)
    review_primary = _candidate(
        review_coordinator,
        chunk_id="chunk:review",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.NEEDS_RETRY,
        text="uncertain transcript",
        score=25,
        attempt_index=1,
        flags=["low_confidence"],
    )
    review_selection = review_coordinator.select(
        chunk_id=review_primary.chunk_id,
        candidates=[review_primary],
    )
    assert review_selection.final_outcome is RepairOutcome.REVIEW_REQUIRED

    exhausted_coordinator = RepairCoordinator(execution_plan=planning.plan)
    exhausted_primary = _candidate(
        exhausted_coordinator,
        chunk_id="chunk:budget",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.NEEDS_RETRY,
        text="uncertain transcript",
        score=25,
        attempt_index=1,
        flags=["low_confidence"],
    )
    blocked_instruction = _instruction(
        chunk_id=exhausted_primary.chunk_id,
        action=RepairAction.CHUNK_RETRY,
        parent_candidate_id=exhausted_primary.candidate_id,
        strategy="blocked_retry",
    )
    blocked = exhausted_coordinator.authorize(
        blocked_instruction,
        speed_governor_active=True,
    )
    assert blocked.allowed is False
    exhausted_selection = exhausted_coordinator.select(
        chunk_id=exhausted_primary.chunk_id,
        candidates=[exhausted_primary],
    )
    assert exhausted_selection.final_outcome is RepairOutcome.BUDGET_EXHAUSTED


def test_micro_rescue_baseline_does_not_inflate_primary_decode_count(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_planning(tmp_path).plan)
    baseline = _candidate(
        coordinator,
        chunk_id="segment:42",
        action=RepairAction.BASELINE_EVALUATION,
        status=QualityDecisionStatus.REVIEW_ONLY,
        text="localized fragment",
        score=50,
        attempt_index=1,
    )
    coordinator.select(chunk_id=baseline.chunk_id, candidates=[baseline])
    report = coordinator.build_report()
    assert report.primary_candidates == 0
    assert len(report.completed_candidate_ids) == 1


def test_instruction_identity_is_independent_of_nondeterministic_parent_candidate() -> None:
    first = _instruction(
        chunk_id="chunk:identity",
        action=RepairAction.CHUNK_RETRY,
        parent_candidate_id="parent-one",
        strategy="stable_retry",
    )
    second = _instruction(
        chunk_id="chunk:identity",
        action=RepairAction.CHUNK_RETRY,
        parent_candidate_id="parent-two",
        strategy="stable_retry",
    )
    assert first.instruction_id == second.instruction_id


def test_confirmed_silence_precision_ignores_rejected_predictions() -> None:
    metrics = calculate_repair_evaluation_metrics(
        [
            RepairEvaluationSample(
                accepted=True,
                reference_has_speech=False,
                predicted_silence=True,
            ),
            RepairEvaluationSample(
                accepted=False,
                reference_has_speech=True,
                predicted_silence=True,
            ),
        ],
        audio_duration_seconds=3600.0,
        extra_decode_audio_seconds=0.0,
        repair_wall_seconds=0.0,
    )
    assert metrics.confirmed_silence_precision == 1.0


def test_empty_result_is_not_globally_confirmed_when_only_some_chunks_are_silent() -> None:
    summary = result_quality_summary(
        [],
        repair_report={
            "primary_candidates": 2,
            "confirmed_silence": 1,
            "review_required": 1,
            "budget_exhausted": 0,
        },
    )
    assert summary["score"] == 0
    assert summary["quality_state"] == "review_required"


def test_empty_high_no_speech_requires_independent_silence_evidence(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_planning(tmp_path).plan)
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:correlated-silence",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.NEEDS_RETRY,
        text="",
        score=10,
        attempt_index=1,
        no_speech=0.98,
        flags=["low_confidence"],
    )
    assert candidate.evidence.speech_expected is True
    assert candidate.outcome is RepairOutcome.NEEDS_CHUNK_REPAIR


def test_checkpoint_rejects_tampered_repair_state_identity(tmp_path: Path) -> None:
    from app.storage.checkpoints import load_checkpoint, save_checkpoint

    coordinator = RepairCoordinator(execution_plan=_planning(tmp_path).plan)
    primary = _candidate(
        coordinator,
        chunk_id="chunk:checkpoint-state",
        action=RepairAction.PRIMARY_DECODE,
        status=QualityDecisionStatus.PASS,
        text="stable transcript",
        score=99,
        attempt_index=1,
    )
    coordinator.select(chunk_id=primary.chunk_id, candidates=[primary])
    state = coordinator.state_dict()
    checkpoint = tmp_path / "repair-checkpoint.json"
    save_checkpoint(
        checkpoint,
        job_id="repair-job",
        chunk_index=0,
        status="done",
        segments=[],
        detected_language="en",
        language_probability=0.99,
        speech_windows_count=1,
        speech_duration=1.0,
        plan_version="3",
        plan_hash="a" * 64,
        input_fingerprint="b" * 64,
        prepared_audio_fingerprint="c" * 64,
        model_identity="small:cpu:int8:standard",
        execution_id="run-one",
        segmentation_owner="external_vad",
        speech_window_plan_hash="d" * 64,
        chunk_plan_hash="e" * 64,
        repair_policy_version=coordinator.policy_version,
        repair_ledger_hash=state["ledger_hash"],
        repair_state_hash=state["state_hash"],
        repair_state=state,
    )
    payload = checkpoint.read_text(encoding="utf-8")
    checkpoint.write_text(
        payload.replace(state["state_hash"], "f" * 64, 1),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="repair state hash mismatch"):
        load_checkpoint(checkpoint)


def test_atomic_json_write_preserves_published_file_on_serialization_failure(tmp_path: Path) -> None:
    from app.storage.manifest import read_json, write_json

    path = tmp_path / "manifest.json"
    write_json(path, {"version": 1, "status": "stable"})
    with pytest.raises(TypeError):
        write_json(path, {"unserializable": object()})
    assert read_json(path) == {"version": 1, "status": "stable"}
    assert not path.with_suffix(".json.tmp").exists()
