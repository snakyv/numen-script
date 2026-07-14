from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from app.core.config import AppConfig
from app.core.models import (
    AudioQualityReport,
    ChunkQualityAudioFeatures,
    HardwareResources,
    QualityDecision,
    QualityDecisionStatus,
    TranscriptSegment,
)
from app.planning import ExecutionPlanner
from app.repair import (
    RepairAction,
    RepairCoordinator,
    RepairOutcome,
    RepairReason,
    analyze_repetition,
)
from app.repair.equivalence import CandidateEquivalence
from app.repair.events import (
    events_from_repair_report,
    read_repair_events_jsonl,
    write_repair_events_jsonl,
)
from app.repair.repetition import RepetitionKind
from app.repair.replay import replay_repair_events


def _plan(tmp_path: Path):
    source = tmp_path / "sample.wav"
    source.write_bytes(b"stage8-repair-precision")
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
        speech_ratio=0.8,
        silence_ratio=0.2,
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
    return (
        ExecutionPlanner()
        .resolve(
            input_path=source,
            config=config,
            audio_quality=audio,
            hardware_resources=hardware,
            initial_prompt=None,
        )
        .plan
    )


def _candidate(
    coordinator: RepairCoordinator,
    *,
    chunk_id: str,
    text: str,
    status: QualityDecisionStatus = QualityDecisionStatus.NEEDS_RETRY,
    score: int = 100,
    avg_logprob: float = -0.25,
    compression_ratio: float = 1.4,
    flags: tuple[str, ...] = (),
    action: RepairAction = RepairAction.PRIMARY_DECODE,
    attempt_index: int = 1,
    parent_candidate_id: str | None = None,
):
    segment = TranscriptSegment(
        id=1,
        start=0.0,
        end=18.0,
        text=text,
        avg_logprob=avg_logprob,
        no_speech_prob=0.12,
        compression_ratio=compression_ratio,
        quality_flags=list(flags),
    )
    decision = QualityDecision(
        status=status,
        score=score,
        flags=list(flags),
        avg_logprob=avg_logprob,
        no_speech_prob=0.12,
        compression_ratio=compression_ratio,
        detected_language="en",
        language_probability=1.0,
        word_count=len(text.split()),
        repetition_score=0.31 if "repetition_loop" in flags else 0.0,
    )
    features = ChunkQualityAudioFeatures(
        chunk_index=0,
        total_chunks=1,
        chunk_start=0.0,
        chunk_duration=18.0,
        speech_window_count=1,
        speech_duration=16.0,
        expected_language="en",
        detected_language="en",
        language_probability=1.0,
        source="test",
    )
    return coordinator.create_candidate(
        chunk_id=chunk_id,
        action=action,
        parent_candidate_id=parent_candidate_id,
        reason=RepairReason.NONE,
        segments=[segment],
        decision=decision,
        features=features,
        language="en",
        language_probability=1.0,
        decode_options={"strategy_name": action.value},
        processing_seconds=1.0,
        extra_audio_seconds=0.0 if action is RepairAction.PRIMARY_DECODE else 18.0,
        attempt_index=attempt_index,
        strategy_name=action.value,
    )


def test_natural_repetition_is_not_a_decoder_loop() -> None:
    analysis = analyze_repetition(
        "I want to improve my soft skills, improve my creativity, and show my creativity to people",
        compression_ratio=1.42,
        avg_logprob=-0.25,
        legacy_flags=("repetition_loop",),
    )
    assert analysis.kind is RepetitionKind.NATURAL_REPETITION
    assert analysis.decoder_loop_score < 0.30
    assert analysis.natural_repetition_score > 0.60
    assert analysis.max_cycle_repetitions < 3


def test_structural_cycle_is_detected_as_decoder_loop() -> None:
    analysis = analyze_repetition(
        "I think that I think that I think that I think that",
        compression_ratio=2.6,
        avg_logprob=-1.1,
        legacy_flags=("repetition_loop",),
    )
    assert analysis.kind is RepetitionKind.DECODER_LOOP
    assert analysis.max_cycle_repetitions >= 4
    assert analysis.decoder_loop_score >= 0.62
    assert analysis.repeated_span_ratio >= 0.9


def test_natural_repetition_guard_suppresses_paid_retry(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:natural",
        text=(
            "to improve my soft skills to improve my creativity that I can show my creativity "
            "to people not hide this inside of me"
        ),
        flags=("repetition_loop",),
    )
    instructions = coordinator.chunk_instructions(
        candidate,
        internal_vad_allowed=False,
        retry_beam_size=4,
        retry_best_of=1,
        initial_prompt=None,
    )
    assert instructions == ()
    assert candidate.outcome is RepairOutcome.ACCEPTED
    report = coordinator.build_report().to_dict()
    assert report["natural_repetition_suppressed"] == 1
    assert report["policy_suppressed_repairs"] == 1
    assert report["shadow_disagreements"] == 1


def test_true_decoder_loop_authorizes_one_retry(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:loop",
        text="I think that I think that I think that I think that",
        score=35,
        avg_logprob=-1.1,
        compression_ratio=2.6,
        flags=("repetition_loop", "high_compression_ratio", "low_confidence"),
    )
    instructions = coordinator.chunk_instructions(
        candidate,
        internal_vad_allowed=False,
        retry_beam_size=4,
        retry_best_of=1,
        initial_prompt=None,
    )
    assert len(instructions) == 1
    assert instructions[0].strategy_name == "structural_loop_retry_v2"
    assert instructions[0].expected_utility is not None
    assert instructions[0].expected_utility > 0.14


def test_candidate_equivalence_rejects_punctuation_only_retry(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    primary = _candidate(
        coordinator,
        chunk_id="chunk:equivalent",
        text="We improve our soft skills and creativity",
        status=QualityDecisionStatus.NEEDS_RETRY,
        score=45,
        avg_logprob=-1.5,
        flags=("low_confidence", "orchestrator_danger"),
    )
    retry = _candidate(
        coordinator,
        chunk_id=primary.chunk_id,
        text="We improve our soft skills, and creativity.",
        status=QualityDecisionStatus.PASS,
        score=95,
        avg_logprob=-0.2,
        action=RepairAction.CHUNK_RETRY,
        attempt_index=2,
        parent_candidate_id=primary.candidate_id,
    )
    authorization = coordinator.authorize(
        coordinator.chunk_instructions(
            primary,
            internal_vad_allowed=False,
            retry_beam_size=4,
            retry_best_of=1,
            initial_prompt=None,
        )[0]
    )
    assert authorization.reservation is not None
    coordinator.commit_attempt(
        reservation=authorization.reservation,
        candidate=retry,
        wall_seconds=0.1,
    )
    selection = coordinator.select(chunk_id=primary.chunk_id, candidates=[primary, retry])
    assert selection.selected.candidate_id == primary.candidate_id
    assert selection.candidate_equivalence == CandidateEquivalence.PUNCTUATION_ONLY.value
    assert selection.material_improvement is False


def test_repair_event_jsonl_is_round_trip_safe(tmp_path: Path) -> None:
    events = [
        {
            "event_schema_version": 1,
            "event_id": "event-1",
            "chunk_id": "chunk:1",
            "primary_candidate": None,
        }
    ]
    path = write_repair_events_jsonl(tmp_path / "repair_events.jsonl", events)
    assert read_repair_events_jsonl(path) == events


def test_stage7_report_replay_suppresses_known_no_op_retries() -> None:
    report_path = Path("tests/fixtures/stage7_no_op_repair_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    replay = replay_repair_events(events_from_repair_report(report))
    assert replay.old_retry_count == 2
    assert replay.new_retry_count == 0
    assert replay.suppressed_retry_count == 2
    assert replay.equivalent_retry_candidates == 2
    assert replay.estimated_decode_seconds_saved >= 20.0


def test_natural_repetition_does_not_mask_strong_acoustic_uncertainty(
    tmp_path: Path,
) -> None:
    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:natural-low-confidence",
        text=("to improve my soft skills to improve my creativity and show my creativity " "to other people"),
        score=35,
        avg_logprob=-1.45,
        flags=("repetition_loop", "low_confidence", "orchestrator_danger"),
    )
    coordinator.chunk_instructions(
        candidate,
        internal_vad_allowed=False,
        retry_beam_size=4,
        retry_best_of=1,
        initial_prompt=None,
    )
    decision = coordinator.build_report().policy_decisions[0]
    assert "acoustic_uncertainty" in decision["categories"]
    assert decision["reason"] != RepairReason.NATURAL_REPETITION.value
    assert decision["effective_disposition"] in {"retry_chunk", "review_only"}


def test_budget_opportunity_cost_increases_as_capacity_is_consumed(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:budget-value",
        text="I think that I think that I think that I think that",
        score=35,
        avg_logprob=-1.1,
        compression_ratio=2.6,
        flags=("repetition_loop", "high_compression_ratio", "low_confidence"),
    )
    policy = coordinator.policy
    full = policy.decide(
        candidate,
        remaining_job_retries=5,
        max_job_retries=5,
    )
    depleted = policy.decide(
        candidate,
        remaining_job_retries=1,
        max_job_retries=5,
    )
    assert full.authorized is True
    assert depleted.authorized is True
    assert depleted.opportunity_cost > full.opportunity_cost
    assert depleted.expected_utility < full.expected_utility


def test_policy_decision_survives_durable_state_restore(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    coordinator = RepairCoordinator(execution_plan=plan)
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:restore-policy",
        text="I think that I think that I think that I think that",
        score=35,
        avg_logprob=-1.1,
        compression_ratio=2.6,
        flags=("repetition_loop", "high_compression_ratio", "low_confidence"),
    )
    coordinator.chunk_instructions(
        candidate,
        internal_vad_allowed=False,
        retry_beam_size=4,
        retry_best_of=1,
        initial_prompt=None,
    )
    expected = coordinator.build_report().policy_decisions
    restored = RepairCoordinator(execution_plan=plan)
    restored.restore(coordinator.state_dict())
    assert restored.build_report().policy_decisions == expected


def test_material_retry_can_replace_damaged_primary(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    primary = _candidate(
        coordinator,
        chunk_id="chunk:material",
        text="I think that I think that I think that I think that",
        score=30,
        avg_logprob=-1.4,
        compression_ratio=2.8,
        flags=("repetition_loop", "high_compression_ratio", "low_confidence"),
    )
    instruction = coordinator.chunk_instructions(
        primary,
        internal_vad_allowed=False,
        retry_beam_size=4,
        retry_best_of=1,
        initial_prompt=None,
    )[0]
    authorization = coordinator.authorize(instruction)
    assert authorization.reservation is not None
    retry = _candidate(
        coordinator,
        chunk_id=primary.chunk_id,
        text="I think that this project can help me improve my communication skills",
        status=QualityDecisionStatus.PASS,
        score=96,
        avg_logprob=-0.18,
        compression_ratio=1.1,
        action=RepairAction.CHUNK_RETRY,
        attempt_index=2,
        parent_candidate_id=primary.candidate_id,
    )
    coordinator.commit_attempt(
        reservation=authorization.reservation,
        candidate=retry,
        wall_seconds=0.2,
        instruction=instruction,
    )
    selection = coordinator.select(chunk_id=primary.chunk_id, candidates=[primary, retry])
    assert selection.selected.candidate_id == retry.candidate_id
    assert selection.material_improvement is True
    assert selection.candidate_equivalence == CandidateEquivalence.MATERIAL.value


def test_stage8_metrics_expose_policy_precision_and_cost() -> None:
    from app.evaluation.repair_metrics import calculate_repair_evaluation_metrics

    metrics = calculate_repair_evaluation_metrics(
        [],
        audio_duration_seconds=120.0,
        extra_decode_audio_seconds=0.0,
        repair_wall_seconds=0.0,
        decision_count=4,
        extra_decode_attempts=0,
        policy_triggered_repairs=1,
        policy_suppressed_repairs=3,
        natural_repetition_suppressed=2,
        shadow_disagreements=2,
    )
    assert metrics.repair_trigger_rate == 0.25
    assert metrics.policy_suppression_rate == 0.75
    assert metrics.natural_repetition_false_positive_rate == 2 / 3
    assert metrics.shadow_disagreement_rate == 0.5


def test_repair_report_validation_accepts_consistent_stage8_provenance(
    tmp_path: Path,
) -> None:
    from app.repair.report import validate_repair_report

    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:valid-report",
        text="We improve our soft skills and improve our communication skills",
        flags=("repetition_loop",),
    )
    coordinator.chunk_instructions(
        candidate,
        internal_vad_allowed=False,
        retry_beam_size=4,
        retry_best_of=1,
        initial_prompt=None,
    )
    validate_repair_report(coordinator.build_report())


def test_repair_report_validation_rejects_unknown_policy_candidate(
    tmp_path: Path,
) -> None:
    import pytest

    from app.repair.report import validate_repair_report

    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:invalid-report",
        text="We improve our soft skills and improve our communication skills",
        flags=("repetition_loop",),
    )
    coordinator.chunk_instructions(
        candidate,
        internal_vad_allowed=False,
        retry_beam_size=4,
        retry_best_of=1,
        initial_prompt=None,
    )
    report = coordinator.build_report()
    report.policy_decisions[0]["candidate_id"] = "missing-candidate"
    with pytest.raises(RuntimeError, match="incomplete candidate"):
        validate_repair_report(report)


def test_multiple_natural_repetition_suppressions_are_counted_consistently(
    tmp_path: Path,
) -> None:
    from app.repair.report import validate_repair_report

    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    texts = (
        "to improve my soft skills to improve my creativity and show my creativity",
        "I can show this project my experience and my experience with volunteers",
    )
    for index, text in enumerate(texts):
        candidate = _candidate(
            coordinator,
            chunk_id=f"chunk:natural:{index}",
            text=text,
            flags=("repetition_loop",),
        )
        assert (
            coordinator.chunk_instructions(
                candidate,
                internal_vad_allowed=False,
                retry_beam_size=4,
                retry_best_of=1,
                initial_prompt=None,
            )
            == ()
        )

    report = coordinator.build_report()
    assert report.policy_suppressed_repairs == 2
    assert report.natural_repetition_suppressed == 2
    validate_repair_report(report)


def test_repair_report_uses_one_policy_decision_snapshot(tmp_path: Path) -> None:
    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:single-snapshot",
        text="to improve my soft skills to improve my creativity",
        flags=("repetition_loop",),
    )
    coordinator.chunk_instructions(
        candidate,
        internal_vad_allowed=False,
        retry_beam_size=4,
        retry_best_of=1,
        initial_prompt=None,
    )

    class SnapshotGuardDict(dict):
        def __init__(self, payload):
            super().__init__(payload)
            self.items_calls = 0

        def items(self):
            self.items_calls += 1
            if self.items_calls > 1:
                raise AssertionError("policy decisions were read more than once")
            return super().items()

        def values(self):
            raise AssertionError("policy counters must use the immutable snapshot")

    guarded = SnapshotGuardDict(coordinator._policy_decisions)
    coordinator._policy_decisions = guarded
    report = coordinator.build_report()

    assert guarded.items_calls == 1
    assert report.policy_suppressed_repairs == 1
    assert report.natural_repetition_suppressed == 1


def test_repair_report_validation_reports_exact_counter_mismatch(
    tmp_path: Path,
) -> None:
    import pytest

    from app.repair.report import validate_repair_report

    coordinator = RepairCoordinator(execution_plan=_plan(tmp_path))
    candidate = _candidate(
        coordinator,
        chunk_id="chunk:counter-mismatch",
        text="to improve my soft skills to improve my creativity",
        flags=("repetition_loop",),
    )
    coordinator.chunk_instructions(
        candidate,
        internal_vad_allowed=False,
        retry_beam_size=4,
        retry_best_of=1,
        initial_prompt=None,
    )
    report = coordinator.build_report()
    report.policy_suppressed_repairs = 0

    with pytest.raises(
        RuntimeError,
        match=r"policy_suppressed_repairs.*reported=0, derived=1",
    ):
        validate_repair_report(report)
