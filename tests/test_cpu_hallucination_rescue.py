from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.core.asr_orchestrator import ASROrchestrator
from app.core.config import AppConfig
from app.core.hallucination_guard import calibrate_cpu_hallucination_flags
from app.core.micro_rescue import MicroRescueController
from app.core.models import (
    AudioQualityReport,
    ChunkQualityAudioFeatures,
    HardwareResources,
    QualityDecision,
    QualityDecisionStatus,
    SpeechSilenceGap,
    SpeechWindow,
    SpeechWindowPlan,
    TranscriptSegment,
)
from app.evaluation.benchmark_runner import BenchmarkCase, BenchmarkRunner
from app.evaluation.hallucination_metrics import (
    calculate_timed_reference_hallucination_metrics,
)
from app.evaluation.reference_loader import load_reference
from app.planning import ExecutionPlanner
from app.repair import RepairAction, RepairCoordinator, RepairReason
from app.repair.report import validate_repair_report


def _planning(tmp_path: Path):
    input_path = tmp_path / "sample.wav"
    input_path.write_bytes(b"cpu-hallucination-rescue")
    config = replace(
        AppConfig.from_env(),
        profile="balanced",
        device="cpu",
        compute_type="int8",
        cpu_adaptive_fast_path=True,
        cpu_fast_hallucination_rescue_enabled=True,
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "jobs.sqlite3",
        explicit_overrides=(),
    )
    return ExecutionPlanner().resolve(
        input_path=input_path,
        config=config,
        audio_quality=AudioQualityReport(
            duration_seconds=260.0,
            speech_ratio=0.7,
            silence_ratio=0.3,
            risk_level="low",
        ),
        hardware_resources=HardwareResources(
            cuda_available=False,
            cuda_device_count=0,
            cpu_count=8,
            available_ram_bytes=8 * 1024**3,
            supported_compute_types={"cpu": ["float32", "int8"]},
        ),
        initial_prompt=None,
    )


def _ami_window_plan() -> SpeechWindowPlan:
    return SpeechWindowPlan(
        enabled=True,
        sample_rate=16_000,
        total_duration_seconds=260.0,
        windows=[
            SpeechWindow(
                start=243.0,
                end=250.8,
                content_start=243.22,
                content_end=250.6,
                speech_duration_seconds=4.78,
                internal_silences=[SpeechSilenceGap(start=244.33, end=246.93)],
            ),
            SpeechWindow(
                start=252.2,
                end=252.8,
                content_start=252.48,
                content_end=252.56,
                speech_duration_seconds=0.08,
            ),
        ],
        speech_duration_seconds=4.86,
    )


def _segments() -> list[TranscriptSegment]:
    inherited = ["orchestrator_review", "possible_no_speech_hallucination"]
    return [
        TranscriptSegment(
            id=1,
            start=246.93,
            end=250.6,
            text="Okay, I'm going to tell you that's supposed to be a tiger.",
            avg_logprob=-0.49,
            no_speech_prob=0.804,
            quality_flags=list(inherited),
        ),
        TranscriptSegment(
            id=2,
            start=250.936,
            end=252.936,
            text="Thanks for watching!",
            avg_logprob=-0.49,
            no_speech_prob=0.804,
            compression_ratio=1.2,
            quality_flags=list(inherited),
        ),
    ]


def test_guard_removes_window_level_false_flags_and_keeps_real_ami_insertion() -> None:
    segments, candidates, report = calibrate_cpu_hallucination_flags(
        _segments(),
        speech_plan=_ami_window_plan(),
        chunks=[SimpleNamespace(start=243.0, end=252.936)],
        max_segment_seconds=4.5,
    )

    assert segments[0].quality_flags == []
    assert "cpu_hallucination_rescue_candidate" in segments[1].quality_flags
    assert [candidate.segment_id for candidate in candidates] == [2]
    assert candidates[0].vad_overlap_ratio == 0.04
    assert candidates[0].known_pattern == "thanks for watching"
    assert report.false_no_speech_flags_removed == 1
    assert report.stale_review_flags_removed == 1


def test_cpu_window_no_speech_decision_is_not_copied_to_every_sentence() -> None:
    segment = TranscriptSegment(id=1, start=1.0, end=2.0, text="ordinary speech")
    decision = QualityDecision(
        status=QualityDecisionStatus.REVIEW_ONLY,
        score=80,
        flags=["possible_no_speech_hallucination"],
    )

    ASROrchestrator._apply_gate_flags(
        [segment],
        decision,
        "primary_cpu_adaptive_fast_v1",
    )
    ASROrchestrator._apply_final_flags(
        [segment],
        decision,
        1,
        "primary_cpu_adaptive_fast_v1",
    )

    assert segment.quality_flags == []


def test_guard_does_not_rescue_legitimate_template_over_clear_speech() -> None:
    segment = TranscriptSegment(
        id=1,
        start=8.0,
        end=10.0,
        text="Thanks for watching!",
        avg_logprob=-0.2,
        no_speech_prob=0.8,
        quality_flags=["possible_no_speech_hallucination", "orchestrator_review"],
    )
    speech_plan = SpeechWindowPlan(
        enabled=True,
        sample_rate=16_000,
        total_duration_seconds=10.0,
        windows=[
            SpeechWindow(
                start=7.8,
                end=10.0,
                content_start=8.0,
                content_end=10.0,
                speech_duration_seconds=2.0,
            )
        ],
        speech_duration_seconds=2.0,
    )

    segments, candidates, _report = calibrate_cpu_hallucination_flags(
        [segment],
        speech_plan=speech_plan,
        chunks=[SimpleNamespace(start=0.0, end=10.0)],
        max_segment_seconds=4.5,
    )

    assert candidates == []
    assert "possible_no_speech_hallucination" not in segments[0].quality_flags


def test_hallucination_rescue_uses_beam_five_and_drops_confirmed_silence(
    tmp_path: Path,
) -> None:
    planning = _planning(tmp_path)
    coordinator = RepairCoordinator(execution_plan=planning.plan)
    primary_segment = TranscriptSegment(
        id=100,
        start=0.0,
        end=1.0,
        text="normal primary chunk",
        avg_logprob=-0.1,
        no_speech_prob=0.01,
    )
    primary = coordinator.create_candidate(
        chunk_id="chunk:000000",
        action=RepairAction.PRIMARY_DECODE,
        parent_candidate_id=None,
        reason=RepairReason.NONE,
        segments=[primary_segment],
        decision=QualityDecision(status=QualityDecisionStatus.PASS, score=100),
        features=ChunkQualityAudioFeatures(
            chunk_index=0,
            total_chunks=1,
            chunk_start=0.0,
            chunk_duration=1.0,
            speech_window_count=1,
            speech_duration=1.0,
        ),
        language="en",
        language_probability=0.99,
        decode_options={"strategy_name": "primary_cpu_adaptive_fast_v1"},
        processing_seconds=0.01,
        extra_audio_seconds=0.0,
        attempt_index=1,
        strategy_name="primary_cpu_adaptive_fast_v1",
    )
    coordinator.chunk_instructions(
        primary,
        internal_vad_allowed=False,
        retry_beam_size=5,
        retry_best_of=1,
        initial_prompt=None,
    )

    class EmptyEngine:
        decode_options = None

        def transcribe_chunk(self, _audio: object, **kwargs: object):
            self.decode_options = kwargs["decode_options"]
            return [], "en", 0.99, {"inference_seconds": 0.01}

    engine = EmptyEngine()
    controller = MicroRescueController(
        engine=engine,
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-hallucination-rescue"),
        execution_plan=planning.plan,
        repair_coordinator=coordinator,
    )
    segments, candidates, _calibration = calibrate_cpu_hallucination_flags(
        _segments(),
        speech_plan=_ami_window_plan(),
        chunks=[SimpleNamespace(start=243.0, end=252.936)],
        max_segment_seconds=4.5,
    )
    target = [segment for segment in segments if segment.id == 2]
    slicer_calls: list[tuple[float, float]] = []

    def mmap_slicer(start: float, duration: float) -> np.ndarray:
        slicer_calls.append((start, duration))
        return np.zeros(max(1, int(duration * 16_000)), dtype=np.float32)

    updated, report = controller.run(
        audio=None,
        audio_slicer=mmap_slicer,
        sample_rate=16_000,
        segments=target,
        file_language="en",
        language_probability=0.99,
        candidates_override=candidates,
    )

    assert updated == []
    assert report.attempted == 1
    assert report.dropped == 1
    assert report.items[0]["reason"] == "unified_repair_confirmed_silence"
    assert engine.decode_options is not None
    assert engine.decode_options.beam_size == 5
    assert engine.decode_options.condition_on_previous_text is False
    assert slicer_calls
    repair_report = coordinator.build_report()
    assert repair_report.slice_repairs == 1
    assert repair_report.final_outcomes["segment:2"] == "confirmed_silence"
    assert repair_report.accepted_repairs == 1
    assert repair_report.budget["reservations_active"] == 0
    assert repair_report.primary_candidates == 1
    assert len(repair_report.policy_decisions) == 2
    validate_repair_report(repair_report)


def test_equivalent_retry_drops_known_phrase_only_after_acoustic_consensus(
    tmp_path: Path,
) -> None:
    planning = _planning(tmp_path)
    coordinator = RepairCoordinator(execution_plan=planning.plan)
    source_segments = _segments()
    source_segments[1].avg_logprob = -0.882
    source_segments[1].no_speech_prob = 0.799
    segments, candidates, _calibration = calibrate_cpu_hallucination_flags(
        source_segments,
        speech_plan=_ami_window_plan(),
        chunks=[SimpleNamespace(start=243.0, end=252.936)],
        max_segment_seconds=4.5,
    )
    target = [segment for segment in segments if segment.id == 2]

    class EquivalentHallucinationEngine:
        calls = 0

        def transcribe_chunk(self, _audio: object, **_kwargs: object):
            self.calls += 1
            return (
                [
                    TranscriptSegment(
                        id=1,
                        start=250.936,
                        end=252.936,
                        text="Thanks for watching!",
                        avg_logprob=-0.928,
                        no_speech_prob=0.810,
                        compression_ratio=0.8,
                    )
                ],
                "en",
                0.99,
                {"inference_seconds": 0.01},
            )

    engine = EquivalentHallucinationEngine()
    controller = MicroRescueController(
        engine=engine,
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-hallucination-rescue.consensus"),
        execution_plan=planning.plan,
        repair_coordinator=coordinator,
    )

    updated, report = controller.run(
        audio=None,
        audio_slicer=lambda _start, duration: np.zeros(
            max(1, int(duration * 16_000)), dtype=np.float32
        ),
        sample_rate=16_000,
        segments=target,
        file_language="en",
        language_probability=0.99,
        candidates_override=candidates,
    )

    assert updated == []
    assert engine.calls == 1
    assert report.dropped == 1
    assert report.items[0]["reason"] == "unified_repair_consensus_silence"
    repair_report = coordinator.build_report()
    assert repair_report.final_outcomes["segment:2"] == "confirmed_silence"
    assert repair_report.confirmed_silence == 1
    assert repair_report.accepted_repairs == 1
    event = next(item for item in repair_report.repair_events if item["chunk_id"] == "segment:2")
    assert event["selection"]["silence_consensus"]["confirmed"] is True
    assert event["selected_candidate"]["text"] == "Thanks for watching!"
    validate_repair_report(repair_report)

    restored = RepairCoordinator(execution_plan=planning.plan)
    restored.restore(coordinator.state_dict())

    class MustNotDecode:
        def transcribe_chunk(self, _audio: object, **_kwargs: object):
            raise AssertionError("Durable consensus selection must not trigger another decode.")

    resumed = MicroRescueController(
        engine=MustNotDecode(),
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-hallucination-rescue.consensus-resume"),
        execution_plan=planning.plan,
        repair_coordinator=restored,
    )
    resumed_segments, resumed_report = resumed.run(
        audio=np.zeros(4 * 16_000, dtype=np.float32),
        sample_rate=16_000,
        segments=target,
        file_language="en",
        language_probability=0.99,
        candidates_override=candidates,
    )

    assert resumed_segments == []
    assert resumed_report.dropped == 1
    assert resumed_report.inference_seconds == 0.0
    assert resumed_report.items[0]["reason"] == "unified_repair_reused_consensus_silence"


def test_empty_rescue_never_deletes_candidate_with_local_speech(
    tmp_path: Path,
) -> None:
    planning = _planning(tmp_path)
    coordinator = RepairCoordinator(execution_plan=planning.plan)

    class EmptyEngine:
        def transcribe_chunk(self, _audio: object, **_kwargs: object):
            return [], "en", 0.99, {"inference_seconds": 0.01}

    segment = TranscriptSegment(
        id=1,
        start=8.0,
        end=10.0,
        text="Thanks for watching!",
        avg_logprob=-0.2,
        no_speech_prob=0.8,
        quality_flags=["possible_no_speech_hallucination"],
    )
    speech_plan = SpeechWindowPlan(
        enabled=True,
        sample_rate=16_000,
        total_duration_seconds=10.0,
        windows=[
            SpeechWindow(
                start=9.2,
                end=10.0,
                content_start=9.4,
                content_end=10.0,
                speech_duration_seconds=0.6,
            )
        ],
        speech_duration_seconds=0.6,
    )
    segments, candidates, _calibration = calibrate_cpu_hallucination_flags(
        [segment],
        speech_plan=speech_plan,
        chunks=[SimpleNamespace(start=0.0, end=10.0)],
        max_segment_seconds=4.5,
    )
    assert len(candidates) == 1

    controller = MicroRescueController(
        engine=EmptyEngine(),
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-hallucination-rescue.local-speech"),
        execution_plan=planning.plan,
        repair_coordinator=coordinator,
    )
    updated, report = controller.run(
        audio=np.zeros(10 * 16_000, dtype=np.float32),
        sample_rate=16_000,
        segments=segments,
        file_language="en",
        language_probability=0.99,
        candidates_override=candidates,
    )

    assert [item.text for item in updated] == ["Thanks for watching!"]
    assert report.dropped == 0
    assert report.rejected == 1
    assert coordinator.build_report().final_outcomes["segment:1"] == "review_required"


def test_reference_loader_preserves_timed_silence_regions(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    path.write_text(
        json.dumps(
            {
                "text": "hello world",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}],
                "silence_regions": [{"start": 1.0, "end": 3.0, "label": "silence"}],
            }
        ),
        encoding="utf-8",
    )

    reference = load_reference(path)

    assert reference is not None
    assert len(reference.silence_regions) == 1
    assert reference.silence_regions[0].start == 1.0
    assert reference.release_silence_regions == reference.silence_regions
    assert reference.diagnostic_silence_regions == ()
    assert reference.metadata["structured_reference"] is True


def _automatic_gap_reference_payload() -> dict[str, object]:
    return {
        "schema_version": 2,
        "revision": 1,
        "text": "hello",
        "segments": [
            {
                "id": "segment-1",
                "start": 0.0,
                "end": 0.8,
                "text": "hello",
                "speaker": "speaker-1",
                "words": [
                    {
                        "id": "word-1",
                        "start": 0.1,
                        "end": 0.7,
                        "word": "hello",
                        "speaker": "speaker-1",
                    }
                ],
            }
        ],
        "words": [],
        "silence_regions": [
            {
                "id": "silence-1",
                "start": 1.0,
                "end": 10.0,
                "label": "annotation_gap_candidate",
            }
        ],
        "boundary_events": [],
        "speakers": ["speaker-1"],
        "challenge_labels": [],
        "metadata": {
            "scaffolded": True,
            "silence_review_required": True,
            "upstream_manual_annotations": True,
        },
        "provenance": {
            "annotation_policy_version": "test-annotation-v1",
            "normalization_policy_version": "test-normalization-v1",
            "source_revision": "manual-test-corpus:1",
            "annotation_state": "draft",
            "automated_transcript_used": False,
            "metadata": {"silence_regions_are_automatic_candidates": True},
        },
    }


def test_automatic_annotation_gaps_are_diagnostic_not_release_evidence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "reference.v2.json"
    path.write_text(json.dumps(_automatic_gap_reference_payload()), encoding="utf-8")

    reference = load_reference(path)

    assert reference is not None
    assert len(reference.silence_regions) == 1
    assert reference.release_silence_regions == ()
    assert reference.diagnostic_silence_regions == reference.silence_regions
    assert reference.silence_release_reason == "silence_regions_are_automatic_candidates"
    assert len(reference.timed_words) == 1
    assert reference.timed_words_release_eligible is True
    assert reference.timed_words_release_reason == "upstream_manual_timed_words"


def test_timed_word_metric_keeps_short_pause_locality() -> None:
    metric = calculate_timed_reference_hallucination_metrics(
        [SimpleNamespace(start=250.936, end=252.936, text="Thanks for watching!")],
        [
            SimpleNamespace(start=250.15, end=250.60, word="tiger"),
            SimpleNamespace(start=252.48, end=252.56, word="Mm"),
        ],
        audio_duration_seconds=260.0,
    )

    assert metric.timing_margin_seconds == 0.25
    assert metric.unsupported_words == 2
    assert metric.segments_with_unsupported_words == 1


def test_benchmark_runner_publishes_reference_backed_silence_metric(
    tmp_path: Path,
    monkeypatch,
) -> None:
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(
        json.dumps(
            {
                "text": "hello",
                "silence_regions": [
                    {"start": 1.0, "end": 3.0, "label": "silence"}
                ],
            }
        ),
        encoding="utf-8",
    )
    reference = load_reference(reference_path)
    assert reference is not None

    result = SimpleNamespace(
        full_text=lambda **_kwargs: "hello phantom words",
        settings={
            "pipeline_metrics": {"asr_inference_seconds_total": 1.0},
            "quality_summary": {"score": 90, "hallucination_ratio": 0.5},
            "retry_report": {},
        },
        total_duration=3.0,
        profile_name="balanced",
        model_size="medium",
        device="cpu",
        compute_type="int8",
        segments=[
            TranscriptSegment(
                id=1,
                start=1.2,
                end=2.2,
                text="phantom words",
            )
        ],
    )

    class FakeTranscriber:
        def __init__(self, _config, _logger) -> None:
            pass

        def transcribe_file(self, _input_path):
            return result, {}

    monkeypatch.setattr(
        "app.evaluation.benchmark_runner.LocalTranscriber",
        FakeTranscriber,
    )
    runner = BenchmarkRunner(
        _planning(tmp_path).effective_config,
        logging.getLogger("test.reference-hallucination-metric"),
        reference=reference,
    )
    case = BenchmarkCase(
        name="cpu-fast",
        profile="balanced",
        smart_audio_prep=True,
        confidence_retry=True,
        cpu_adaptive_fast_path=True,
        model_size="medium",
    )

    benchmark = runner.run_case(tmp_path / "input.wav", case)
    evidence = benchmark.details["hallucination_evidence"]

    assert evidence["heuristic"]["release_gate"] is False
    assert evidence["reference"]["release_gate"] is True
    assert evidence["reference"]["metrics"]["hallucinated_words"] == 2
    assert evidence["reference"]["metrics"][
        "hallucinated_words_per_silence_minute"
    ] == 60.0


def test_benchmark_runner_uses_verified_words_when_gaps_are_automatic(
    tmp_path: Path,
    monkeypatch,
) -> None:
    reference_path = tmp_path / "reference.v2.json"
    reference_path.write_text(
        json.dumps(_automatic_gap_reference_payload()),
        encoding="utf-8",
    )
    reference = load_reference(reference_path)
    assert reference is not None

    result = SimpleNamespace(
        full_text=lambda **_kwargs: "hello phantom",
        settings={
            "pipeline_metrics": {"asr_inference_seconds_total": 1.0},
            "quality_summary": {"score": 90, "hallucination_ratio": 0.5},
            "retry_report": {},
        },
        total_duration=10.0,
        profile_name="balanced",
        model_size="medium",
        device="cpu",
        compute_type="int8",
        segments=[
            TranscriptSegment(id=1, start=0.1, end=0.7, text="hello"),
            TranscriptSegment(id=2, start=5.0, end=5.8, text="phantom"),
        ],
    )

    class FakeTranscriber:
        def __init__(self, _config, _logger) -> None:
            pass

        def transcribe_file(self, _input_path):
            return result, {}

    monkeypatch.setattr(
        "app.evaluation.benchmark_runner.LocalTranscriber",
        FakeTranscriber,
    )
    runner = BenchmarkRunner(
        _planning(tmp_path).effective_config,
        logging.getLogger("test.reference-trust-aware-metric"),
        reference=reference,
    )
    benchmark = runner.run_case(
        tmp_path / "input.wav",
        BenchmarkCase(
            name="cpu-fast",
            profile="balanced",
            smart_audio_prep=True,
            confidence_retry=True,
            cpu_adaptive_fast_path=True,
            model_size="medium",
        ),
    )
    evidence = benchmark.details["hallucination_evidence"]["reference"]

    assert evidence["available"] is True
    assert evidence["source"] == "verified_timed_reference_words"
    assert evidence["metric"] == "unsupported_words_per_audio_minute"
    assert evidence["metrics"]["unsupported_words"] == 1
    assert evidence["metrics"]["unsupported_words_per_audio_minute"] == 6.0
    assert evidence["trust"]["diagnostic_silence_region_count"] == 1
    assert evidence["diagnostics"]["automatic_gap_release_gate"] is False
    assert evidence["diagnostics"]["automatic_gap_metrics"]["hallucinated_words"] == 1


def test_hallucination_rescue_reuses_durable_slice_after_restart(tmp_path: Path) -> None:
    planning = _planning(tmp_path)
    first_coordinator = RepairCoordinator(execution_plan=planning.plan)

    class EmptyEngine:
        calls = 0

        def transcribe_chunk(self, _audio: object, **_kwargs: object):
            self.calls += 1
            return [], "en", 0.99, {"inference_seconds": 0.01}

    segments, candidates, _calibration = calibrate_cpu_hallucination_flags(
        _segments(),
        speech_plan=_ami_window_plan(),
        chunks=[SimpleNamespace(start=243.0, end=252.936)],
        max_segment_seconds=4.5,
    )
    target = [segment for segment in segments if segment.id == 2]
    first_engine = EmptyEngine()
    first_controller = MicroRescueController(
        engine=first_engine,
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-hallucination-rescue.first"),
        execution_plan=planning.plan,
        repair_coordinator=first_coordinator,
    )
    first_updated, first_report = first_controller.run(
        audio=np.zeros(4 * 16_000, dtype=np.float32),
        sample_rate=16_000,
        segments=target,
        file_language="en",
        language_probability=0.99,
        candidates_override=candidates,
    )
    assert first_updated == []
    assert first_report.dropped == 1
    assert first_engine.calls == 1

    restored = RepairCoordinator(execution_plan=planning.plan)
    restored.restore(first_coordinator.state_dict())

    class MustNotDecode:
        def transcribe_chunk(self, _audio: object, **_kwargs: object):
            raise AssertionError("Completed slice repair must be reused after restart.")

    resumed_controller = MicroRescueController(
        engine=MustNotDecode(),
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-hallucination-rescue.resumed"),
        execution_plan=planning.plan,
        repair_coordinator=restored,
    )
    resumed_updated, resumed_report = resumed_controller.run(
        audio=np.zeros(4 * 16_000, dtype=np.float32),
        sample_rate=16_000,
        segments=target,
        file_language="en",
        language_probability=0.99,
        candidates_override=candidates,
    )

    assert resumed_updated == []
    assert resumed_report.dropped == 1
    assert resumed_report.items[0]["reason"] == "unified_repair_reused_confirmed_silence"
    assert resumed_report.inference_seconds == 0.0
