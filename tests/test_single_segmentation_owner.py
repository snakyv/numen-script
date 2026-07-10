from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from app.asr.faster_whisper_engine import FasterWhisperEngine
from app.core.asr_orchestrator import ASROrchestrator
from app.core.config import AppConfig
from app.core.micro_rescue import MicroRescueController
from app.core.models import (
    ASRDecodeOptions,
    AudioQualityReport,
    HardwareResources,
    MicroRescueCandidate,
    SpeechWindow,
    SpeechWindowPlan,
    TargetLanguagePolicy,
    TranscriptSegment,
    TranscriptWord,
)
from app.core.pipeline import LocalTranscriber
from app.media.chunker import build_chunk_plan, build_smart_chunk_plan
from app.planning import ExecutionPlanner, ExecutionPlanValidationError, validate_execution_plan
from app.segmentation import (
    SegmentationOwner,
    SegmentationReport,
    reconcile_chunk_boundaries,
    resolve_segmentation_owner,
)


def _config(tmp_path: Path, *, profile: str = "balanced") -> AppConfig:
    return replace(
        AppConfig.from_env(),
        profile=profile,
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "db" / "jobs.sqlite3",
        explicit_overrides=(),
    )


def _audio(duration: float = 120.0) -> AudioQualityReport:
    return AudioQualityReport(
        duration_seconds=duration,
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
        risk_level="low",
    )


def _hardware() -> HardwareResources:
    return HardwareResources(
        cuda_available=False,
        cuda_device_count=0,
        cpu_count=8,
        available_ram_bytes=8 * 1024**3,
        supported_compute_types={"cpu": ["float32", "int8"]},
    )


def _planning(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "sample.wav"
    source.write_bytes(b"segmentation-owner-test")
    return ExecutionPlanner().resolve(
        input_path=source,
        config=_config(tmp_path),
        audio_quality=_audio(),
        hardware_resources=_hardware(),
        initial_prompt=None,
    )


def _speech_plan(*windows: SpeechWindow, duration: float = 10.0) -> SpeechWindowPlan:
    return SpeechWindowPlan(
        enabled=True,
        sample_rate=16_000,
        total_duration_seconds=duration,
        windows=list(windows),
        raw_window_count=len(windows),
        speech_duration_seconds=sum(window.speech_duration_seconds for window in windows),
    )


def test_planner_assigns_one_segmentation_owner(tmp_path: Path) -> None:
    plan = _planning(tmp_path).plan

    assert plan.segmentation.owner is SegmentationOwner.EXTERNAL_VAD
    assert plan.segmentation.fallback_owner is SegmentationOwner.INTERNAL_ASR_VAD
    assert plan.segmentation.external_vad_enabled is True
    assert plan.segmentation.internal_asr_vad_enabled is False
    assert "compatibility_dual_vad" not in str(plan.to_dict())


def test_validation_rejects_dual_vad_even_if_manually_constructed(tmp_path: Path) -> None:
    plan = _planning(tmp_path).plan
    invalid = replace(
        plan,
        segmentation=replace(
            plan.segmentation,
            external_vad_enabled=True,
            internal_asr_vad_enabled=True,
        ),
    )

    with pytest.raises(ExecutionPlanValidationError, match="cannot be enabled simultaneously"):
        validate_execution_plan(invalid)


def test_short_external_vad_utterance_is_never_dropped_by_min_chunk_size() -> None:
    plan = _speech_plan(
        SpeechWindow(
            start=0.8,
            end=1.4,
            content_start=1.0,
            content_end=1.2,
            speech_duration_seconds=0.2,
            window_id="short-yes",
            source_window_ids=("raw-yes",),
        ),
        duration=2.0,
    )

    chunks = build_smart_chunk_plan(
        2.0,
        30,
        2,
        speech_plan=plan,
        min_chunk_seconds=0.75,
        owner=SegmentationOwner.EXTERNAL_VAD,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.content_start == 1.0
    assert chunk.content_end == 1.2
    assert chunk.left_padding == pytest.approx(0.2)
    assert chunk.right_padding == pytest.approx(0.2)
    assert chunk.internal_vad_allowed is False


def test_close_windows_merge_and_preserve_source_identity() -> None:
    plan = _speech_plan(
        SpeechWindow(
            start=0.8,
            end=2.2,
            content_start=1.0,
            content_end=2.0,
            speech_duration_seconds=1.0,
            window_id="first",
            source_window_ids=("raw-1",),
        ),
        SpeechWindow(
            start=2.3,
            end=3.4,
            content_start=2.5,
            content_end=3.2,
            speech_duration_seconds=0.7,
            window_id="second",
            source_window_ids=("raw-2",),
        ),
        duration=5.0,
    )

    chunks = build_smart_chunk_plan(
        5.0,
        30,
        2,
        speech_plan=plan,
        merge_gap_seconds=0.5,
        owner=SegmentationOwner.EXTERNAL_VAD,
    )

    assert len(chunks) == 1
    assert chunks[0].source_window_ids == ("raw-1", "raw-2")
    assert chunks[0].timeline_start == 0.8
    assert chunks[0].timeline_end == 3.4


def test_hard_split_uses_overlap_instead_of_cutting_boundary() -> None:
    plan = _speech_plan(
        SpeechWindow(
            start=0.0,
            end=70.0,
            content_start=0.0,
            content_end=70.0,
            speech_duration_seconds=70.0,
            window_id="continuous",
            source_window_ids=("raw-continuous",),
        ),
        duration=70.0,
    )

    chunks = build_smart_chunk_plan(
        70.0,
        30,
        2,
        speech_plan=plan,
        max_speech_window_seconds=30.0,
        owner=SegmentationOwner.EXTERNAL_VAD,
    )

    assert len(chunks) >= 3
    assert any(chunk.overlap_left > 0 or chunk.overlap_right > 0 for chunk in chunks)
    assert all(chunk.internal_vad_allowed is False for chunk in chunks)
    assert all(chunk.trim_before_seconds == 0.0 for chunk in chunks)
    assert all(0 <= chunk.start < chunk.end <= 70.0 for chunk in chunks)


def test_internal_fallback_chunks_are_the_only_chunks_allowed_to_run_asr_vad() -> None:
    chunks = build_chunk_plan(
        65.0,
        30,
        2,
        owner=SegmentationOwner.INTERNAL_ASR_VAD,
    )

    assert len(chunks) == 3
    assert all(chunk.segmentation_owner is SegmentationOwner.INTERNAL_ASR_VAD for chunk in chunks)
    assert all(chunk.internal_vad_allowed is True for chunk in chunks)
    assert chunks[1].drop_overlap_before == 2


def test_external_vad_failure_resolves_to_explicit_internal_owner() -> None:
    failed = SpeechWindowPlan(
        enabled=False,
        sample_rate=16_000,
        total_duration_seconds=10.0,
        algorithm="faster_whisper_vad_failed",
        error="vad unavailable",
    )

    resolution = resolve_segmentation_owner(
        planned_owner=SegmentationOwner.EXTERNAL_VAD,
        fallback_owner=SegmentationOwner.INTERNAL_ASR_VAD,
        speech_plan=failed,
    )

    assert resolution.fallback_used is True
    assert resolution.effective_owner is SegmentationOwner.INTERNAL_ASR_VAD
    assert resolution.fallback_reason == "vad unavailable"


def test_standard_and_batched_kwargs_obey_explicit_chunk_vad_permission(tmp_path: Path) -> None:
    runtime = _planning(tmp_path).runtime
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)

    for engine_name in ("standard", "batched"):
        engine.settings = replace(runtime, engine=engine_name, vad_filter=True)
        disabled = engine._transcribe_kwargs(ASRDecodeOptions(vad_filter=False))
        enabled = engine._transcribe_kwargs(ASRDecodeOptions(vad_filter=True))
        assert disabled["vad_filter"] is False
        assert enabled["vad_filter"] is True


def test_orchestrator_retries_keep_same_chunk_vad_permission(tmp_path: Path) -> None:
    planning = _planning(tmp_path)
    orchestrator = ASROrchestrator(
        engine=object(),
        runtime=planning.runtime,
        config=planning.effective_config,
        logger=logging.getLogger("test.segmentation.orchestrator"),
        execution_plan=planning.plan,
    )

    assert orchestrator._build_primary_strategy(False).vad_filter is False
    assert all(
        option.vad_filter is False
        for option in orchestrator._build_escalation_strategies(object(), False)  # type: ignore[arg-type]
    )
    assert orchestrator._build_primary_strategy(True).vad_filter is True
    assert all(
        option.vad_filter is True
        for option in orchestrator._build_escalation_strategies(object(), True)  # type: ignore[arg-type]
    )


def test_micro_rescue_never_runs_hidden_internal_vad(tmp_path: Path) -> None:
    planning = _planning(tmp_path)

    class FakeEngine:
        def __init__(self) -> None:
            self.vad_filter: bool | None = None

        def transcribe_chunk(self, _audio: object, **kwargs: object):
            options = kwargs["decode_options"]
            assert isinstance(options, ASRDecodeOptions)
            self.vad_filter = options.vad_filter
            return [], "en", 0.99, {"inference_seconds": 0.01, "vad_filter": options.vad_filter}

    engine = FakeEngine()
    controller = MicroRescueController(
        engine=engine,
        config=planning.effective_config,
        logger=logging.getLogger("test.segmentation.micro-rescue"),
        execution_plan=planning.plan,
    )
    segment = TranscriptSegment(id=1, start=1.0, end=1.4, text="да")
    candidate = MicroRescueCandidate(
        segment_id=1,
        start=1.0,
        end=1.4,
        text="да",
        risk_score=20,
    )
    controller._attempt_rescue(
        audio=np.zeros(32_000, dtype=np.float32),
        sample_rate=16_000,
        segment=segment,
        candidate=candidate,
        policy=TargetLanguagePolicy(file_language="ru", expected_scripts=("cyrillic",)),
    )

    assert engine.vad_filter is False


def test_legacy_confidence_retry_never_runs_hidden_internal_vad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core import pipeline as pipeline_module

    planning = _planning(tmp_path)
    transcriber = LocalTranscriber(
        planning.effective_config,
        logging.getLogger("test.segmentation.confidence-retry"),
    )
    transcriber.execution_plan = planning.plan
    transcriber.runtime = planning.runtime

    class FakeEngine:
        def __init__(self) -> None:
            self.vad_filter: bool | None = None

        def transcribe_chunk(self, _path: object, **kwargs: object):
            options = kwargs["decode_options"]
            assert isinstance(options, ASRDecodeOptions)
            self.vad_filter = options.vad_filter
            return (
                [TranscriptSegment(id=1, start=1.0, end=1.4, text="yes", avg_logprob=-0.1)],
                "en",
                0.99,
                {"vad_filter": options.vad_filter},
            )

    engine = FakeEngine()
    transcriber.engine = engine

    def fake_extract(_source: Path, target: Path, *_args: object, **_kwargs: object) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"audio")

    monkeypatch.setattr(pipeline_module, "extract_audio_chunk", fake_extract)
    transcriber._replace_segment_with_retry(
        source_audio=tmp_path / "source.wav",
        temp_root=tmp_path / "temp",
        segment=TranscriptSegment(
            id=1,
            start=1.0,
            end=1.4,
            text="yes",
            avg_logprob=-2.0,
            quality_flags=["low_confidence"],
        ),
        index=1,
    )

    assert engine.vad_filter is False


def test_boundary_reconciliation_removes_duplicates_and_word_prefixes() -> None:
    segments = [
        TranscriptSegment(
            id=1,
            start=0.0,
            end=2.0,
            text="Hello world",
            avg_logprob=-0.2,
            words=[
                TranscriptWord(0.0, 0.7, "Hello"),
                TranscriptWord(1.2, 1.9, "world"),
            ],
        ),
        TranscriptSegment(
            id=2,
            start=1.2,
            end=3.0,
            text="world again",
            avg_logprob=-0.1,
            words=[
                TranscriptWord(1.2, 1.9, "world"),
                TranscriptWord(2.1, 2.8, "again"),
            ],
        ),
        TranscriptSegment(
            id=3,
            start=2.05,
            end=2.95,
            text="again",
            avg_logprob=-1.0,
        ),
    ]

    reconciled, stats = reconcile_chunk_boundaries(
        segments,
        audio_duration_seconds=3.0,
    )

    assert [segment.text for segment in reconciled] == ["Hello world", "again"]
    assert reconciled[1].start == pytest.approx(2.1)
    assert stats.prefix_words_removed == 1
    assert stats.duplicate_segments_removed == 1


def test_segmentation_report_enforces_external_vad_runtime_invariant() -> None:
    report = SegmentationReport.build(
        planned_owner=SegmentationOwner.EXTERNAL_VAD,
        effective_owner=SegmentationOwner.EXTERNAL_VAD,
        audio_duration_seconds=3.0,
        speech_plan=_speech_plan(
            SpeechWindow(
                start=0.0,
                end=1.0,
                speech_duration_seconds=0.8,
            ),
            duration=3.0,
        ),
        chunks=build_smart_chunk_plan(
            3.0,
            30,
            2,
            speech_plan=_speech_plan(
                SpeechWindow(
                    start=0.0,
                    end=1.0,
                    speech_duration_seconds=0.8,
                ),
                duration=3.0,
            ),
            owner=SegmentationOwner.EXTERNAL_VAD,
        ),
        padding_seconds=0.2,
        configured_overlap_seconds=2.0,
        speech_window_plan_hash="a" * 64,
        chunk_plan_hash="b" * 64,
        fallback_used=False,
        fallback_reason=None,
    )
    report.register_chunk_stats(
        {
            "orchestrator": {
                "attempts": [
                    {"stats": {"vad_filter": True}},
                ]
            }
        }
    )

    with pytest.raises(RuntimeError, match="external VAD owned"):
        report.validate_runtime_invariants()


def test_overlap_metadata_is_symmetric_for_neighboring_chunks() -> None:
    chunks = build_chunk_plan(
        65.0,
        30,
        2,
        owner=SegmentationOwner.INTERNAL_ASR_VAD,
    )

    assert chunks[0].overlap_left == 0.0
    assert chunks[0].overlap_right == 2.0
    assert chunks[1].overlap_left == 2.0
    assert chunks[1].overlap_right == 2.0
    assert chunks[2].overlap_left == 2.0
    assert chunks[2].overlap_right == 0.0
    assert chunks[1].trim_before_seconds == 2.0


def test_external_vad_padding_is_applied_exactly_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from app.vad.speech_windows import detect_speech_window_plan

    captured_options: dict[str, object] = {}

    audio_module = types.ModuleType("faster_whisper.audio")
    audio_module.decode_audio = lambda *_args, **_kwargs: np.zeros(64_000, dtype=np.float32)

    vad_module = types.ModuleType("faster_whisper.vad")

    class FakeVadOptions:
        def __init__(self, **kwargs: object) -> None:
            captured_options.update(kwargs)

    vad_module.VadOptions = FakeVadOptions
    vad_module.get_speech_timestamps = lambda *_args, **_kwargs: [{"start": 16_000, "end": 32_000}]

    monkeypatch.setitem(sys.modules, "faster_whisper.audio", audio_module)
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", vad_module)

    runtime = _planning(tmp_path).runtime
    runtime = replace(runtime, vad_speech_pad_ms=200)
    source = tmp_path / "padding.wav"
    source.write_bytes(b"audio")

    plan = detect_speech_window_plan(
        source,
        runtime,
        16_000,
        total_duration_seconds=4.0,
        enabled=True,
    )

    assert captured_options["speech_pad_ms"] == 0
    assert plan.count == 1
    assert plan.windows[0].content_start == 1.0
    assert plan.windows[0].content_end == 2.0
    assert plan.windows[0].start == 0.8
    assert plan.windows[0].end == 2.2
