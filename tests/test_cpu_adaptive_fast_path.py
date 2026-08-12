from __future__ import annotations

import logging
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.asr.faster_whisper_engine import FasterWhisperEngine
from app.core.asr_orchestrator import ASROrchestrator
from app.core.config import AppConfig
from app.core.models import (
    ASRAttemptResult,
    AudioQualityReport,
    BenchmarkCaseResult,
    HardwareResources,
    QualityDecision,
    QualityDecisionStatus,
    SpeechWindow,
    SpeechWindowPlan,
    TranscriptSegment,
)
from app.evaluation.benchmark_runner import BenchmarkMatrix
from app.evaluation.cpu_fast_path_gate import evaluate_cpu_fast_path_gate
from app.media import decoder as decoder_module
from app.media.chunker import build_smart_chunk_plan
from app.media.decoder import (
    DecodedAudioBuffer,
    decode_audio_for_slicing,
    select_language_probe_range,
)
from app.pipeline.stages.segmentation import _fixed_chunk_parameters
from app.planning import ExecutionPlanner, execution_plan_from_dict, execution_plan_to_dict
from app.repair import RepairAction, RepairInstruction, RepairReason
from app.segmentation import ChunkSource, SegmentationOwner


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


def _hardware(*, cuda: bool = False) -> HardwareResources:
    return HardwareResources(
        cuda_available=cuda,
        cuda_device_count=1 if cuda else 0,
        cpu_count=8,
        available_ram_bytes=8 * 1024**3,
        supported_compute_types={
            "cpu": ["float32", "int8"],
            **({"cuda": ["float16", "int8_float16"]} if cuda else {}),
        },
        cuda_name="Test GPU" if cuda else None,
        cuda_vram_total_mb=8192 if cuda else None,
        cuda_vram_free_mb=7168 if cuda else None,
    )


def _planning(
    tmp_path: Path,
    *,
    enabled: bool = True,
    hallucination_rescue_enabled: bool = True,
):
    input_path = tmp_path / "sample.wav"
    input_path.write_bytes(b"cpu-fast-path-audio")
    config = replace(
        AppConfig.from_env(),
        profile="balanced",
        device="cpu",
        compute_type="int8",
        cpu_adaptive_fast_path=enabled,
        cpu_fast_hallucination_rescue_enabled=hallucination_rescue_enabled,
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "jobs.sqlite3",
        explicit_overrides=(),
    )
    return ExecutionPlanner().resolve(
        input_path=input_path,
        config=config,
        audio_quality=_audio(),
        hardware_resources=_hardware(),
        initial_prompt=None,
    )


def _speech_window(start: float, end: float, index: int) -> SpeechWindow:
    return SpeechWindow(
        start=start,
        end=end,
        speech_duration_seconds=end - start,
        window_id=f"window-{index:04d}",
        source_window_ids=(f"window-{index:04d}",),
        content_start=start,
        content_end=end,
    )


def test_cpu_fast_path_is_explicitly_planned_and_hash_stable(tmp_path: Path) -> None:
    planning = _planning(tmp_path)
    cpu_fast = planning.plan.cpu_fast_path

    assert planning.plan.plan_version == "6"
    assert cpu_fast is not None and cpu_fast.enabled is True
    assert cpu_fast.primary_beam_size == 1
    assert cpu_fast.retry_beam_size == 5
    assert cpu_fast.superchunk_target_seconds == 75.0
    assert cpu_fast.superchunk_max_seconds == 90.0
    assert cpu_fast.language_probe_enabled is True
    assert cpu_fast.language_pinning_enabled is True
    assert cpu_fast.hallucination_rescue_enabled is True
    assert execution_plan_from_dict(execution_plan_to_dict(planning.plan)) == planning.plan


def test_feature_off_preserves_balanced_primary_decode(tmp_path: Path) -> None:
    planning = _planning(tmp_path, enabled=False)
    cpu_fast = planning.plan.cpu_fast_path
    orchestrator = ASROrchestrator(
        engine=object(),
        runtime=planning.runtime,
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-fast.off"),
        execution_plan=planning.plan,
    )

    assert cpu_fast is not None and cpu_fast.enabled is False
    assert cpu_fast.disabled_reason == "feature_flag_disabled"
    options = orchestrator._build_primary_strategy(False)
    assert options.strategy_name == "primary_contextual"
    assert options.beam_size == 5
    assert options.language is None


def test_hallucination_rescue_subflag_is_independently_disableable(
    tmp_path: Path,
) -> None:
    planning = _planning(tmp_path, hallucination_rescue_enabled=False)

    assert planning.plan.cpu_fast_path is not None
    assert planning.plan.cpu_fast_path.enabled is True
    assert planning.plan.cpu_fast_path.hallucination_rescue_enabled is False


def test_cpu_superchunks_coalesce_short_vad_windows_into_one_decode() -> None:
    windows = [
        _speech_window(0.0, 3.744, 0),
        _speech_window(4.8, 34.4, 1),
        _speech_window(35.872, 38.432, 2),
        _speech_window(38.8, 52.8, 3),
        _speech_window(54.8, 76.3, 4),
    ]
    speech_plan = SpeechWindowPlan(
        enabled=True,
        sample_rate=16_000,
        total_duration_seconds=76.3,
        windows=windows,
        raw_window_count=len(windows),
        speech_duration_seconds=sum(window.duration for window in windows),
    )

    chunks = build_smart_chunk_plan(
        76.3,
        900,
        2,
        speech_plan=speech_plan,
        max_speech_window_seconds=90.0,
        merge_gap_seconds=0.5,
        chunking_mode="cpu_superchunk",
        compact_merge_gap_seconds=3.0,
        compact_max_chunk_seconds=90.0,
        owner=SegmentationOwner.EXTERNAL_VAD,
    )

    assert len(chunks) == 1
    assert chunks[0].start == 0.0
    assert chunks[0].end == 76.3
    assert chunks[0].source is ChunkSource.EXTERNAL_VAD_CPU_SUPERCHUNK
    assert chunks[0].source_window_ids == tuple(window.window_id for window in windows)


def test_cpu_superchunks_do_not_bridge_unsafe_long_silence() -> None:
    windows = [_speech_window(0.0, 30.0, 0), _speech_window(40.0, 70.0, 1)]
    speech_plan = SpeechWindowPlan(
        enabled=True,
        sample_rate=16_000,
        total_duration_seconds=70.0,
        windows=windows,
        raw_window_count=2,
        speech_duration_seconds=60.0,
    )

    chunks = build_smart_chunk_plan(
        70.0,
        900,
        2,
        speech_plan=speech_plan,
        max_speech_window_seconds=90.0,
        chunking_mode="cpu_superchunk",
        compact_merge_gap_seconds=3.0,
        compact_max_chunk_seconds=90.0,
        owner=SegmentationOwner.EXTERNAL_VAD,
    )

    assert len(chunks) == 2


def test_cpu_superchunk_hard_split_always_progresses_and_honors_maximum() -> None:
    window = _speech_window(0.0, 181.0, 0)
    speech_plan = SpeechWindowPlan(
        enabled=True,
        sample_rate=16_000,
        total_duration_seconds=181.0,
        windows=[window],
        raw_window_count=1,
        speech_duration_seconds=181.0,
    )

    chunks = build_smart_chunk_plan(
        181.0,
        900,
        2,
        speech_plan=speech_plan,
        max_speech_window_seconds=90.0,
        chunking_mode="cpu_superchunk",
        compact_merge_gap_seconds=3.0,
        compact_max_chunk_seconds=90.0,
        owner=SegmentationOwner.EXTERNAL_VAD,
    )

    assert len(chunks) == 3
    assert all(chunk.duration <= 90.0 for chunk in chunks)
    assert chunks[1].overlap_left == pytest.approx(2.0)
    assert chunks[2].end == 181.0


def test_cpu_superchunk_fractional_limit_cannot_stall_on_float_rounding() -> None:
    duration = 439.334
    maximum = 21.09
    window = _speech_window(0.0, duration, 0)
    speech_plan = SpeechWindowPlan(
        enabled=True,
        sample_rate=16_000,
        total_duration_seconds=duration,
        windows=[window],
        raw_window_count=1,
        speech_duration_seconds=duration,
    )

    chunks = build_smart_chunk_plan(
        duration,
        900,
        4,
        speech_plan=speech_plan,
        max_speech_window_seconds=maximum,
        chunking_mode="cpu_superchunk",
        compact_merge_gap_seconds=3.0,
        compact_max_chunk_seconds=maximum,
        owner=SegmentationOwner.EXTERNAL_VAD,
    )

    assert len(chunks) > 1
    assert max(chunk.duration for chunk in chunks) <= maximum + 1e-6
    assert chunks[-1].end == duration


def test_cpu_fast_path_bounds_internal_vad_fallback_chunks(tmp_path: Path) -> None:
    plan = _planning(tmp_path).plan
    chunk_seconds, overlap_seconds = _fixed_chunk_parameters(
        plan.segmentation,
        plan.cpu_fast_path,
    )

    assert chunk_seconds == 75
    assert overlap_seconds == 2


def test_adaptive_audio_buffer_uses_ram_when_headroom_is_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = np.linspace(-1.0, 1.0, 160_000, dtype=np.float32)
    monkeypatch.setattr(
        decoder_module,
        "decode_audio_to_float32",
        lambda _path, _sample_rate: samples,
    )

    buffer = decode_audio_for_slicing(
        tmp_path / "input.wav",
        16_000,
        duration_seconds=10.0,
        temp_dir=tmp_path,
        max_in_memory_mb=16,
        min_free_ram_mb=256,
        available_ram_bytes=1024 * 1024**2,
    )

    assert buffer.storage == "memory"
    assert buffer.full_audio is samples
    assert buffer.slice(start_seconds=1.0, duration_seconds=2.0).shape == (32_000,)


def test_adaptive_audio_buffer_uses_mmap_and_copies_only_requested_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoded = np.arange(160_000, dtype=np.float32)

    def fake_run(command: list[str]) -> None:
        Path(command[-1]).write_bytes(decoded.astype("<f4", copy=False).tobytes())

    monkeypatch.setattr(decoder_module, "run_command", fake_run)
    buffer = decode_audio_for_slicing(
        tmp_path / "input.wav",
        16_000,
        duration_seconds=3600.0,
        temp_dir=tmp_path,
        max_in_memory_mb=16,
        min_free_ram_mb=1536,
        available_ram_bytes=512 * 1024**2,
    )
    mmap_path = buffer.mmap_path

    assert buffer.storage == "mmap"
    assert buffer.full_audio is None
    chunk = buffer.slice(start_seconds=1.0, duration_seconds=2.0)
    assert chunk.shape == (32_000,)
    assert chunk[0] == 16_000
    assert chunk.flags.owndata is True
    buffer.close()
    assert mmap_path is not None and not mmap_path.exists()


def test_adaptive_audio_buffer_is_conservative_when_ram_telemetry_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoded = np.zeros(16_000, dtype=np.float32)

    monkeypatch.setattr(
        decoder_module,
        "run_command",
        lambda command: Path(command[-1]).write_bytes(decoded.tobytes()),
    )
    monkeypatch.setitem(sys.modules, "psutil", None)
    buffer = decode_audio_for_slicing(
        tmp_path / "input.wav",
        16_000,
        duration_seconds=1.0,
        temp_dir=tmp_path,
        max_in_memory_mb=256,
        min_free_ram_mb=1536,
        available_ram_bytes=None,
    )

    assert buffer.storage == "mmap"
    buffer.close()


def test_language_probe_selects_densest_speech_interval() -> None:
    speech_plan = SpeechWindowPlan(
        enabled=True,
        sample_rate=16_000,
        total_duration_seconds=150.0,
        windows=[_speech_window(0.0, 2.0, 0), _speech_window(100.0, 125.0, 1)],
        raw_window_count=2,
        speech_duration_seconds=27.0,
    )

    start, duration, speech = select_language_probe_range(
        speech_plan,
        total_duration_seconds=150.0,
        probe_seconds=30.0,
    )

    assert start == 95.0
    assert duration == 30.0
    assert speech == 25.0


def test_faster_whisper_language_probe_does_not_consume_decoder(tmp_path: Path) -> None:
    planning = _planning(tmp_path)
    observed: dict[str, object] = {}

    class FakeModel:
        def transcribe(self, _audio: np.ndarray, **kwargs: object):
            observed.update(kwargs)

            def decoder():
                raise AssertionError("language probe must not consume decoder output")
                yield None

            return decoder(), SimpleNamespace(language="en", language_probability=0.93)

    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine.settings = planning.runtime
    engine.logger = logging.getLogger("test.cpu-fast.language-probe")
    engine.model = FakeModel()
    engine.pipeline = None

    language, probability, stats = engine.detect_language(
        np.zeros(16_000, dtype=np.float32)
    )

    assert language == "en"
    assert probability == 0.93
    assert observed["language"] is None
    assert observed["beam_size"] == 1
    assert observed["vad_filter"] is False
    assert stats["decoder_consumed"] is False


def test_cpu_primary_pins_language_and_code_switch_retry_returns_to_auto(
    tmp_path: Path,
) -> None:
    planning = _planning(tmp_path)
    orchestrator = ASROrchestrator(
        engine=object(),
        runtime=planning.runtime,
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-fast.language-pinning"),
        execution_plan=planning.plan,
    )
    assert orchestrator.seed_language("en", 0.95, source="test_probe") is True

    primary = orchestrator._build_primary_strategy(False, pinned_language="en")
    assert primary.strategy_name == "primary_cpu_adaptive_fast_v1"
    assert primary.beam_size == 1
    assert primary.best_of == 1
    assert primary.language == "en"

    instruction = RepairInstruction(
        chunk_id="chunk:000001",
        action=RepairAction.LANGUAGE_RETRY,
        reason=RepairReason.LANGUAGE_UNCERTAINTY,
        strategy_name="language_locked_retry_v2",
        parent_candidate_id="candidate",
        audio_start=30.0,
        audio_end=60.0,
        beam_size=5,
        best_of=1,
        language="en",
    )
    reprobe = orchestrator._adapt_language_retry_instruction(instruction)
    assert reprobe.strategy_name == "cpu_language_auto_retry_v1"
    assert reprobe.language == "auto"

    switched = ASRAttemptResult(
        attempt_index=2,
        strategy_name="cpu_language_auto_retry_v1",
        segments=[TranscriptSegment(id=1, start=30.0, end=31.0, text="да")],
        decision=QualityDecision(status=QualityDecisionStatus.PASS, score=100),
        detected_language="ru",
        language_probability=0.91,
        stats={},
    )
    orchestrator._update_language_pin(switched, chunk_index=1)
    policy = orchestrator.current_language_policy()
    assert policy["pinned_language"] == "ru"
    assert policy["accepted_language_switches"] == 1


def test_language_pinning_supports_whisper_languages_without_script_heuristics(
    tmp_path: Path,
) -> None:
    planning = _planning(tmp_path)
    orchestrator = ASROrchestrator(
        engine=object(),
        runtime=planning.runtime,
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-fast.language-pinning-all-whisper"),
        execution_plan=planning.plan,
    )

    assert orchestrator.seed_language("tr", 0.94, source="test_probe") is True
    policy = orchestrator.current_language_policy()
    assert policy["pinned_language"] == "tr"
    assert policy["expected_scripts"] == []


def test_cpu_fast_path_quality_budget_is_not_disabled_by_realtime_rtf_target(
    tmp_path: Path,
) -> None:
    planning = _planning(tmp_path)
    orchestrator = ASROrchestrator(
        engine=object(),
        runtime=planning.runtime,
        config=planning.effective_config,
        logger=logging.getLogger("test.cpu-fast.non-realtime-governor"),
        execution_plan=planning.plan,
    )

    orchestrator._update_speed_state(30.0, 120.0)
    orchestrator._update_speed_state(30.0, 120.0)

    assert orchestrator.current_rtf == pytest.approx(4.0)
    assert orchestrator.speed_governor_active is False


def test_cpu_fast_config_rejects_unsafe_ram_floor() -> None:
    config = replace(AppConfig.from_env(), cpu_fast_min_free_ram_mb=128)
    with pytest.raises(ValueError, match="CPU_FAST_MIN_FREE_RAM_MB"):
        config.validate()


def test_decoded_audio_buffer_rejects_use_after_close() -> None:
    buffer = DecodedAudioBuffer(
        sample_rate=16_000,
        sample_count=16_000,
        storage="memory",
        estimated_bytes=64_000,
        available_ram_before_bytes=None,
        samples=np.zeros(16_000, dtype=np.float32),
    )
    buffer.close()
    with pytest.raises(RuntimeError, match="closed"):
        buffer.slice(start_seconds=0.0, duration_seconds=1.0)


def _benchmark_result(
    *,
    enabled: bool,
    rtf: float,
    inference_seconds: float,
    wer: float | None,
    hallucination_ratio: float | None,
    reference_hallucination: float | None = None,
    reference_metric: str = "hallucinated_words_per_silence_minute",
    chunks: int,
    error: str | None = None,
) -> BenchmarkCaseResult:
    details: dict[str, object] = {
        "benchmark_case": {
            "cpu_adaptive_fast_path": enabled,
            "model_size_override": "medium",
        },
        "quality_summary": (
            {}
            if hallucination_ratio is None
            else {"hallucination_ratio": hallucination_ratio}
        ),
        "pipeline_metrics": {"chunk_count": chunks},
        "hallucination_evidence": {
            "reference": {
                "available": reference_hallucination is not None,
                "release_gate": reference_hallucination is not None,
                "metric": reference_metric,
                "metrics": {
                    reference_metric: reference_hallucination,
                },
            }
        },
    }
    if error is not None:
        details["error"] = error
    return BenchmarkCaseResult(
        name=f"balanced__model_medium__cpu_fast_{int(enabled)}",
        profile="balanced",
        smart_audio_prep=True,
        confidence_retry=True,
        model_size="medium",
        device="cpu",
        compute_type="int8",
        wer=wer,
        cer=wer,
        rtf=rtf,
        processing_seconds=rtf * 100.0,
        inference_seconds=inference_seconds,
        audio_duration_seconds=100.0,
        quality_score=100,
        retry_improvement=None,
        details=details,
    )


def test_benchmark_matrix_preserves_legacy_cases_until_ab_is_requested(
    tmp_path: Path,
) -> None:
    config = _planning(tmp_path).effective_config
    ordinary = BenchmarkMatrix(
        profiles=("balanced",),
        compare_prepared_audio=False,
        compare_retry=False,
    ).build_cases(config)
    paired = BenchmarkMatrix(
        profiles=("balanced",),
        compare_prepared_audio=False,
        compare_retry=False,
        compare_cpu_fast_path=True,
        models=("medium", "large-v3-turbo"),
    ).build_cases(config)

    expected_name = (
        f"balanced__prep_{int(config.smart_audio_prep)}"
        f"__retry_{int(config.confidence_retry)}"
    )
    assert [case.name for case in ordinary] == [expected_name]
    assert ordinary[0].cpu_adaptive_fast_path is None
    assert len(paired) == 4
    assert {case.cpu_adaptive_fast_path for case in paired} == {False, True}
    assert {case.model_size for case in paired} == {"medium", "large-v3-turbo"}


def test_cpu_fast_path_gate_requires_speed_and_reference_quality() -> None:
    baseline = _benchmark_result(
        enabled=False,
        rtf=3.2,
        inference_seconds=300.0,
        wer=0.10,
        hallucination_ratio=0.02,
        reference_hallucination=1.5,
        chunks=5,
    )
    candidate = _benchmark_result(
        enabled=True,
        rtf=2.1,
        inference_seconds=200.0,
        wer=0.104,
        hallucination_ratio=0.22,
        reference_hallucination=1.5,
        chunks=2,
    )

    gate = evaluate_cpu_fast_path_gate([baseline, candidate])

    assert gate.ready is True
    assert gate.passed is True
    assert gate.pairs[0].rtf_source == "inference_rtf"
    assert gate.pairs[0].rtf_reduction == pytest.approx(1 / 3, abs=1e-6)
    assert gate.pairs[0].wer_delta == pytest.approx(0.004)
    assert gate.pairs[0].hallucination_ratio_delta == pytest.approx(0.20)
    assert gate.pairs[0].reference_hallucination_delta == 0.0
    assert gate.pairs[0].baseline_chunk_count == 5
    assert gate.pairs[0].candidate_chunk_count == 2


def test_cpu_fast_path_gate_never_passes_without_reference_or_after_failure() -> None:
    baseline = _benchmark_result(
        enabled=False,
        rtf=3.2,
        inference_seconds=300.0,
        wer=None,
        hallucination_ratio=0.0,
        chunks=5,
    )
    candidate = _benchmark_result(
        enabled=True,
        rtf=1.9,
        inference_seconds=180.0,
        wer=None,
        hallucination_ratio=0.0,
        chunks=1,
    )
    no_reference = evaluate_cpu_fast_path_gate([baseline, candidate])
    assert no_reference.ready is False
    assert no_reference.passed is False
    assert any("--reference" in issue for issue in no_reference.issues)

    candidate.details["error"] = "native decoder failed"
    failed = evaluate_cpu_fast_path_gate([baseline, candidate])
    assert failed.ready is False
    assert failed.passed is False
    assert failed.pairs[0].speed_passed is False
    assert any("candidate" in issue for issue in failed.issues)


def test_cpu_fast_path_gate_rejects_diagnostic_only_reference_metric() -> None:
    baseline = _benchmark_result(
        enabled=False,
        rtf=3.0,
        inference_seconds=280.0,
        wer=0.10,
        hallucination_ratio=0.10,
        reference_hallucination=0.5,
        chunks=5,
    )
    candidate = _benchmark_result(
        enabled=True,
        rtf=1.5,
        inference_seconds=140.0,
        wer=0.09,
        hallucination_ratio=0.05,
        reference_hallucination=0.4,
        chunks=2,
    )
    for case in (baseline, candidate):
        case.details["hallucination_evidence"]["reference"]["release_gate"] = False

    gate = evaluate_cpu_fast_path_gate([baseline, candidate])

    assert gate.ready is False
    assert gate.passed is False
    assert gate.pairs[0].quality_evidence_available is False


def test_cpu_fast_path_gate_fails_on_reference_backed_silence_regression() -> None:
    baseline = _benchmark_result(
        enabled=False,
        rtf=3.0,
        inference_seconds=280.0,
        wer=0.10,
        hallucination_ratio=0.20,
        reference_hallucination=0.5,
        chunks=5,
    )
    candidate = _benchmark_result(
        enabled=True,
        rtf=1.5,
        inference_seconds=140.0,
        wer=0.09,
        hallucination_ratio=0.01,
        reference_hallucination=0.75,
        chunks=2,
    )

    gate = evaluate_cpu_fast_path_gate([baseline, candidate])

    assert gate.ready is True
    assert gate.passed is False
    assert gate.pairs[0].hallucination_passed is False
    assert gate.pairs[0].reference_hallucination_delta == 0.25


def test_cpu_fast_path_gate_accepts_verified_timed_word_metric() -> None:
    baseline = _benchmark_result(
        enabled=False,
        rtf=3.0,
        inference_seconds=280.0,
        wer=0.10,
        hallucination_ratio=0.20,
        reference_hallucination=1.2,
        reference_metric="unsupported_words_per_audio_minute",
        chunks=5,
    )
    candidate = _benchmark_result(
        enabled=True,
        rtf=1.5,
        inference_seconds=140.0,
        wer=0.09,
        hallucination_ratio=0.01,
        reference_hallucination=1.0,
        reference_metric="unsupported_words_per_audio_minute",
        chunks=2,
    )

    gate = evaluate_cpu_fast_path_gate([baseline, candidate])

    assert gate.ready is True
    assert gate.passed is True
    assert gate.policy_version == "cpu-fast-path-gate-v3"
    assert gate.pairs[0].reference_hallucination_metric == "unsupported_words_per_audio_minute"
    assert gate.pairs[0].reference_hallucination_delta == pytest.approx(-0.2)
