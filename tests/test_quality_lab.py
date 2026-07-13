from __future__ import annotations

import json
import logging
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from app.core.config import AppConfig
from app.core.models import PipelineTelemetry, TranscriptResult, TranscriptSegment, TranscriptWord
from app.evaluation.baseline import create_baseline
from app.evaluation.calibration import (
    CalibrationConstraints,
    CalibrationTrial,
    calibrate_trials,
)
from app.evaluation.comparison import compare_runs
from app.evaluation.environment import EnvironmentSnapshot
from app.evaluation.manifest import (
    BenchmarkSample,
    CorpusManifest,
    CorpusSplit,
    SampleDifficulty,
    save_corpus_manifest,
    sha256_file,
)
from app.evaluation.metrics import calculate_error_rates
from app.evaluation.pareto import calculate_pareto_frontier
from app.evaluation.regression import RegressionRules, evaluate_regression_gate
from app.evaluation.repair_attribution import build_repair_evaluation
from app.evaluation.runner import QualityLabRunner, QualityRunOptions
from app.evaluation.validation import validate_corpus_manifest
from app.storage.manifest import write_json


def _config(tmp_path: Path) -> AppConfig:
    return replace(
        AppConfig.from_env(),
        profile="balanced",
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "db" / "jobs.sqlite3",
        explicit_overrides=(),
    )


def _wave(path: Path, duration_seconds: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(b"\x00\x00" * int(16_000 * duration_seconds))


def _reference(path: Path, text: str = "hello world") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "text": text,
                "segments": [
                    {
                        "start": 0.1,
                        "end": 0.9,
                        "text": text,
                        "speaker": "SPEAKER_00",
                        "words": [
                            {"start": 0.1, "end": 0.4, "word": "hello"},
                            {"start": 0.5, "end": 0.9, "word": "world"},
                        ],
                    }
                ],
                "words": [
                    {"start": 0.1, "end": 0.4, "word": "hello"},
                    {"start": 0.5, "end": 0.9, "word": "world"},
                ],
                "silence_regions": [],
                "speakers": ["SPEAKER_00"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _manifest(tmp_path: Path, *, split: CorpusSplit = CorpusSplit.VALIDATION) -> Path:
    audio = tmp_path / "samples" / "sample.wav"
    reference = tmp_path / "references" / "sample.json"
    _wave(audio)
    _reference(reference)
    manifest = CorpusManifest(
        corpus_id="test-corpus",
        corpus_version="1.0.0",
        samples=(
            BenchmarkSample(
                sample_id="sample-1",
                audio_path="samples/sample.wav",
                reference_path="references/sample.json",
                audio_sha256=sha256_file(audio),
                language="en",
                duration_seconds=1.0,
                split=split,
                tags=("clean", "short_utterances"),
                expected_speakers=1,
                difficulty=SampleDifficulty.EASY,
            ),
        ),
    )
    path = tmp_path / "corpus.json"
    save_corpus_manifest(path, manifest)
    return path


def _environment() -> EnvironmentSnapshot:
    return EnvironmentSnapshot(
        captured_at_utc="2026-07-11T00:00:00+00:00",
        python_version="3.12",
        platform="test",
        machine="test",
        processor="test",
        git_commit="abc",
        git_dirty=False,
        packages={},
        cpu_count=8,
        total_ram_bytes=1024,
        cuda_available=False,
        cuda_device_name=None,
        environment_fingerprint="e" * 64,
    )


def test_corpus_validation_checks_hash_paths_and_split_leakage(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    duplicate = dict(manifest["samples"][0])
    duplicate["sample_id"] = "sample-2"
    duplicate["split"] = "calibration"
    manifest["samples"].append(duplicate)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded = CorpusManifest.from_dict(manifest)
    report = validate_corpus_manifest(loaded, manifest_path)

    assert not report.valid
    assert any(item.code == "split_leakage" for item in report.errors)


def test_error_rates_include_edit_operation_counts() -> None:
    metrics = calculate_error_rates("one two three", "one four extra")

    assert metrics.substitutions == 2
    assert metrics.deletions == 0
    assert metrics.insertions == 0
    assert metrics.hits == 1
    assert metrics.wer == pytest.approx(2 / 3)


def test_quality_lab_runner_uses_production_contract_and_writes_artifacts(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path / "corpus")
    exported = tmp_path / "export.txt"
    exported.write_text("hello world", encoding="utf-8")

    class FakeTranscriber:
        def __init__(self, config: AppConfig, _logger: logging.Logger) -> None:
            self.config = config

        def transcribe_file(self, _input_path: Path):
            segment = TranscriptSegment(
                id=1,
                start=0.1,
                end=0.9,
                text="hello world",
                speaker="SPEAKER_00",
                words=[
                    TranscriptWord(0.1, 0.4, "hello", 0.99),
                    TranscriptWord(0.5, 0.9, "world", 0.99),
                ],
            )
            telemetry = PipelineTelemetry(
                processing_seconds=0.2,
                audio_duration_seconds=1.0,
                transcription_duration_seconds=0.2,
                asr_inference_seconds_total=0.1,
                rtf=0.2,
                chunk_count=1,
                model_size="medium",
                device="cpu",
                compute_type="int8",
                engine="standard",
            )
            result = TranscriptResult(
                input_file="sample.wav",
                source_stem="sample",
                total_duration=1.0,
                detected_language="en",
                language_probability=0.99,
                profile_name="balanced",
                model_size="medium",
                device="cpu",
                compute_type="int8",
                segments=[segment],
                settings={
                    "execution_plan": {"plan_hash": "a" * 64},
                    "segmentation_report": {
                        "effective_owner": "external_vad",
                        "internal_vad_calls": 0,
                    },
                    "repair_report": {
                        "primary_candidates": 1,
                        "extra_decode_attempts": 0,
                        "accepted_repairs": 0,
                    },
                },
                created_at_utc="2026-07-11T00:00:00+00:00",
                pipeline_telemetry=telemetry,
            )
            return result, {"txt": exported}

    output_root = tmp_path / "runs"
    report = QualityLabRunner(
        _config(tmp_path),
        logging.getLogger("quality-lab-test"),
        transcriber_factory=FakeTranscriber,
        environment=_environment(),
    ).run_manifest(
        manifest_path,
        QualityRunOptions(run_id="candidate", output_dir=output_root),
    )

    assert report.aggregate["wer"] == 0.0
    assert report.aggregate["cer"] == 0.0
    assert report.aggregate["failed_sample_count"] == 0
    assert report.buckets["tags"]["clean"]["wer"] == 0.0
    run_dir = output_root / "candidate"
    assert (run_dir / "run.json").is_file()
    assert (run_dir / "samples" / "sample-1" / "result.json").is_file()
    assert (run_dir / "samples" / "sample-1" / "segmentation_report.json").is_file()
    assert (run_dir / "samples" / "sample-1" / "repair_report.json").is_file()


def _run_payload(run_id: str, *, wer: float, cer: float, rtf: float) -> dict[str, object]:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "corpus_identity": "c" * 64,
        "aggregate": {
            "wer": wer,
            "cer": cer,
            "rtf": rtf,
            "short_utterance_recall": 1.0,
            "harmful_repair_rate": 0.0,
            "hallucinated_words_per_silence_minute": 0.0,
            "failed_sample_count": 0,
            "sample_count": 1,
        },
        "buckets": {},
        "samples": [
            {
                "sample_id": "sample-1",
                "status": "completed",
                "metrics": {
                    "text": {"wer": wer, "cer": cer},
                    "boundary": {"short_utterance_recall": 1.0},
                    "silence": {"hallucinated_words_per_silence_minute": 0.0},
                    "repair": {"extra_decode_attempts": 0},
                },
                "runtime": {"rtf": rtf},
            }
        ],
    }


def test_comparison_gate_baseline_and_pareto(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "run-a"
    candidate_dir = tmp_path / "run-b"
    baseline_dir.mkdir()
    candidate_dir.mkdir()
    write_json(baseline_dir / "run.json", _run_payload("a", wer=0.2, cer=0.1, rtf=0.5))
    write_json(candidate_dir / "run.json", _run_payload("b", wer=0.1, cer=0.05, rtf=0.6))
    (baseline_dir / "aggregate.json").write_text("{}", encoding="utf-8")

    comparison = compare_runs(baseline_dir / "run.json", candidate_dir / "run.json")
    assert comparison["verdict_counts"]["improved"] == 1
    assert comparison["aggregate_deltas"]["wer"] == pytest.approx(-0.1)

    rules = RegressionRules(
        max_wer_delta=0.0,
        max_cer_delta=0.0,
        max_rtf_ratio=1.25,
        max_harmful_repair_rate_delta=0.0,
        max_hallucinated_words_per_silence_minute_delta=0.0,
        min_short_utterance_recall_delta=0.0,
    )
    gate = evaluate_regression_gate(baseline_dir / "run.json", candidate_dir / "run.json", rules)
    assert gate.passed

    baseline = create_baseline(baseline_dir, tmp_path / "baselines" / "stage5")
    assert (baseline / "baseline_metadata.json").is_file()
    with pytest.raises(FileExistsError):
        create_baseline(baseline_dir, baseline)

    pareto = calculate_pareto_frontier([baseline_dir / "run.json", candidate_dir / "run.json"])
    assert {item["run_id"] for item in pareto["frontier"]} == {"a", "b"}


def test_calibration_is_allowlisted_constrained_and_calibration_only() -> None:
    constraints = CalibrationConstraints(
        max_harmful_repair_rate=0.02,
        max_rtf=1.0,
        max_false_silence_rate=0.01,
        min_short_utterance_recall=0.9,
    )
    trials = [
        CalibrationTrial(
            "good",
            "calibration",
            {"repetition_threshold": 0.3},
            {
                "wer": 0.1,
                "cer": 0.05,
                "rtf": 0.5,
                "harmful_repair_rate": 0.0,
                "false_silence_rate": 0.0,
                "short_utterance_recall": 1.0,
            },
        ),
        CalibrationTrial(
            "validation-leak",
            "validation",
            {"repetition_threshold": 0.2},
            {
                "wer": 0.01,
                "cer": 0.01,
                "rtf": 0.2,
                "harmful_repair_rate": 0.0,
                "false_silence_rate": 0.0,
                "short_utterance_recall": 1.0,
            },
        ),
    ]

    result = calibrate_trials(trials, constraints)

    assert result.selected_trial_id == "good"
    assert "validation-leak" in result.rejected_trials
    with pytest.raises(ValueError, match="non-allowlisted"):
        CalibrationTrial.from_dict(
            {
                "trial_id": "bad",
                "split": "calibration",
                "parameters": {"model_name": 1},
                "metrics": {},
            }
        )


def test_repair_candidate_summaries_enable_reference_attribution(tmp_path: Path) -> None:
    reference_path = tmp_path / "reference.json"
    _reference(reference_path, "hello world")
    from app.evaluation.corpus import load_benchmark_reference

    reference = load_benchmark_reference(reference_path)
    report = {
        "primary_candidates": 1,
        "accepted_candidates": {"chunk:0": "repair"},
        "review_required": 0,
        "budget_exhausted": 0,
        "budget": {"extra_audio_seconds_used": 1.0, "wall_seconds_used": 0.2},
        "candidate_summaries": [
            {
                "candidate_id": "primary",
                "chunk_id": "chunk:0",
                "action": "primary_decode",
                "audio_start": 0.0,
                "audio_end": 1.0,
                "attempt_index": 1,
                "outcome": "needs_chunk_repair",
                "text": "hello there",
                "evidence": {"hallucination_flags": [], "repetition_ratio": 0.0},
            },
            {
                "candidate_id": "repair",
                "parent_candidate_id": "primary",
                "chunk_id": "chunk:0",
                "action": "chunk_retry",
                "audio_start": 0.0,
                "audio_end": 1.0,
                "attempt_index": 2,
                "outcome": "accepted",
                "text": "hello world",
                "evidence": {"hallucination_flags": [], "repetition_ratio": 0.0},
            },
        ],
    }

    metrics = build_repair_evaluation(reference, report, audio_duration_seconds=1.0)

    assert metrics.evaluated_repairs == 1
    assert metrics.improved_repairs == 1
    assert metrics.harmful_repairs == 0
    assert metrics.mean_wer_delta == pytest.approx(-0.5)


def test_corpus_identity_is_semantic_and_order_independent(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    reference = tmp_path / "sample.json"
    _wave(audio)
    _reference(reference)
    first_sample = BenchmarkSample(
        sample_id="b",
        audio_path="sample.wav",
        reference_path="sample.json",
        audio_sha256=sha256_file(audio),
        language="en",
        duration_seconds=1.0,
        split=CorpusSplit.VALIDATION,
    )
    second_sample = replace(first_sample, sample_id="a")
    first = CorpusManifest(
        corpus_id="corpus",
        corpus_version="1",
        samples=(first_sample, second_sample),
        created_at_utc="2026-01-01T00:00:00+00:00",
    )
    second = CorpusManifest(
        corpus_id="corpus",
        corpus_version="1",
        samples=(second_sample, first_sample),
        created_at_utc="2026-07-11T00:00:00+00:00",
    )

    assert first.identity == second.identity


def test_quality_run_directory_cannot_be_silently_overwritten(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path / "corpus")
    output_root = tmp_path / "runs"
    occupied = output_root / "same-run"
    occupied.mkdir(parents=True)
    (occupied / "marker.txt").write_text("keep", encoding="utf-8")

    runner = QualityLabRunner(
        _config(tmp_path),
        logging.getLogger("quality-lab-overwrite"),
        transcriber_factory=lambda *_args, **_kwargs: object(),
        environment=_environment(),
    )

    with pytest.raises(FileExistsError, match="already exists"):
        runner.run_manifest(
            manifest_path,
            QualityRunOptions(run_id="same-run", output_dir=output_root),
        )
    assert (occupied / "marker.txt").read_text(encoding="utf-8") == "keep"


def test_boundary_ablation_is_injected_without_mutating_production_defaults(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path / "corpus")
    exported = tmp_path / "export.txt"
    exported.write_text("hello world", encoding="utf-8")
    observed: list[bool] = []

    class FakeTranscriber:
        def __init__(
            self,
            _config: AppConfig,
            _logger: logging.Logger,
            *,
            evaluation_controls,
        ) -> None:
            observed.append(evaluation_controls.boundary_reconciliation_enabled)

        def transcribe_file(self, _input_path: Path):
            result = TranscriptResult(
                input_file="sample.wav",
                source_stem="sample",
                total_duration=1.0,
                detected_language="en",
                language_probability=1.0,
                profile_name="balanced",
                model_size="medium",
                device="cpu",
                compute_type="int8",
                segments=[TranscriptSegment(id=1, start=0.1, end=0.9, text="hello world")],
                settings={"repair_report": {}, "segmentation_report": {}},
                created_at_utc="2026-07-11T00:00:00+00:00",
            )
            return result, {"txt": exported}

    QualityLabRunner(
        _config(tmp_path),
        logging.getLogger("quality-lab-ablation"),
        transcriber_factory=FakeTranscriber,
        environment=_environment(),
    ).run_manifest(
        manifest_path,
        QualityRunOptions(
            run_id="ablation",
            output_dir=tmp_path / "runs",
            ablation="boundary_reconciliation_disabled",
        ),
    )

    assert observed == [False]


def test_diarization_metrics_map_arbitrary_speaker_labels() -> None:
    from app.evaluation.corpus import ReferenceSegment
    from app.evaluation.diarization_metrics import calculate_diarization_metrics

    references = [
        ReferenceSegment(0.0, 1.0, "one", speaker="A"),
        ReferenceSegment(1.0, 2.0, "two", speaker="B"),
    ]
    hypotheses = [
        TranscriptSegment(1, 0.0, 1.0, "one", speaker="SPEAKER_01"),
        TranscriptSegment(2, 1.0, 2.0, "two", speaker="SPEAKER_00"),
    ]

    metrics = calculate_diarization_metrics(
        references,
        hypotheses,
        audio_duration_seconds=2.0,
        frame_seconds=0.1,
    )

    assert metrics.der == pytest.approx(0.0)
    assert metrics.jer == pytest.approx(0.0)
    assert metrics.speaker_mapping == {"SPEAKER_00": "B", "SPEAKER_01": "A"}


def test_baseline_integrity_and_stability_analysis(tmp_path: Path) -> None:
    from app.evaluation.baseline import verify_baseline
    from app.evaluation.stability import analyze_run_stability

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = _run_payload("first", wer=0.1, cer=0.05, rtf=0.5)
    second = _run_payload("second", wer=0.12, cer=0.06, rtf=0.55)
    first["configuration"] = {"profile": "balanced"}
    second["configuration"] = {"profile": "balanced"}
    write_json(first_dir / "run.json", first)
    write_json(second_dir / "run.json", second)

    baseline = create_baseline(first_dir, tmp_path / "baseline")
    assert verify_baseline(baseline)
    (baseline / "run.json").write_text("{}", encoding="utf-8")
    assert not verify_baseline(baseline)

    stability = analyze_run_stability([first_dir / "run.json", second_dir / "run.json"])
    assert stability["metrics"]["wer"]["observed_range"] == pytest.approx(0.02)


def test_resource_monitor_reuses_primed_process_for_cpu_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    from app.evaluation.runner import ResourceMonitor

    class FakeProcess:
        def __init__(self) -> None:
            self.cpu_values = iter((0.0, 37.5, 62.0))
            self.rss_values = iter((100, 200))

        def cpu_percent(self, interval: None = None) -> float:
            assert interval is None
            return next(self.cpu_values)

        def memory_info(self) -> SimpleNamespace:
            return SimpleNamespace(rss=next(self.rss_values))

    process = FakeProcess()
    process_factory_calls: list[int] = []

    def process_factory() -> FakeProcess:
        process_factory_calls.append(1)
        return process

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(Process=process_factory),
    )

    monitor = ResourceMonitor()
    monitor._prime_process_cpu_sampler()
    monitor._sample()
    monitor._sample()

    assert len(process_factory_calls) == 1
    assert monitor.peak_rss_bytes == 200
    assert monitor.peak_cpu_percent == 62.0
