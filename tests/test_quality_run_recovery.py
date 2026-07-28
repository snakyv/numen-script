from __future__ import annotations

import json
import logging
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from app.core.config import AppConfig
from app.core.models import TranscriptResult, TranscriptSegment, TranscriptWord
from app.evaluation.artifacts import verify_quality_run_integrity
from app.evaluation.environment import EnvironmentSnapshot, calculate_model_identity
from app.evaluation.manifest import (
    CORPUS_SCHEMA_VERSION,
    AnnotationRecord,
    AnnotationState,
    BenchmarkSample,
    CorpusManifest,
    CorpusSplit,
    CorpusState,
    save_corpus_manifest,
    sha256_file,
)
from app.evaluation.reference_schema import (
    REFERENCE_SCHEMA_VERSION,
    BenchmarkReference,
    ReferenceProvenance,
    ReferenceSegment,
    ReferenceWord,
    save_benchmark_reference,
)
from app.evaluation.runner import QualityLabRunner, QualityRunOptions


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


def _environment() -> EnvironmentSnapshot:
    packages = {"faster-whisper": "test"}
    model_revision = "test-revision"
    return EnvironmentSnapshot(
        captured_at_utc="2026-07-17T00:00:00+00:00",
        python_version="3.12",
        platform="test",
        machine="test",
        processor="test",
        git_commit="abc",
        git_dirty=False,
        packages=packages,
        cpu_count=8,
        total_ram_bytes=1024,
        cuda_available=False,
        cuda_device_name=None,
        environment_fingerprint="e" * 64,
        source_identity="s" * 64,
        source_kind="git_clean",
        source_clean=True,
        dependency_identity="d" * 64,
        model_identity=calculate_model_identity(
            packages,
            model_revision=model_revision,
            model_files_sha256=None,
        ),
        model_revision=model_revision,
        model_identity_complete=True,
    )


def _wave(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(b"\x00\x00" * 16_000)


def _write_reference(path: Path, text: str) -> None:
    save_benchmark_reference(
        path,
        BenchmarkReference(
            text=text,
            segments=(
                ReferenceSegment(
                    0.1,
                    0.9,
                    text,
                    words=(ReferenceWord(0.1, 0.9, text, word_id="word-1"),),
                    segment_id="segment-1",
                ),
            ),
            schema_version=REFERENCE_SCHEMA_VERSION,
            provenance=ReferenceProvenance("policy-v1", "text-v1"),
        ),
    )


def _manifest(root: Path) -> Path:
    samples: list[BenchmarkSample] = []
    for index in (1, 2):
        audio = root / "samples" / f"sample-{index}.wav"
        reference = root / "references" / f"sample-{index}.json"
        _wave(audio)
        _write_reference(reference, "hello")
        samples.append(
            BenchmarkSample(
                sample_id=f"sample-{index}",
                audio_path=f"samples/sample-{index}.wav",
                reference_path=f"references/sample-{index}.json",
                audio_sha256=sha256_file(audio),
                reference_sha256=sha256_file(reference),
                reference_schema_version=REFERENCE_SCHEMA_VERSION,
                language="en",
                duration_seconds=1.0,
                split=CorpusSplit.VALIDATION,
                source_group_id=f"source-{index}",
                speaker_group_ids=(f"speaker-{index}",),
                annotation=AnnotationRecord(
                    state=AnnotationState.REVIEWED,
                    annotator_id="annotator",
                    reviewer_id="reviewer",
                    policy_version="policy-v1",
                ),
            )
        )
    manifest = CorpusManifest(
        corpus_id="recovery-corpus",
        corpus_version="2.0.0",
        samples=tuple(samples),
        schema_version=CORPUS_SCHEMA_VERSION,
        annotation_policy_version="policy-v1",
        normalization_policy_version="text-v1",
        # Recovery behavior is independent of release qualification. Keep the
        # synthetic fixture honest: it has no frozen governance provenance.
        state=CorpusState.DRAFT,
    )
    path = root / "corpus.json"
    save_corpus_manifest(path, manifest)
    return path


def test_crash_resume_reference_invalidation_and_metric_quarantine(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path / "corpus")
    calls: list[str] = []

    class FakeTranscriber:
        def __init__(self, config: AppConfig, _logger: logging.Logger) -> None:
            self.config = config

        def transcribe_file(self, input_path: Path):
            calls.append(input_path.stem)
            export = self.config.output_dir / "fake.txt"
            export.parent.mkdir(parents=True, exist_ok=True)
            export.write_text("hello", encoding="utf-8")
            result = TranscriptResult(
                input_file=input_path.name,
                source_stem=input_path.stem,
                total_duration=1.0,
                detected_language="en",
                language_probability=1.0,
                profile_name="balanced",
                model_size="medium",
                device="cpu",
                compute_type="int8",
                segments=[
                    TranscriptSegment(
                        id=1,
                        start=0.1,
                        end=0.9,
                        text="hello",
                        words=[TranscriptWord(0.1, 0.9, "hello", 1.0)],
                    )
                ],
                settings={"repair_report": {}, "segmentation_report": {}},
                created_at_utc="2026-07-17T00:00:00+00:00",
            )
            return result, {"txt": export}

    runner = QualityLabRunner(
        _config(tmp_path),
        logging.getLogger("stage9-recovery"),
        transcriber_factory=FakeTranscriber,
        environment=_environment(),
    )
    output = tmp_path / "runs"
    with pytest.raises(InterruptedError):
        runner.run_manifest(
            manifest_path,
            QualityRunOptions(
                run_id="resume",
                output_dir=output,
                policy_path=Path("core_text"),
                stop_after_samples=1,
            ),
        )

    resumed = runner.run_manifest(
        manifest_path,
        QualityRunOptions(
            run_id="resume",
            output_dir=output,
            policy_path=Path("core_text"),
            resume=True,
        ),
    )
    assert sorted(calls) == ["sample-1", "sample-2"]
    assert sum(1 for item in resumed.samples if item.reused) == 1

    reference = manifest_path.parent / "references" / "sample-1.json"
    _write_reference(reference, "hello revised")
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_payload["samples"][0]["reference_sha256"] = sha256_file(reference)
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    changed_reference = runner.run_manifest(
        manifest_path,
        QualityRunOptions(
            run_id="resume",
            output_dir=output,
            policy_path=Path("core_text"),
            resume=True,
        ),
    )
    assert len(calls) == 2
    assert changed_reference.samples[0].metrics["text"]["wer"] > 0.0

    metrics_path = output / "resume" / "samples" / "sample-1" / "metrics.json"
    metrics_path.write_text("{}", encoding="utf-8")
    runner.run_manifest(
        manifest_path,
        QualityRunOptions(
            run_id="resume",
            output_dir=output,
            policy_path=Path("core_text"),
            resume=True,
        ),
    )

    assert len(calls) == 2
    assert any((output / "resume" / "quarantine").rglob("metrics.json"))
    assert changed_reference.metric_availability["wer"]["status"] == "measured"
    valid, failures = verify_quality_run_integrity(output / "resume")
    assert valid, failures


@pytest.mark.parametrize("run_id", ("", "../escape", "nested/run", "nested\\run", ".hidden"))
def test_quality_run_id_cannot_escape_output_root(tmp_path: Path, run_id: str) -> None:
    manifest_path = _manifest(tmp_path / "corpus")
    output = tmp_path / "runs"
    runner = QualityLabRunner(
        _config(tmp_path),
        logging.getLogger("invalid-run-id"),
        environment=_environment(),
    )

    with pytest.raises(ValueError, match="run_id"):
        runner.run_manifest(
            manifest_path,
            QualityRunOptions(run_id=run_id, output_dir=output),
        )

    assert not (tmp_path / "escape").exists()
