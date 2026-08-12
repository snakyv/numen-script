from __future__ import annotations

import hashlib
import logging
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from app.core.config import AppConfig
from app.core.models import BenchmarkCaseResult, BenchmarkReport
from app.core.pipeline import LocalTranscriber
from app.evaluation.cpu_fast_path_gate import evaluate_cpu_fast_path_gate
from app.evaluation.hallucination_metrics import (
    calculate_timed_reference_hallucination_metrics,
)
from app.evaluation.metrics import calculate_error_rates, calculate_performance_metrics
from app.evaluation.reference_loader import ReferenceTranscript, load_reference
from app.evaluation.silence_metrics import calculate_silence_metrics
from app.media.file_utils import build_output_paths
from app.storage.manifest import ManifestStore, now_utc_iso, write_json


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """One isolated benchmark configuration."""

    name: str
    profile: str
    smart_audio_prep: bool
    confidence_retry: bool
    use_prepared_audio: bool = True
    cpu_adaptive_fast_path: bool | None = None
    model_size: str | None = None
    extra_config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BenchmarkMatrix:
    """Benchmark matrix definition.

    Each profile is tested with smart-audio-prep on/off and retry on/off,
    depending on matrix flags. This is intentionally explicit so benchmark
    reports are reproducible.
    """

    profiles: tuple[str, ...]
    compare_prepared_audio: bool = True
    compare_retry: bool = True
    compare_cpu_fast_path: bool = False
    models: tuple[str, ...] = ()

    def build_cases(self, base_config: AppConfig) -> list[BenchmarkCase]:
        cases: list[BenchmarkCase] = []

        for profile in self.profiles:
            prep_values = (
                (False, True)
                if self.compare_prepared_audio
                else (base_config.smart_audio_prep,)
            )
            retry_values = (
                (False, True)
                if self.compare_retry
                else (base_config.confidence_retry,)
            )
            fast_path_values = (
                (False, True) if self.compare_cpu_fast_path else (None,)
            )
            model_values: tuple[str | None, ...] = self.models or (None,)

            for prep in prep_values:
                for retry in retry_values:
                    for model_size in model_values:
                        for fast_path in fast_path_values:
                            name = f"{profile}__prep_{int(prep)}__retry_{int(retry)}"
                            if model_size is not None:
                                name += f"__model_{model_size}"
                            if self.compare_cpu_fast_path:
                                name += f"__cpu_fast_{int(fast_path)}"
                            cases.append(
                                BenchmarkCase(
                                    name=name,
                                    profile=profile,
                                    smart_audio_prep=prep,
                                    confidence_retry=retry,
                                    use_prepared_audio=prep,
                                    cpu_adaptive_fast_path=fast_path,
                                    model_size=model_size,
                                )
                            )

        return cases


class BenchmarkRunner:
    """Run isolated transcription benchmarks and produce JSON reports.

    The runner is intentionally separate from the production pipeline. It creates
    a cloned AppConfig per case, runs a normal LocalTranscriber, then compares the
    result against an optional ground-truth reference.
    """

    def __init__(
        self,
        base_config: AppConfig,
        logger: logging.Logger,
        *,
        reference: ReferenceTranscript | None = None,
    ) -> None:
        self.base_config = base_config
        self.logger = logger
        self.reference = reference

    @classmethod
    def from_reference_path(
        cls,
        base_config: AppConfig,
        logger: logging.Logger,
        reference_path: Path | str | None,
    ) -> BenchmarkRunner:
        return cls(base_config, logger, reference=load_reference(reference_path))

    def _config_for_case(
        self,
        case: BenchmarkCase,
        *,
        output_dir: Path | None = None,
        temp_dir: Path | None = None,
    ) -> AppConfig:
        explicit_overrides = set(self.base_config.explicit_overrides)
        updates = {
            "profile": case.profile,
            "smart_audio_prep": case.smart_audio_prep,
            "confidence_retry": case.confidence_retry,
            **case.extra_config,
        }
        if case.cpu_adaptive_fast_path is not None:
            updates["cpu_adaptive_fast_path"] = case.cpu_adaptive_fast_path
            explicit_overrides.add("cpu_adaptive_fast_path")
        if case.model_size is not None:
            updates["model_size"] = case.model_size
            explicit_overrides.add("model_size")
        if output_dir is not None:
            updates["output_dir"] = output_dir
        if temp_dir is not None:
            updates["temp_dir"] = temp_dir
        updates["explicit_overrides"] = tuple(sorted(explicit_overrides))

        return replace(self.base_config, **updates)

    def run_case(
        self,
        input_file: Path,
        case: BenchmarkCase,
        *,
        output_dir: Path | None = None,
        temp_dir: Path | None = None,
    ) -> BenchmarkCaseResult:
        """Run a single benchmark case."""

        config = self._config_for_case(
            case,
            output_dir=output_dir,
            temp_dir=temp_dir,
        )
        started = time.perf_counter()
        transcriber = LocalTranscriber(config, self.logger)

        result, saved_files = transcriber.transcribe_file(input_file)

        elapsed = time.perf_counter() - started
        hypothesis = result.full_text(include_speakers=False)
        reference_text = None if self.reference is None else self.reference.text

        error_rates = calculate_error_rates(reference_text, hypothesis)
        pipeline_metrics = result.settings.get("pipeline_metrics", {})
        inference_seconds = pipeline_metrics.get("asr_inference_seconds_total")
        performance = calculate_performance_metrics(
            processing_seconds=elapsed,
            audio_duration_seconds=result.total_duration,
            inference_seconds=None if inference_seconds is None else float(inference_seconds),
        )
        quality_summary = result.settings.get("quality_summary", {})
        retry_report = result.settings.get("retry_report", {})
        release_hallucination_metrics: dict[str, Any] | None = None
        release_hallucination_metric: str | None = None
        release_hallucination_source: str | None = None
        diagnostic_silence_metrics = None
        if self.reference is not None and self.reference.diagnostic_silence_regions:
            diagnostic_silence_metrics = calculate_silence_metrics(
                result.segments,
                self.reference.diagnostic_silence_regions,
            ).to_dict()
        if self.reference is not None and self.reference.release_silence_regions:
            release_hallucination_metrics = calculate_silence_metrics(
                result.segments,
                self.reference.release_silence_regions,
            ).to_dict()
            release_hallucination_metric = "hallucinated_words_per_silence_minute"
            release_hallucination_source = "human_verified_silence_regions"
        elif (
            self.reference is not None
            and self.reference.timed_words
            and self.reference.timed_words_release_eligible
        ):
            release_hallucination_metrics = (
                calculate_timed_reference_hallucination_metrics(
                    result.segments,
                    self.reference.timed_words,
                    audio_duration_seconds=result.total_duration,
                ).to_dict()
            )
            release_hallucination_metric = "unsupported_words_per_audio_minute"
            release_hallucination_source = "verified_timed_reference_words"

        reference_trust = (
            {}
            if self.reference is None
            else {
                "release_silence_region_count": len(
                    self.reference.release_silence_regions
                ),
                "diagnostic_silence_region_count": len(
                    self.reference.diagnostic_silence_regions
                ),
                "silence_release_reason": self.reference.silence_release_reason,
                "timed_word_count": len(self.reference.timed_words),
                "timed_words_release_eligible": (
                    self.reference.timed_words_release_eligible
                ),
                "timed_words_release_reason": (
                    self.reference.timed_words_release_reason
                ),
            }
        )

        return BenchmarkCaseResult(
            name=case.name,
            profile=result.profile_name,
            smart_audio_prep=case.smart_audio_prep,
            confidence_retry=case.confidence_retry,
            model_size=result.model_size,
            device=result.device,
            compute_type=result.compute_type,
            wer=error_rates.wer,
            cer=error_rates.cer,
            rtf=performance.rtf,
            processing_seconds=performance.processing_seconds,
            inference_seconds=performance.inference_seconds,
            audio_duration_seconds=performance.audio_duration_seconds,
            quality_score=quality_summary.get("score"),
            retry_improvement=retry_report.get("retry_improvement"),
            output_files={key: str(path) for key, path in saved_files.items()},
            details={
                "error_rates": error_rates.to_dict(),
                "performance": performance.to_dict(),
                "quality_summary": quality_summary,
                "hallucination_evidence": {
                    "heuristic": {
                        "metric": "flagged_segment_ratio",
                        "value": quality_summary.get("hallucination_ratio"),
                        "release_gate": False,
                    },
                    "reference": {
                        "available": release_hallucination_metrics is not None,
                        "source": release_hallucination_source,
                        "metric": release_hallucination_metric,
                        "schema_version": (
                            None if self.reference is None else self.reference.schema_version
                        ),
                        "metrics": release_hallucination_metrics or {},
                        "release_gate": release_hallucination_metrics is not None,
                        "trust": reference_trust,
                        "diagnostics": {
                            "automatic_gap_metrics": diagnostic_silence_metrics or {},
                            "automatic_gap_release_gate": False,
                        },
                    },
                },
                "retry_report": retry_report,
                "pipeline_metrics": pipeline_metrics,
                "benchmark_case": {
                    "cpu_adaptive_fast_path": case.cpu_adaptive_fast_path,
                    "model_size_override": case.model_size,
                    "output_root": str(config.output_dir),
                    "temp_root": str(config.temp_dir),
                },
            },
        )

    def run_cases(self, input_file: Path, cases: Iterable[BenchmarkCase]) -> BenchmarkReport:
        """Run all cases and return a structured report."""

        input_path = Path(input_file)
        case_list = list(cases)
        results: list[BenchmarkCaseResult] = []
        started_at = now_utc_iso()
        run_id = _benchmark_run_id()

        for index, case in enumerate(case_list, start=1):
            self.logger.info("Benchmark case started: %s", case.name)
            case_directory = _benchmark_case_directory(index, case.name)
            case_output_dir = self.base_config.output_dir / "benchmarks" / run_id / case_directory
            case_temp_dir = self.base_config.temp_dir / "benchmarks" / run_id / case_directory
            try:
                results.append(
                    self.run_case(
                        input_path,
                        case,
                        output_dir=case_output_dir,
                        temp_dir=case_temp_dir,
                    )
                )
            except Exception as exc:
                self.logger.exception("Benchmark case failed: %s", case.name)
                results.append(
                    BenchmarkCaseResult(
                        name=case.name,
                        profile=case.profile,
                        smart_audio_prep=case.smart_audio_prep,
                        confidence_retry=case.confidence_retry,
                        model_size="unknown",
                        device="unknown",
                        compute_type="unknown",
                        wer=None,
                        cer=None,
                        rtf=0.0,
                        processing_seconds=0.0,
                        inference_seconds=None,
                        audio_duration_seconds=0.0,
                        quality_score=None,
                        retry_improvement=None,
                        output_files={},
                        details={
                            "error": str(exc),
                            "benchmark_case": {
                                "cpu_adaptive_fast_path": case.cpu_adaptive_fast_path,
                                "model_size_override": case.model_size,
                                "output_root": str(case_output_dir),
                                "temp_root": str(case_temp_dir),
                            },
                        },
                    )
                )

        report = BenchmarkReport(
            input_file=str(input_path),
            reference_file=None if self.reference is None else self.reference.source_path,
            created_at_utc=started_at,
            cases=results,
        )
        if any(case.cpu_adaptive_fast_path is not None for case in case_list):
            report.cpu_fast_path_gate = evaluate_cpu_fast_path_gate(results).to_dict()

        return report

    def run_matrix(self, input_file: Path, matrix: BenchmarkMatrix) -> BenchmarkReport:
        """Run a full benchmark matrix."""

        return self.run_cases(input_file, matrix.build_cases(self.base_config))

    def save_report(self, report: BenchmarkReport, output_path: Path) -> Path:
        """Save report as JSON."""

        write_json(output_path, report.to_dict())
        return output_path

    def save_next_to_manifest(self, input_file: Path, report: BenchmarkReport) -> Path:
        """Save benchmark report in the same output folder as the task manifest."""

        paths = build_output_paths(self.base_config.output_dir, input_file)
        store = ManifestStore(paths.manifest_path)
        return store.save_benchmark_report(report.to_dict())


def run_default_benchmark(
    *,
    input_file: Path,
    config: AppConfig,
    logger: logging.Logger,
    reference_path: Path | str | None = None,
    output_path: Path | None = None,
) -> BenchmarkReport:
    """Convenience entry point for CLI or tests."""

    profiles = config.benchmark_profiles or (config.profile,)
    runner = BenchmarkRunner.from_reference_path(config, logger, reference_path)
    matrix = BenchmarkMatrix(
        profiles=tuple(profiles),
        compare_prepared_audio=config.benchmark_compare_prepared_audio,
        compare_retry=config.benchmark_compare_retry,
    )
    report = runner.run_matrix(input_file, matrix)

    if output_path is not None:
        runner.save_report(report, output_path)
    else:
        runner.save_next_to_manifest(input_file, report)

    return report


def _benchmark_run_id() -> str:
    return f"run-{uuid.uuid4().hex[:16]}"


def _benchmark_case_directory(index: int, case_name: str) -> str:
    digest = hashlib.sha256(case_name.encode("utf-8")).hexdigest()[:8]
    # Keep Windows paths comfortably below legacy MAX_PATH once the pipeline's
    # input-derived directory and export filenames are appended.
    return f"{index:03d}-{digest}"
