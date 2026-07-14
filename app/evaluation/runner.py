from __future__ import annotations

import inspect
import logging
import threading
import time
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from app.core.config import AppConfig
from app.core.models import TranscriptResult
from app.core.pipeline import LocalTranscriber
from app.evaluation.ablation import AblationSpec, get_ablation
from app.evaluation.aggregation import aggregate_samples, build_buckets
from app.evaluation.alignment_metrics import calculate_alignment_metrics
from app.evaluation.artifacts import EvaluationArtifactStore
from app.evaluation.corpus import BenchmarkReference, ResolvedBenchmarkSample, resolve_samples
from app.evaluation.diarization_metrics import calculate_diarization_metrics
from app.evaluation.environment import EnvironmentSnapshot, capture_environment
from app.evaluation.manifest import CorpusSplit, load_corpus_manifest
from app.evaluation.metrics import calculate_boundary_quality_metrics, calculate_error_rates
from app.evaluation.repair_attribution import build_repair_evaluation
from app.evaluation.results import QualityRunReport, SampleEvaluationResult
from app.evaluation.silence_metrics import calculate_silence_metrics
from app.evaluation.validation import validate_corpus_manifest
from app.storage.manifest import now_utc_iso, read_json


class TranscriberFactory(Protocol):
    def __call__(
        self,
        config: AppConfig,
        logger: logging.Logger,
        **kwargs: Any,
    ) -> Any: ...


@dataclass(frozen=True, slots=True)
class QualityRunOptions:
    run_id: str
    output_dir: Path
    split: CorpusSplit | None = None
    profile: str | None = None
    ablation: str = "full"
    fail_fast: bool = False


class ResourceMonitor(AbstractContextManager["ResourceMonitor"]):
    """Best-effort process resource sampler with no effect on pipeline behavior."""

    def __init__(self, interval_seconds: float = 0.1) -> None:
        self.interval_seconds = max(0.05, interval_seconds)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process: Any | None = None
        self.peak_rss_bytes: int | None = None
        self.peak_cpu_percent: float | None = None
        self.peak_gpu_allocated_bytes: int | None = None

    def __enter__(self) -> ResourceMonitor:
        self._prime_process_cpu_sampler()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="quality-lab-resource-monitor",
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def _prime_process_cpu_sampler(self) -> None:
        try:
            import psutil  # type: ignore[import-untyped]

            self._process = psutil.Process()
            self._process.cpu_percent(interval=None)
        except Exception:
            self._process = None

    def _sample(self) -> None:
        try:
            if self._process is None:
                self._prime_process_cpu_sampler()
            process = self._process
            if process is not None:
                rss = int(process.memory_info().rss)
                cpu = float(process.cpu_percent(interval=None))
                self.peak_rss_bytes = (
                    rss if self.peak_rss_bytes is None else max(self.peak_rss_bytes, rss)
                )
                self.peak_cpu_percent = (
                    cpu
                    if self.peak_cpu_percent is None
                    else max(self.peak_cpu_percent, cpu)
                )
        except Exception:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                allocated = int(torch.cuda.max_memory_allocated())
                self.peak_gpu_allocated_bytes = (
                    allocated
                    if self.peak_gpu_allocated_bytes is None
                    else max(self.peak_gpu_allocated_bytes, allocated)
                )
        except Exception:
            pass

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_rss_bytes": self.peak_rss_bytes,
            "peak_cpu_percent": self.peak_cpu_percent,
            "peak_gpu_allocated_bytes": self.peak_gpu_allocated_bytes,
        }


class QualityLabRunner:
    """Evaluate the exact production LocalTranscriber against a versioned corpus."""

    def __init__(
        self,
        base_config: AppConfig,
        logger: logging.Logger,
        *,
        transcriber_factory: TranscriberFactory | None = None,
        environment: EnvironmentSnapshot | None = None,
    ) -> None:
        self.base_config = base_config
        self.logger = logger
        self.transcriber_factory = transcriber_factory or LocalTranscriber
        self.environment = environment or capture_environment()

    def run_manifest(
        self,
        manifest_path: Path | str,
        options: QualityRunOptions,
    ) -> QualityRunReport:
        path = Path(manifest_path).expanduser().resolve()
        manifest = load_corpus_manifest(path)
        validation = validate_corpus_manifest(manifest, path)
        validation.raise_for_errors()
        ablation = get_ablation(options.ablation)
        output_root = options.output_dir.expanduser().resolve() / options.run_id
        if output_root.exists() and any(output_root.iterdir()):
            raise FileExistsError(f"Quality run directory already exists and is not empty: {output_root}")
        store = EvaluationArtifactStore(output_root)
        store.write_json("environment.json", self.environment.to_dict())
        store.write_json("corpus_manifest.json", manifest.to_dict())

        sample_results: list[SampleEvaluationResult] = []
        for sample in resolve_samples(manifest, path):
            if options.split is not None and sample.definition.split != options.split:
                continue
            try:
                sample_results.append(self._run_sample(sample, store, options, ablation))
            except Exception as exc:
                self.logger.exception("Quality-lab sample failed: %s", sample.definition.sample_id)
                sample_results.append(
                    SampleEvaluationResult(
                        sample_id=sample.definition.sample_id,
                        status="failed",
                        split=sample.definition.split.value,
                        language=sample.definition.language,
                        difficulty=sample.definition.difficulty.value,
                        tags=sample.definition.tags,
                        duration_seconds=sample.definition.duration_seconds,
                        expected_speakers=sample.definition.expected_speakers,
                        contains_music=sample.definition.contains_music,
                        contains_code_switching=sample.definition.contains_code_switching,
                        profile=options.profile or self.base_config.profile,
                        model_size=None,
                        device=None,
                        compute_type=None,
                        segmentation_owner=None,
                        repair_used=False,
                        metrics={},
                        runtime={},
                        artifacts={},
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                if options.fail_fast:
                    raise

        if not sample_results:
            raise ValueError("No corpus samples matched the requested split.")
        aggregate = aggregate_samples(sample_results)
        buckets = build_buckets(sample_results)
        report = QualityRunReport(
            run_id=options.run_id,
            created_at_utc=now_utc_iso(),
            corpus_id=manifest.corpus_id,
            corpus_version=manifest.corpus_version,
            corpus_identity=manifest.identity,
            environment=self.environment.to_dict(),
            configuration={
                "profile": options.profile or self.base_config.profile,
                "ablation": ablation.name,
                "ablation_overrides": ablation.overrides,
                "evaluation_controls": {
                    "boundary_reconciliation_enabled": (
                        ablation.evaluation_controls.boundary_reconciliation_enabled
                    )
                },
                "split": None if options.split is None else options.split.value,
            },
            aggregate=aggregate,
            buckets=buckets,
            samples=tuple(sample_results),
            metadata={"validation_warnings": [item.message for item in validation.warnings]},
        )
        store.write_json("aggregate.json", aggregate)
        store.write_json("buckets.json", buckets)
        store.write_json("per_sample.json", {"samples": [item.to_dict() for item in sample_results]})
        store.write_json("run.json", report.to_dict())
        return report

    def _run_sample(
        self,
        sample: ResolvedBenchmarkSample,
        store: EvaluationArtifactStore,
        options: QualityRunOptions,
        ablation: AblationSpec,
    ) -> SampleEvaluationResult:
        sample_id = sample.definition.sample_id
        sample_root = store.sample_dir(sample_id)
        store.write_json(Path("samples") / sample_id / "sample.json", sample.definition.to_dict())
        store.write_json(Path("samples") / sample_id / "reference.json", sample.reference.to_dict())
        profile = options.profile or self.base_config.profile
        sample_config = replace(
            self.base_config,
            profile=profile,
            language=sample.definition.language,
            output_dir=sample_root / "pipeline_output",
            temp_dir=sample_root / "temp",
            log_dir=sample_root / "logs",
            resume=False,
        )
        sample_config = ablation.apply(sample_config)
        sample_config.validate()
        factory_signature = inspect.signature(self.transcriber_factory)
        supports_controls = (
            "evaluation_controls" in factory_signature.parameters
            or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in factory_signature.parameters.values()
            )
        )
        if supports_controls:
            transcriber = self.transcriber_factory(
                sample_config,
                self.logger,
                evaluation_controls=ablation.evaluation_controls,
            )
        else:
            transcriber = self.transcriber_factory(sample_config, self.logger)
        started = time.perf_counter()
        with ResourceMonitor() as resources:
            result, saved_files = transcriber.transcribe_file(sample.audio_path)
        elapsed = time.perf_counter() - started

        metrics = self._build_metrics(sample.reference, result, elapsed, resources)
        result_payload = result.to_dict()
        store.write_json(Path("samples") / sample_id / "result.json", result_payload)
        store.write_json(Path("samples") / sample_id / "metrics.json", metrics)
        runtime_payload = self._runtime_payload(result, elapsed, resources)
        store.write_json(Path("samples") / sample_id / "runtime.json", runtime_payload)

        settings = result.settings if isinstance(result.settings, dict) else {}
        artifacts: dict[str, str] = {}
        for key in ("execution_plan", "segmentation_report", "repair_report"):
            payload = settings.get(key)
            if isinstance(payload, dict):
                path = store.write_json(Path("samples") / sample_id / f"{key}.json", payload)
                artifacts[key] = str(path.relative_to(store.root).as_posix())
        manifest_path = settings.get("manifest_path")
        if isinstance(manifest_path, str) and Path(manifest_path).is_file():
            manifest_payload = read_json(Path(manifest_path))
            if isinstance(manifest_payload.get("execution_plan"), dict):
                path = store.write_json(
                    Path("samples") / sample_id / "execution_plan.json",
                    manifest_payload["execution_plan"],
                )
                artifacts["execution_plan"] = str(path.relative_to(store.root).as_posix())
        for kind, source in saved_files.items():
            source_path = Path(source)
            if source_path.is_file():
                destination = store.copy_file(
                    source_path,
                    Path("samples") / sample_id / "exports" / source_path.name,
                )
                artifacts[f"export_{kind}"] = str(destination.relative_to(store.root).as_posix())
        artifacts["result"] = f"samples/{sample_id}/result.json"
        artifacts["metrics"] = f"samples/{sample_id}/metrics.json"
        artifacts["runtime"] = f"samples/{sample_id}/runtime.json"

        segmentation = settings.get("segmentation_report", {})
        repair = settings.get("repair_report", {})
        return SampleEvaluationResult(
            sample_id=sample_id,
            status="completed",
            split=sample.definition.split.value,
            language=sample.definition.language,
            difficulty=sample.definition.difficulty.value,
            tags=sample.definition.tags,
            duration_seconds=sample.definition.duration_seconds,
            expected_speakers=sample.definition.expected_speakers,
            contains_music=sample.definition.contains_music,
            contains_code_switching=sample.definition.contains_code_switching,
            profile=result.profile_name,
            model_size=result.model_size,
            device=result.device,
            compute_type=result.compute_type,
            segmentation_owner=(
                str(segmentation.get("effective_owner")) if isinstance(segmentation, dict) and segmentation.get("effective_owner") else None
            ),
            repair_used=bool(isinstance(repair, dict) and int(repair.get("extra_decode_attempts", 0) or 0) > 0),
            metrics=metrics,
            runtime=runtime_payload,
            artifacts=artifacts,
            hypothesis_text=result.full_text(include_speakers=False),
        )

    @staticmethod
    def _runtime_payload(result: TranscriptResult, elapsed: float, resources: ResourceMonitor) -> dict[str, Any]:
        telemetry = result.pipeline_telemetry.to_dict() if result.pipeline_telemetry is not None else {}
        settings = result.settings if isinstance(result.settings, dict) else {}
        return {
            "processing_seconds": round(float(elapsed), 4),
            "audio_duration_seconds": float(result.total_duration),
            "rtf": (float(elapsed) / float(result.total_duration) if result.total_duration > 0 else 0.0),
            "pipeline_telemetry": telemetry,
            "pipeline_stage_metrics": dict(settings.get("pipeline_stage_metrics", {})),
            "pipeline_manifest_path": settings.get("pipeline_manifest_path"),
            "resources": resources.to_dict(),
        }

    def _build_metrics(
        self,
        reference: BenchmarkReference,
        result: TranscriptResult,
        elapsed: float,
        resources: ResourceMonitor,
    ) -> dict[str, Any]:
        hypothesis = result.full_text(include_speakers=False)
        text_metrics = calculate_error_rates(reference.text, hypothesis)
        boundary = calculate_boundary_quality_metrics(
            reference.segments,
            result.segments,
            audio_duration_seconds=result.total_duration,
        )
        silence = calculate_silence_metrics(result.segments, reference.silence_regions)
        reference_words = reference.words or tuple(word for segment in reference.segments for word in segment.words)
        hypothesis_words = tuple(word for segment in result.segments for word in segment.words)
        alignment = calculate_alignment_metrics(
            reference_words,
            hypothesis_words,
            reference_segments=reference.segments,
            hypothesis_segments=result.segments,
        )
        diarization = calculate_diarization_metrics(
            [item for item in reference.segments if item.speaker],
            [item for item in result.segments if item.speaker],
            audio_duration_seconds=result.total_duration,
        )
        settings = result.settings if isinstance(result.settings, dict) else {}
        repair = settings.get("repair_report", {})
        repair_metrics: dict[str, Any] = {
            "primary_candidates": int(repair.get("primary_candidates", 0) or 0),
            "extra_decode_attempts": int(repair.get("extra_decode_attempts", 0) or 0),
            "chunk_repairs": int(repair.get("chunk_repairs", 0) or 0),
            "slice_repairs": int(repair.get("slice_repairs", 0) or 0),
            "language_retries": int(repair.get("language_retries", 0) or 0),
            "confirmed_silence": int(repair.get("confirmed_silence", 0) or 0),
            "review_required": int(repair.get("review_required", 0) or 0),
            "budget_exhausted": int(repair.get("budget_exhausted", 0) or 0),
            "accepted_repairs": int(repair.get("accepted_repairs", 0) or 0),
            "rejected_repairs": int(repair.get("rejected_repairs", 0) or 0),
            "harmful_repairs": int(repair.get("harmful_repairs", 0) or 0),
            "policy_triggered_repairs": int(
                repair.get("policy_triggered_repairs", 0) or 0
            ),
            "policy_suppressed_repairs": int(
                repair.get("policy_suppressed_repairs", 0) or 0
            ),
            "natural_repetition_suppressed": int(
                repair.get("natural_repetition_suppressed", 0) or 0
            ),
            "shadow_disagreements": int(
                repair.get("shadow_disagreements", 0) or 0
            ),
            "equivalent_retry_candidates": int(
                repair.get("equivalent_retry_candidates", 0) or 0
            ),
            "no_op_retry_attempts": int(
                repair.get("no_op_retry_attempts", 0) or 0
            ),
            "material_retry_candidates": int(
                repair.get("material_retry_candidates", 0) or 0
            ),
            "expected_utility_blocks": int(
                repair.get("expected_utility_blocks", 0) or 0
            ),
        }
        if isinstance(repair, dict):
            repair_metrics["reference_attribution"] = build_repair_evaluation(
                reference,
                repair,
                audio_duration_seconds=result.total_duration,
            ).to_dict()
        return {
            "text": text_metrics.to_dict(),
            "boundary": boundary.to_dict(),
            "silence": silence.to_dict(),
            "alignment": alignment.to_dict(),
            "diarization": diarization.to_dict(),
            "repair": repair_metrics,
            "performance": {
                "processing_seconds": round(float(elapsed), 4),
                "audio_duration_seconds": float(result.total_duration),
                "rtf": float(elapsed) / float(result.total_duration) if result.total_duration > 0 else 0.0,
                **resources.to_dict(),
            },
        }
