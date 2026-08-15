from __future__ import annotations

import inspect
import logging
import random
import re
import threading
import time
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Protocol

from app.asr.model_manager import clear_all_model_residency
from app.core.config import AppConfig
from app.core.models import PipelineTelemetry, TranscriptResult, TranscriptSegment, TranscriptWord
from app.core.pipeline import LocalTranscriber
from app.evaluation.ablation import AblationSpec, get_ablation
from app.evaluation.aggregation import aggregate_samples, build_buckets
from app.evaluation.alignment_metrics import calculate_alignment_metrics
from app.evaluation.artifacts import ArtifactIntegrityRecord, EvaluationArtifactStore
from app.evaluation.challenge_metrics import (
    calculate_capitalization_metrics,
    calculate_interval_detection_metrics,
    calculate_number_metrics,
    calculate_punctuation_metrics,
    calculate_subtitle_diagnostics,
)
from app.evaluation.corpus import BenchmarkReference, ResolvedBenchmarkSample, resolve_samples
from app.evaluation.diarization_metrics import calculate_diarization_metrics
from app.evaluation.environment import EnvironmentSnapshot, capture_environment
from app.evaluation.identity import normalize_relative_path, semantic_identity, sha256_file
from app.evaluation.manifest import CorpusSplit, load_corpus_manifest
from app.evaluation.meeting_metrics import calculate_meeting_word_metrics
from app.evaluation.metrics import calculate_boundary_quality_metrics, calculate_error_rates
from app.evaluation.qualification import (
    MetricAvailabilityStatus,
    QualificationPolicy,
    build_metric_availability,
    execution_qualification_issues,
    load_qualification_policy,
    metric_acceptance_issues,
    metric_qualification_issues,
    qualify_corpus,
)
from app.evaluation.reference_trust import classify_reference_evidence
from app.evaluation.repair_attribution import build_repair_evaluation
from app.evaluation.results import QualityRunReport, SampleEvaluationResult
from app.evaluation.run_state import QualityRunStateStore, SampleRunStatus
from app.evaluation.silence_metrics import calculate_silence_metrics
from app.evaluation.validation import validate_corpus_manifest
from app.storage.manifest import now_utc_iso, read_json

_QUALITY_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_run_id(run_id: str) -> str:
    if not _QUALITY_RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            "Quality run_id must be 1-128 characters and contain only letters, "
            "digits, dots, underscores, and hyphens."
        )
    return run_id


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
    policy_path: Path | None = None
    policy: QualificationPolicy | None = None
    resume: bool = False
    release: bool = False
    stop_after_samples: int | None = None
    random_seed: int | None = 20_260_720
    repeat_index: int = 1
    repeat_count: int = 1
    performance_mode: str = "unspecified"
    hardware_label: str | None = None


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
            import psutil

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
                self.peak_rss_bytes = rss if self.peak_rss_bytes is None else max(self.peak_rss_bytes, rss)
                self.peak_cpu_percent = (
                    cpu if self.peak_cpu_percent is None else max(self.peak_cpu_percent, cpu)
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


@dataclass(frozen=True, slots=True)
class _StoredResources:
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.payload)


@dataclass(frozen=True, slots=True)
class _EvaluationInterval:
    start: float
    end: float
    text: str = "speech"


def _intervals_from_vad_evidence(payload: dict[str, Any]) -> tuple[_EvaluationInterval, ...]:
    values: list[_EvaluationInterval] = []
    for raw in payload.get("speech_intervals", []):
        if not isinstance(raw, dict):
            continue
        try:
            start = float(raw["start"])
            end = float(raw["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end > start >= 0.0:
            values.append(_EvaluationInterval(start, end))
    return tuple(values)


def _split_window_by_silence(
    start: float,
    end: float,
    raw_silences: Any,
) -> list[_EvaluationInterval]:
    silences: list[tuple[float, float]] = []
    if isinstance(raw_silences, list):
        for raw in raw_silences:
            if not isinstance(raw, dict):
                continue
            try:
                gap_start = max(start, float(raw["start"]))
                gap_end = min(end, float(raw["end"]))
            except (KeyError, TypeError, ValueError):
                continue
            if gap_end > gap_start:
                silences.append((gap_start, gap_end))
    cursor = start
    intervals: list[_EvaluationInterval] = []
    for gap_start, gap_end in sorted(silences):
        if gap_start > cursor:
            intervals.append(_EvaluationInterval(cursor, gap_start))
        cursor = max(cursor, gap_end)
    if end > cursor:
        intervals.append(_EvaluationInterval(cursor, end))
    return intervals


def _vad_evidence(result: TranscriptResult) -> dict[str, Any]:
    """Read the hashed external-VAD stage artifact without trusting exports."""

    settings = result.settings if isinstance(result.settings, dict) else {}
    raw_manifest_path = settings.get("pipeline_manifest_path")
    if not isinstance(raw_manifest_path, str) or not raw_manifest_path:
        return {
            "status": "unavailable",
            "source": None,
            "reason": "Pipeline manifest path is unavailable.",
            "speech_intervals": [],
        }
    manifest_path = Path(raw_manifest_path).expanduser().resolve()
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return {
            "status": "unavailable",
            "source": None,
            "reason": "Pipeline manifest is missing or not a regular file.",
            "speech_intervals": [],
        }
    try:
        manifest = read_json(manifest_path)
        segmentation = manifest.get("stages", {}).get("segmentation", {})
        descriptor = segmentation.get("artifacts", [])[0]
        relative = normalize_relative_path(str(descriptor["path"]))
        root = manifest_path.parent.resolve()
        artifact_path = (root / relative).resolve()
        artifact_path.relative_to(root)
        if not artifact_path.is_file() or artifact_path.is_symlink():
            raise ValueError("Segmentation artifact is missing or not a regular file.")
        if artifact_path.stat().st_size != int(descriptor["size_bytes"]):
            raise ValueError("Segmentation artifact byte size does not match its descriptor.")
        if sha256_file(artifact_path) != str(descriptor["sha256"]):
            raise ValueError("Segmentation artifact SHA-256 does not match its descriptor.")
        artifact = read_json(artifact_path)
        if artifact.get("stage_id") != "segmentation":
            raise ValueError("Stage artifact is not the segmentation artifact.")
        value = artifact.get("value", {})
        if not isinstance(value, dict):
            raise ValueError("Segmentation artifact value is not an object.")
        speech_plan = value.get("speech_window_plan", {})
        if not isinstance(speech_plan, dict):
            raise ValueError("Segmentation speech-window plan is not an object.")
        if value.get("effective_owner") != "external_vad" or not speech_plan.get("enabled"):
            return {
                "status": "not_applicable",
                "source": "segmentation_stage",
                "reason": "External VAD did not own segmentation for this sample.",
                "speech_intervals": [],
            }
        intervals: list[_EvaluationInterval] = []
        for window in speech_plan.get("windows", []):
            if not isinstance(window, dict):
                continue
            start = float(window.get("content_start", window.get("start", 0.0)))
            end = float(window.get("content_end", window.get("end", 0.0)))
            if end <= start or start < 0.0:
                continue
            intervals.extend(_split_window_by_silence(start, end, window.get("internal_silences")))
        return {
            "status": "measured",
            "source": "external_vad_speech_window_plan",
            "reason": None,
            "speech_window_plan_hash": value.get("speech_window_plan_hash"),
            "algorithm": speech_plan.get("algorithm"),
            "speech_intervals": [{"start": item.start, "end": item.end} for item in intervals],
        }
    except Exception as exc:
        return {
            "status": "failed",
            "source": "segmentation_stage",
            "reason": f"Could not verify VAD evidence: {type(exc).__name__}: {exc}",
            "speech_intervals": [],
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list | set | frozenset):
        return [_jsonable(item) for item in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _jsonable(value.to_dict())
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def _sample_strata(metadata: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    strata: dict[str, tuple[str, ...]] = {}
    for dimension in ("accent", "domain", "snr_bucket"):
        raw = metadata.get(dimension)
        values = raw if isinstance(raw, list | tuple | set) else [raw]
        normalized = tuple(sorted({str(item) for item in values if item is not None and str(item)}))
        if normalized:
            strata[dimension] = normalized
    overlap = metadata.get("overlap_ratio")
    if isinstance(overlap, int | float) and not isinstance(overlap, bool):
        strata["overlap"] = (str(float(overlap) > 0.0).lower(),)
    return strata


def _transcript_result_from_dict(payload: dict[str, Any]) -> TranscriptResult:
    segments: list[TranscriptSegment] = []
    for index, raw_segment in enumerate(payload.get("segments", []), start=1):
        if not isinstance(raw_segment, dict):
            continue
        words = [
            TranscriptWord(
                start=float(raw_word.get("start", 0.0)),
                end=float(raw_word.get("end", 0.0)),
                word=str(raw_word.get("word", "")),
                probability=(None if raw_word.get("probability") is None else float(raw_word["probability"])),
            )
            for raw_word in raw_segment.get("words", [])
            if isinstance(raw_word, dict)
        ]
        segments.append(
            TranscriptSegment(
                id=int(raw_segment.get("id", index)),
                start=float(raw_segment.get("start", 0.0)),
                end=float(raw_segment.get("end", 0.0)),
                text=str(raw_segment.get("text", "")),
                speaker=(None if raw_segment.get("speaker") is None else str(raw_segment["speaker"])),
                avg_logprob=(
                    None if raw_segment.get("avg_logprob") is None else float(raw_segment["avg_logprob"])
                ),
                no_speech_prob=(
                    None
                    if raw_segment.get("no_speech_prob") is None
                    else float(raw_segment["no_speech_prob"])
                ),
                compression_ratio=(
                    None
                    if raw_segment.get("compression_ratio") is None
                    else float(raw_segment["compression_ratio"])
                ),
                words=words,
                quality_flags=[str(item) for item in raw_segment.get("quality_flags", [])],
            )
        )
    telemetry_payload = payload.get("pipeline_telemetry")
    telemetry: PipelineTelemetry | None = None
    if isinstance(telemetry_payload, dict):
        allowed = {item.name for item in fields(PipelineTelemetry)}
        filtered = {key: value for key, value in telemetry_payload.items() if key in allowed}
        try:
            telemetry = PipelineTelemetry(**filtered)
        except (TypeError, ValueError):
            telemetry = None
    return TranscriptResult(
        input_file=str(payload.get("input_file", "")),
        source_stem=str(payload.get("source_stem", "")),
        total_duration=float(payload.get("total_duration", 0.0)),
        detected_language=str(payload.get("detected_language", "auto")),
        language_probability=(
            None if payload.get("language_probability") is None else float(payload["language_probability"])
        ),
        profile_name=str(payload.get("profile_name", "")),
        model_size=str(payload.get("model_size", "")),
        device=str(payload.get("device", "")),
        compute_type=str(payload.get("compute_type", "")),
        segments=segments,
        settings=dict(payload.get("settings", {})),
        created_at_utc=str(payload.get("created_at_utc", "")),
        prepared_audio_path=(
            None if payload.get("prepared_audio_path") is None else str(payload["prepared_audio_path"])
        ),
        browser_media_path=(
            None if payload.get("browser_media_path") is None else str(payload["browser_media_path"])
        ),
        summary=(dict(payload["summary"]) if isinstance(payload.get("summary"), dict) else None),
        pipeline_telemetry=telemetry,
        alignment_report=(
            dict(payload["alignment_report"]) if isinstance(payload.get("alignment_report"), dict) else None
        ),
        adaptive_strategy=(
            dict(payload["adaptive_strategy"]) if isinstance(payload.get("adaptive_strategy"), dict) else None
        ),
    )


class QualityLabRunner:
    """Evaluate the production transcriber with qualified, resumable evidence."""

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
        self.environment = environment or capture_environment(
            model_identifier=base_config.model_size,
        )

    def _policy(self, options: QualityRunOptions) -> QualificationPolicy:
        if options.policy is not None and options.policy_path is not None:
            raise ValueError("Provide either QualityRunOptions.policy or policy_path, not both.")
        if options.policy is not None:
            return options.policy
        if options.policy_path is not None:
            return load_qualification_policy(options.policy_path)
        return QualificationPolicy.exploratory()

    def _configuration_payload(
        self,
        options: QualityRunOptions,
        ablation: AblationSpec,
        policy: QualificationPolicy,
    ) -> dict[str, Any]:
        config = asdict(self.base_config)
        for path_field in ("output_dir", "temp_dir", "log_dir", "job_db_path"):
            config.pop(path_field, None)
        config.pop("resume", None)
        hf_token = config.pop("hf_token", None)
        config["hf_token_configured"] = bool(hf_token)
        initial_prompt = config.pop("initial_prompt", None)
        config["initial_prompt_sha256"] = (
            None if not initial_prompt else semantic_identity({"initial_prompt": str(initial_prompt)})
        )
        vocabulary_files = config.pop("vocabulary_files", []) or []
        config["vocabulary_file_sha256"] = [
            sha256_file(path) for value in vocabulary_files if (path := Path(value).expanduser()).is_file()
        ]
        correction_dictionary = config.pop("correction_dict", None)
        correction_path = None if correction_dictionary is None else Path(correction_dictionary).expanduser()
        config["correction_dictionary_sha256"] = (
            sha256_file(correction_path)
            if correction_path is not None and correction_path.is_file()
            else None
        )
        return _jsonable(
            {
                "transcriber": config,
                "profile": options.profile or self.base_config.profile,
                "ablation": ablation.name,
                "ablation_overrides": ablation.overrides,
                "evaluation_controls": {
                    "boundary_reconciliation_enabled": (
                        ablation.evaluation_controls.boundary_reconciliation_enabled
                    )
                },
                "split": None if options.split is None else options.split.value,
                "qualification_profile": policy.profile,
                "evaluation_run": {
                    "random_seed": options.random_seed,
                    "repeat_index": options.repeat_index,
                    "repeat_count": options.repeat_count,
                    "performance_mode": options.performance_mode,
                    "hardware_label": options.hardware_label,
                },
            }
        )

    @staticmethod
    def _prepare_reproducibility(options: QualityRunOptions) -> None:
        if options.repeat_count < 1:
            raise ValueError("repeat_count must be at least one.")
        if not 1 <= options.repeat_index <= options.repeat_count:
            raise ValueError("repeat_index must be within 1..repeat_count.")
        if options.performance_mode not in {"unspecified", "cold", "warm"}:
            raise ValueError("performance_mode must be unspecified, cold, or warm.")
        if options.random_seed is not None:
            random.seed(options.random_seed)
            try:
                import numpy as np

                np.random.seed(options.random_seed % (2**32))
            except Exception:
                pass
            try:
                import torch

                torch.manual_seed(options.random_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(options.random_seed)
            except Exception:
                pass
        if options.performance_mode == "cold":
            clear_all_model_residency()

    def _identities(
        self,
        sample: ResolvedBenchmarkSample,
        *,
        configuration_identity: str,
        policy: QualificationPolicy,
    ) -> tuple[str, str, str]:
        source_identity = self.environment.source_identity or self.environment.environment_fingerprint
        dependency_identity = self.environment.dependency_identity or semantic_identity(
            self.environment.packages
        )
        model_identity = self.environment.model_identity or semantic_identity(
            {
                "faster-whisper": self.environment.packages.get("faster-whisper"),
                "ctranslate2": self.environment.packages.get("ctranslate2"),
            }
        )
        actual_audio_sha = sha256_file(sample.audio_path)
        actual_reference_sha = sha256_file(sample.reference_path)
        transcription_identity = semantic_identity(
            {
                "sample_id": sample.definition.sample_id,
                "audio_sha256": actual_audio_sha,
                "language": sample.definition.language,
                "configuration_identity": configuration_identity,
                "source_identity": source_identity,
                "dependency_identity": dependency_identity,
                "model_identity": model_identity,
            }
        )
        evaluation_identity = semantic_identity(
            {
                "transcription_identity": transcription_identity,
                "reference_sha256": actual_reference_sha,
                "reference_schema_version": sample.reference.schema_version,
                "evaluation_policy_identity": policy.identity,
            }
        )
        return transcription_identity, evaluation_identity, actual_reference_sha

    def run_manifest(
        self,
        manifest_path: Path | str,
        options: QualityRunOptions,
    ) -> QualityRunReport:
        self._prepare_reproducibility(options)
        run_id = _validate_run_id(options.run_id)
        path = Path(manifest_path).expanduser().resolve()
        manifest = load_corpus_manifest(path)
        validation = validate_corpus_manifest(manifest, path)
        validation.raise_for_errors()
        policy = self._policy(options)
        if options.release and not policy.release:
            raise ValueError("Release mode requires a release qualification policy.")
        corpus_qualification = qualify_corpus(manifest, path, policy)
        if options.release and not corpus_qualification.release_eligible:
            raise ValueError(
                "Corpus does not satisfy the release policy:\n- " + "\n- ".join(corpus_qualification.issues)
            )
        if options.release and (
            self.environment.source_clean is not True
            or self.environment.git_dirty is not False
            or not self.environment.model_identity_complete
        ):
            raise ValueError(
                "Release mode requires clean Git source and an explicitly pinned model revision."
            )

        ablation = get_ablation(options.ablation)
        configuration = self._configuration_payload(options, ablation, policy)
        configuration_identity = semantic_identity(
            {
                key: value
                for key, value in configuration.items()
                if key not in {"split", "qualification_profile", "evaluation_run"}
            }
        )
        resolved = [
            sample
            for sample in resolve_samples(manifest, path)
            if options.split is None or sample.definition.split == options.split
        ]
        if not resolved:
            raise ValueError("No corpus samples matched the requested split.")
        identities = {
            sample.definition.sample_id: self._identities(
                sample,
                configuration_identity=configuration_identity,
                policy=policy,
            )
            for sample in resolved
        }

        output_base = options.output_dir.expanduser().resolve()
        output_root = (output_base / run_id).resolve()
        try:
            output_root.relative_to(output_base)
        except ValueError as exc:
            raise ValueError("Quality run directory escapes output_root.") from exc
        if output_root.exists() and any(output_root.iterdir()) and not options.resume:
            raise FileExistsError(f"Quality run directory already exists and is not empty: {output_root}")
        store = EvaluationArtifactStore(output_root)
        state_store = QualityRunStateStore(output_root)
        source_identity = self.environment.source_identity or self.environment.environment_fingerprint
        state_identities = {sample_id: (values[0], values[1]) for sample_id, values in identities.items()}
        if options.resume:
            if not state_store.exists():
                raise FileNotFoundError(f"Cannot resume; run_state.json is missing: {output_root}")
            state = state_store.load()
            if state.run_id != options.run_id:
                raise ValueError("Run-state run_id does not match the requested run_id.")
            state = state_store.prepare_resume(
                state,
                corpus_identity=manifest.identity,
                evaluation_policy_identity=policy.identity,
                source_identity=source_identity,
                configuration_identity=configuration_identity,
                samples=state_identities,
            )
        else:
            state = state_store.create(
                run_id=options.run_id,
                corpus_identity=manifest.identity,
                evaluation_policy_identity=policy.identity,
                source_identity=source_identity,
                configuration_identity=configuration_identity,
                samples=state_identities,
            )

        store.write_json("environment.json", self.environment.to_dict())
        store.write_json("corpus_manifest.json", manifest.to_dict())
        store.write_json("evaluation_policy.json", policy.to_dict())
        store.write_json("corpus_qualification.json", corpus_qualification.to_dict())
        store.write_json("corpus_revision.json", manifest.revision_record.to_dict())
        corpus_support_paths: list[str] = []
        for kind, value in (
            ("annotation_guide", manifest.annotation_guide_path),
            ("normalization_policy", manifest.normalization_policy_path),
            ("data_governance", manifest.data_governance_path),
        ):
            if not value:
                continue
            source = path.parent / normalize_relative_path(value)
            suffix = source.suffix if source.suffix else ".bin"
            relative = Path("corpus_support") / f"{kind}{suffix}"
            store.copy_file(source, relative)
            corpus_support_paths.append(relative.as_posix())

        sample_results: list[SampleEvaluationResult] = []
        processed_this_invocation = 0
        for sample in resolved:
            sample_id = sample.definition.sample_id
            transcription_identity, evaluation_identity, reference_sha = identities[sample_id]
            sample_state = state.samples[sample_id]
            reusable_result = self._try_resume_sample(
                sample,
                sample_state,
                state_store,
                store,
                transcription_identity=transcription_identity,
                evaluation_identity=evaluation_identity,
                reference_sha256=reference_sha,
            )
            if reusable_result is not None:
                sample_results.append(reusable_result[0])
                state = state_store.update_sample(
                    state,
                    sample_id,
                    status=SampleRunStatus.COMPLETED,
                    artifacts=reusable_result[1],
                    error=None,
                )
                processed_this_invocation += 1
                if (
                    options.stop_after_samples is not None
                    and processed_this_invocation >= options.stop_after_samples
                    and len(sample_results) < len(resolved)
                ):
                    raise InterruptedError(
                        "Quality run intentionally interrupted after the requested sample count."
                    )
                continue

            sample_dir = output_root / "samples" / sample_id
            if sample_state.attempts > 0 and sample_dir.exists():
                state_store.quarantine_paths(
                    sample_id,
                    [f"samples/{sample_id}"],
                    reason="Sample requires a new production transcription attempt.",
                )
            state = state_store.update_sample(
                state,
                sample_id,
                status=SampleRunStatus.RUNNING,
                error=None,
                increment_attempt=True,
            )
            try:
                result, records = self._run_sample(
                    sample,
                    store,
                    options,
                    ablation,
                    transcription_identity=transcription_identity,
                    evaluation_identity=evaluation_identity,
                    reference_sha256=reference_sha,
                )
                sample_results.append(result)
                state = state_store.update_sample(
                    state,
                    sample_id,
                    status=SampleRunStatus.COMPLETED,
                    artifacts=records,
                    error=None,
                )
            except Exception as exc:
                self.logger.exception("Quality-lab sample failed: %s", sample_id)
                error = f"{type(exc).__name__}: {exc}"
                state = state_store.update_sample(
                    state,
                    sample_id,
                    status=SampleRunStatus.FAILED,
                    error=error,
                )
                sample_results.append(
                    self._failed_result(
                        sample,
                        options,
                        error,
                        transcription_identity,
                        evaluation_identity,
                        reference_sha,
                    )
                )
                if options.fail_fast:
                    raise
            else:
                processed_this_invocation += 1
                if (
                    options.stop_after_samples is not None
                    and processed_this_invocation >= options.stop_after_samples
                    and len(sample_results) < len(resolved)
                ):
                    raise InterruptedError(
                        "Quality run intentionally interrupted after the requested sample count."
                    )

        aggregate = aggregate_samples(sample_results)
        envelopes = build_metric_availability(sample_results, policy)
        availability = {name: envelope.to_dict() for name, envelope in envelopes.items()}
        for name, envelope in envelopes.items():
            if name in aggregate or envelope.policy_decision.value == "required":
                aggregate[name] = (
                    envelope.value if envelope.status is MetricAvailabilityStatus.MEASURED else None
                )
        aggregate["metric_availability"] = availability
        buckets = build_buckets(sample_results)

        qualification_issues = list(corpus_qualification.issues)
        metric_issues = metric_qualification_issues(envelopes)
        acceptance_issues = metric_acceptance_issues(envelopes) if policy.schema_version >= 2 else ()
        execution_issues = execution_qualification_issues(
            sample_results,
            policy,
            configuration=configuration,
        )
        qualification_issues.extend(metric_issues)
        qualification_issues.extend(acceptance_issues)
        qualification_issues.extend(execution_issues)
        failed_count = int(aggregate.get("failed_sample_count", 0) or 0)
        if failed_count:
            qualification_issues.append(f"{failed_count} samples failed.")
        if policy.release and any(not item.plan_hash for item in sample_results):
            qualification_issues.append("Every release sample requires a persisted execution plan hash.")
        if self.environment.source_clean is not True or self.environment.git_dirty is not False:
            qualification_issues.append("Source is dirty or its clean state cannot be verified.")
        if not self.environment.model_identity_complete:
            qualification_issues.append("Model revision identity is not explicitly pinned.")
        absolute_quality_eligible = policy.release and not qualification_issues
        final_qualification = {
            **corpus_qualification.to_dict(),
            "corpus_qualified": corpus_qualification.release_eligible,
            "qualified": absolute_quality_eligible,
            "absolute_quality_eligible": absolute_quality_eligible,
            "release_eligible": absolute_quality_eligible if policy.schema_version < 2 else False,
            "issues": qualification_issues,
            "required_metrics_measured": not metric_issues,
            "absolute_quality_gates_passed": not acceptance_issues,
            "absolute_quality_issues": list(acceptance_issues),
            "release_decision_required": policy.schema_version >= 2,
            "release_decision_status": "not_required" if policy.schema_version < 2 else "pending",
            "runtime_prerequisites_satisfied": not execution_issues,
            "source_clean": self.environment.source_clean is True and self.environment.git_dirty is False,
            "model_identity_complete": self.environment.model_identity_complete,
        }
        store.write_json("aggregate.json", aggregate)
        store.write_json("buckets.json", buckets)
        store.write_json(
            "per_sample.json",
            {"samples": [item.to_dict() for item in sample_results]},
        )
        store.write_json("qualification.json", final_qualification)

        manifest_records: list[ArtifactIntegrityRecord] = []
        for sample_state in state.samples.values():
            manifest_records.extend(sample_state.artifacts)
        for relative in (
            "environment.json",
            "corpus_manifest.json",
            "evaluation_policy.json",
            "corpus_qualification.json",
            "corpus_revision.json",
            "qualification.json",
            "aggregate.json",
            "buckets.json",
            "per_sample.json",
            "run_state.json",
        ):
            manifest_records.append(store.record(relative, kind="run"))
        for relative in corpus_support_paths:
            manifest_records.append(store.record(relative, kind="corpus_support"))
        artifact_manifest = store.write_integrity_manifest(manifest_records)
        artifact_manifest_sha = sha256_file(artifact_manifest)
        dependency_identity = self.environment.dependency_identity or semantic_identity(
            self.environment.packages
        )
        model_identity = self.environment.model_identity or semantic_identity(
            {
                "faster-whisper": self.environment.packages.get("faster-whisper"),
                "ctranslate2": self.environment.packages.get("ctranslate2"),
            }
        )
        report = QualityRunReport(
            run_id=options.run_id,
            created_at_utc=now_utc_iso(),
            corpus_id=manifest.corpus_id,
            corpus_version=manifest.corpus_version,
            corpus_identity=manifest.identity,
            evaluation_policy_identity=policy.identity,
            source_identity=source_identity,
            dependency_identity=dependency_identity,
            model_identity=model_identity,
            environment=self.environment.to_dict(),
            configuration={**configuration, "configuration_identity": configuration_identity},
            aggregate=aggregate,
            metric_availability=availability,
            qualification=final_qualification,
            buckets=buckets,
            samples=tuple(sample_results),
            metadata={
                "validation_warnings": [item.message for item in validation.warnings],
                "resume_count": state.resume_count,
                "legacy_corpus": manifest.is_legacy,
            },
            artifact_manifest_sha256=artifact_manifest_sha,
            corpus_revision=manifest.corpus_revision,
            normalization_policy_digest=manifest.normalization_policy_digest,
            annotation_guide_digest=manifest.annotation_guide_digest,
            data_governance_digest=manifest.data_governance_digest,
            repeat_index=options.repeat_index,
            repeat_count=options.repeat_count,
            random_seed=options.random_seed,
            performance_mode=options.performance_mode,
            hardware_label=options.hardware_label,
        )
        store.write_json("run.json", report.to_dict())
        return report

    def _try_resume_sample(
        self,
        sample: ResolvedBenchmarkSample,
        sample_state: Any,
        state_store: QualityRunStateStore,
        store: EvaluationArtifactStore,
        *,
        transcription_identity: str,
        evaluation_identity: str,
        reference_sha256: str,
    ) -> tuple[SampleEvaluationResult, tuple[ArtifactIntegrityRecord, ...]] | None:
        records = sample_state.artifacts
        transcription_records = tuple(item for item in records if item.kind == "transcription")
        evaluation_records = tuple(item for item in records if item.kind != "transcription")
        failed_records = tuple(item for item in records if not store.verify(item))
        transcription_valid = bool(transcription_records) and all(
            store.verify(item) for item in transcription_records
        )
        all_valid = bool(records) and not failed_records
        if sample_state.status is SampleRunStatus.COMPLETED and all_valid:
            evaluation_path = store.root / "samples" / sample.definition.sample_id / "evaluation_result.json"
            payload = read_json(evaluation_path)
            loaded = SampleEvaluationResult.from_dict(payload)
            return (
                replace(
                    loaded,
                    reused=True,
                    transcription_identity=transcription_identity,
                    evaluation_identity=evaluation_identity,
                    reference_sha256=reference_sha256,
                    artifact_integrity=tuple(item.to_dict() for item in records),
                ),
                records,
            )
        evaluation_only_invalidation = (
            sample_state.status is SampleRunStatus.INVALIDATED
            and sample_state.error == "Evaluation identity changed."
        )
        corrupt_evaluation_only = (
            sample_state.status is SampleRunStatus.COMPLETED
            and bool(records)
            and transcription_valid
            and bool(failed_records)
            and all(item.kind != "transcription" for item in failed_records)
        )
        if transcription_valid and (evaluation_only_invalidation or corrupt_evaluation_only):
            state_store.quarantine_paths(
                sample.definition.sample_id,
                [item.path for item in evaluation_records],
                reason=(
                    "Evaluation identity changed."
                    if evaluation_only_invalidation
                    else "Evaluation artifact integrity verification failed."
                ),
            )
            return self._reevaluate_sample(
                sample,
                store,
                transcription_records=transcription_records,
                transcription_identity=transcription_identity,
                evaluation_identity=evaluation_identity,
                reference_sha256=reference_sha256,
            )
        return None

    def _reevaluate_sample(
        self,
        sample: ResolvedBenchmarkSample,
        store: EvaluationArtifactStore,
        *,
        transcription_records: tuple[ArtifactIntegrityRecord, ...],
        transcription_identity: str,
        evaluation_identity: str,
        reference_sha256: str,
    ) -> tuple[SampleEvaluationResult, tuple[ArtifactIntegrityRecord, ...]]:
        sample_id = sample.definition.sample_id
        result_payload = store.read_json(Path("samples") / sample_id / "result.json")
        runtime_payload = store.read_json(Path("samples") / sample_id / "runtime.json")
        result = _transcript_result_from_dict(result_payload)
        elapsed = float(runtime_payload.get("processing_seconds", 0.0) or 0.0)
        resources = _StoredResources(dict(runtime_payload.get("resources", {})))
        vad_evidence = dict(runtime_payload.get("vad_evidence", {}))
        metrics = self._build_metrics(
            sample.reference,
            result,
            elapsed,
            resources,
            vad_evidence=vad_evidence,
        )
        store.write_json(Path("samples") / sample_id / "sample.json", sample.definition.to_dict())
        store.write_json(Path("samples") / sample_id / "reference.json", sample.reference.to_dict())
        store.write_json(Path("samples") / sample_id / "metrics.json", metrics)
        artifacts = {
            "result": f"samples/{sample_id}/result.json",
            "metrics": f"samples/{sample_id}/metrics.json",
            "runtime": f"samples/{sample_id}/runtime.json",
        }
        evaluated = self._completed_result(
            sample,
            result,
            metrics,
            runtime_payload,
            artifacts,
            transcription_identity=transcription_identity,
            evaluation_identity=evaluation_identity,
            reference_sha256=reference_sha256,
            reused=True,
        )
        evaluation_result_path = Path("samples") / sample_id / "evaluation_result.json"
        store.write_json(evaluation_result_path, evaluated.to_dict())
        evaluation_paths = (
            Path("samples") / sample_id / "sample.json",
            Path("samples") / sample_id / "reference.json",
            Path("samples") / sample_id / "metrics.json",
            evaluation_result_path,
        )
        evaluation_records = tuple(store.record(path, kind="evaluation") for path in evaluation_paths)
        records = transcription_records + evaluation_records
        return replace(
            evaluated,
            artifact_integrity=tuple(item.to_dict() for item in records),
        ), records

    def _run_sample(
        self,
        sample: ResolvedBenchmarkSample,
        store: EvaluationArtifactStore,
        options: QualityRunOptions,
        ablation: AblationSpec,
        *,
        transcription_identity: str,
        evaluation_identity: str,
        reference_sha256: str,
    ) -> tuple[SampleEvaluationResult, tuple[ArtifactIntegrityRecord, ...]]:
        sample_id = sample.definition.sample_id
        sample_root = store.sample_dir(sample_id)
        sample_path = Path("samples") / sample_id / "sample.json"
        reference_path = Path("samples") / sample_id / "reference.json"
        store.write_json(sample_path, sample.definition.to_dict())
        store.write_json(reference_path, sample.reference.to_dict())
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
        supports_controls = "evaluation_controls" in factory_signature.parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in factory_signature.parameters.values()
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

        vad_evidence = _vad_evidence(result)
        metrics = self._build_metrics(
            sample.reference,
            result,
            elapsed,
            resources,
            vad_evidence=vad_evidence,
        )
        result_path = Path("samples") / sample_id / "result.json"
        metrics_path = Path("samples") / sample_id / "metrics.json"
        runtime_path = Path("samples") / sample_id / "runtime.json"
        store.write_json(result_path, result.to_dict())
        store.write_json(metrics_path, metrics)
        runtime_payload = self._runtime_payload(
            result,
            elapsed,
            resources,
            vad_evidence=vad_evidence,
        )
        store.write_json(runtime_path, runtime_payload)

        settings = result.settings if isinstance(result.settings, dict) else {}
        artifacts: dict[str, str] = {}
        transcription_paths: list[Path] = [result_path, runtime_path]
        for key in ("execution_plan", "segmentation_report", "repair_report"):
            payload = settings.get(key)
            if isinstance(payload, dict):
                relative = Path("samples") / sample_id / f"{key}.json"
                destination = store.write_json(relative, payload)
                artifacts[key] = destination.relative_to(store.root).as_posix()
                transcription_paths.append(relative)
        manifest_path = settings.get("manifest_path")
        if isinstance(manifest_path, str) and Path(manifest_path).is_file():
            manifest_payload = read_json(Path(manifest_path))
            if isinstance(manifest_payload.get("execution_plan"), dict):
                relative = Path("samples") / sample_id / "execution_plan.json"
                destination = store.write_json(relative, manifest_payload["execution_plan"])
                artifacts["execution_plan"] = destination.relative_to(store.root).as_posix()
                transcription_paths.append(relative)
        for kind, source in saved_files.items():
            source_path = Path(source)
            if source_path.is_file():
                relative = Path("samples") / sample_id / "exports" / source_path.name
                destination = store.copy_file(source_path, relative)
                artifacts[f"export_{kind}"] = destination.relative_to(store.root).as_posix()
                transcription_paths.append(relative)
        artifacts["result"] = result_path.as_posix()
        artifacts["metrics"] = metrics_path.as_posix()
        artifacts["runtime"] = runtime_path.as_posix()

        evaluated = self._completed_result(
            sample,
            result,
            metrics,
            runtime_payload,
            artifacts,
            transcription_identity=transcription_identity,
            evaluation_identity=evaluation_identity,
            reference_sha256=reference_sha256,
            reused=False,
        )
        evaluation_result_path = Path("samples") / sample_id / "evaluation_result.json"
        store.write_json(evaluation_result_path, evaluated.to_dict())
        transcription_records = tuple(
            store.record(path, kind="transcription")
            for path in sorted(set(transcription_paths), key=lambda item: item.as_posix())
        )
        evaluation_records = tuple(
            store.record(path, kind="evaluation")
            for path in (sample_path, reference_path, metrics_path, evaluation_result_path)
        )
        records = transcription_records + evaluation_records
        return replace(
            evaluated,
            artifact_integrity=tuple(item.to_dict() for item in records),
        ), records

    def _completed_result(
        self,
        sample: ResolvedBenchmarkSample,
        result: TranscriptResult,
        metrics: dict[str, Any],
        runtime_payload: dict[str, Any],
        artifacts: dict[str, str],
        *,
        transcription_identity: str,
        evaluation_identity: str,
        reference_sha256: str,
        reused: bool,
    ) -> SampleEvaluationResult:
        settings = result.settings if isinstance(result.settings, dict) else {}
        segmentation = settings.get("segmentation_report", {})
        repair = settings.get("repair_report", {})
        execution_plan = settings.get("execution_plan", {})
        return SampleEvaluationResult(
            sample_id=sample.definition.sample_id,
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
                str(segmentation.get("effective_owner"))
                if isinstance(segmentation, dict) and segmentation.get("effective_owner")
                else None
            ),
            repair_used=bool(
                isinstance(repair, dict) and int(repair.get("extra_decode_attempts", 0) or 0) > 0
            ),
            metrics=metrics,
            runtime=runtime_payload,
            artifacts=artifacts,
            hypothesis_text=result.full_text(include_speakers=False),
            transcription_identity=transcription_identity,
            evaluation_identity=evaluation_identity,
            reference_sha256=reference_sha256,
            source_group_id=sample.definition.source_group_id,
            plan_hash=(
                str(execution_plan.get("plan_hash"))
                if isinstance(execution_plan, dict) and execution_plan.get("plan_hash")
                else None
            ),
            reused=reused,
            strata=_sample_strata(sample.definition.metadata),
        )

    def _failed_result(
        self,
        sample: ResolvedBenchmarkSample,
        options: QualityRunOptions,
        error: str,
        transcription_identity: str,
        evaluation_identity: str,
        reference_sha256: str,
    ) -> SampleEvaluationResult:
        return SampleEvaluationResult(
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
            error=error,
            transcription_identity=transcription_identity,
            evaluation_identity=evaluation_identity,
            reference_sha256=reference_sha256,
            source_group_id=sample.definition.source_group_id,
            strata=_sample_strata(sample.definition.metadata),
        )

    @staticmethod
    def _runtime_payload(
        result: TranscriptResult,
        elapsed: float,
        resources: ResourceMonitor,
        *,
        vad_evidence: dict[str, Any],
    ) -> dict[str, Any]:
        telemetry = result.pipeline_telemetry.to_dict() if result.pipeline_telemetry is not None else {}
        settings = result.settings if isinstance(result.settings, dict) else {}
        pipeline_stage_metrics = dict(settings.get("pipeline_stage_metrics", {}))
        phase_durations: dict[str, float] = {}
        for name, value in pipeline_stage_metrics.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, int | float) and str(name).endswith(("_seconds", "_duration")):
                phase_durations[str(name)] = max(0.0, float(value))
                continue
            if isinstance(value, dict):
                for key in ("duration_seconds", "wall_seconds", "elapsed_seconds", "seconds"):
                    candidate = value.get(key)
                    if isinstance(candidate, int | float) and not isinstance(candidate, bool):
                        phase_durations[str(name)] = max(0.0, float(candidate))
                        break
        return {
            "processing_seconds": round(float(elapsed), 4),
            "audio_duration_seconds": float(result.total_duration),
            "rtf": (float(elapsed) / float(result.total_duration) if result.total_duration > 0 else None),
            "pipeline_telemetry": telemetry,
            "pipeline_stage_metrics": pipeline_stage_metrics,
            "phase_durations_seconds": phase_durations,
            "pipeline_manifest_path": settings.get("pipeline_manifest_path"),
            "vad_evidence": vad_evidence,
            "resources": resources.to_dict(),
        }

    def _build_metrics(
        self,
        reference: BenchmarkReference,
        result: TranscriptResult,
        elapsed: float,
        resources: Any,
        *,
        vad_evidence: dict[str, Any],
    ) -> dict[str, Any]:
        hypothesis = result.full_text(include_speakers=False)
        text_metrics = calculate_error_rates(reference.text, hypothesis)
        boundary = calculate_boundary_quality_metrics(
            reference.segments,
            result.segments,
            audio_duration_seconds=result.total_duration,
        )
        reference_trust = classify_reference_evidence(reference)
        silence = calculate_silence_metrics(
            result.segments,
            reference_trust.release_silence_regions,
        )
        diagnostic_silence = calculate_silence_metrics(
            result.segments,
            reference_trust.diagnostic_silence_regions,
        )
        reference_words = reference.all_words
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
            collar_seconds=0.0,
            score_overlap=True,
        )
        meeting = calculate_meeting_word_metrics(
            [item for item in reference.segments if item.speaker],
            [item for item in result.segments if item.speaker],
            session_id="sample",
            collar_seconds=0.0,
        )
        vad_intervals = _intervals_from_vad_evidence(vad_evidence)
        vad = calculate_interval_detection_metrics(
            reference.segments,
            vad_intervals,
            duration_seconds=result.total_duration,
        )
        vad_payload = {
            **vad.to_dict(),
            "status": str(vad_evidence.get("status", "unavailable")),
            "source": vad_evidence.get("source"),
            "reason": vad_evidence.get("reason"),
            "speech_window_plan_hash": vad_evidence.get("speech_window_plan_hash"),
            "algorithm": vad_evidence.get("algorithm"),
        }
        subtitles = calculate_subtitle_diagnostics(result.segments)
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
            "policy_triggered_repairs": int(repair.get("policy_triggered_repairs", 0) or 0),
            "policy_suppressed_repairs": int(repair.get("policy_suppressed_repairs", 0) or 0),
            "natural_repetition_suppressed": int(repair.get("natural_repetition_suppressed", 0) or 0),
            "shadow_disagreements": int(repair.get("shadow_disagreements", 0) or 0),
            "equivalent_retry_candidates": int(repair.get("equivalent_retry_candidates", 0) or 0),
            "no_op_retry_attempts": int(repair.get("no_op_retry_attempts", 0) or 0),
            "material_retry_candidates": int(repair.get("material_retry_candidates", 0) or 0),
            "expected_utility_blocks": int(repair.get("expected_utility_blocks", 0) or 0),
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
            "silence": silence.to_dict()
            | {
                "release_evidence": bool(reference_trust.release_silence_regions),
                "release_reason": reference_trust.silence_release_reason,
            },
            "silence_diagnostics": diagnostic_silence.to_dict()
            | {"release_gate": False},
            "alignment": alignment.to_dict(),
            "diarization": diarization.to_dict(),
            "meeting": meeting.to_dict(),
            "challenge": {
                "vad": vad_payload,
                "numbers": calculate_number_metrics(reference.text, hypothesis).to_dict(),
                "punctuation": calculate_punctuation_metrics(reference.text, hypothesis).to_dict(),
                "capitalization": calculate_capitalization_metrics(
                    reference.text,
                    hypothesis,
                ).to_dict(),
                "subtitles": subtitles.to_dict(),
            },
            "repair": repair_metrics,
            "performance": {
                "processing_seconds": round(float(elapsed), 4),
                "audio_duration_seconds": float(result.total_duration),
                "rtf": (float(elapsed) / float(result.total_duration) if result.total_duration > 0 else None),
                **resources.to_dict(),
            },
        }


__all__ = ["QualityLabRunner", "QualityRunOptions", "ResourceMonitor"]
