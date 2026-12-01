from __future__ import annotations

import inspect
import time
import uuid
from pathlib import Path
from typing import Any

from app.core.hallucination_guard import calibrate_cpu_hallucination_flags
from app.core.models import (
    PipelineStageTimings,
    PipelineTelemetry,
    TranscriptResult,
    TranscriptSegment,
)
from app.export.exporters import export_all
from app.media.decoder import (
    human_duration,
)
from app.media.file_utils import build_output_paths, ensure_directory, sanitize_filename
from app.media.preprocessor import is_canonical_pcm16_wav
from app.media.probe import check_ffmpeg, get_media_duration_seconds
from app.pipeline import PipelineContext, PipelineExecutor
from app.pipeline.fingerprints import hash_file, hash_value, package_versions
from app.pipeline.lifecycle import PipelineRunLifecycle
from app.pipeline.recovery import (
    RecoveryExpectations,
    RecoveryRejectedError,
    RecoveryReport,
    import_recovery_prefix,
)
from app.pipeline.serialization import (
    audio_chunk_from_payload,
    audio_preparation_from_payload,
    audio_quality_from_payload,
    clone_segments,
    segment_from_dict,
    segmentation_report_from_payload,
    segments_to_payload,
    speech_window_plan_from_payload,
)
from app.pipeline.stages import (
    AlignmentExecutor,
    AlignmentInput,
    AlignmentStage,
    AssemblyInput,
    DiarizationExecutor,
    DiarizationInput,
    DiarizationStage,
    ExportArtifact,
    ExportInput,
    ExportStage,
    PlanningArtifact,
    PlanningInput,
    PlanningStage,
    PostprocessingInput,
    PreparationInput,
    PreparationStage,
    PreparedAudioArtifact,
    ProbeInput,
    ProbeStage,
    SegmentationExecutor,
    SegmentationInput,
    SegmentationStage,
    TranscriptAssemblyStage,
    TranscriptionRepairExecutor,
    TranscriptionRepairInput,
    TranscriptionRepairStage,
    TranscriptPostprocessingStage,
)
from app.planning import execution_plan_to_dict
from app.planning.hashing import fingerprint_file
from app.postprocess.quality_checker import result_quality_summary
from app.postprocess.summarizer import build_summary
from app.repair.events import write_repair_events_jsonl
from app.segmentation import SegmentationOwner
from app.storage.checkpoints import checkpoint_path, load_checkpoint
from app.storage.manifest import ManifestStore, now_utc_iso, write_json

_APP_ROOT = Path(__file__).resolve().parents[1]


def _source_path(*parts: str) -> Path:
    """Resolve a source file used in a deterministic implementation fingerprint."""

    path = _APP_ROOT.joinpath(*parts)
    if not path.is_file():
        relative = path.relative_to(_APP_ROOT)
        raise FileNotFoundError(f"Pipeline implementation source is missing: app/{relative.as_posix()}")
    return path


class TypedPipelineRunner:
    """Typed orchestration facade around the established domain components.

    The legacy LocalTranscriber remains the public API and owns configured domain
    services. This runner owns stage ordering, cache boundaries, lineage and
    crash-safe stage publication.
    """

    def __init__(self, transcriber: Any) -> None:
        self.transcriber = transcriber

    def run(self, input_file: Path) -> tuple[TranscriptResult, dict[str, Path]]:
        with PipelineRunLifecycle(self.transcriber) as lifecycle:
            return self._run(input_file, lifecycle)

    def _run(
        self, input_file: Path, lifecycle: PipelineRunLifecycle,
    ) -> tuple[TranscriptResult, dict[str, Path]]:
        transcriber = self.transcriber
        pipeline_started = time.perf_counter()
        stage_timings = PipelineStageTimings()
        transcriber._emit_event("preparing", "Checking FFmpeg and preparing transcription workspace.")
        check_ffmpeg()

        paths = build_output_paths(transcriber.config.output_dir, input_file)
        temp_root = ensure_directory(transcriber.config.temp_dir / sanitize_filename(input_file.stem))
        lifecycle.temporary_directory = temp_root
        input_fingerprint = fingerprint_file(input_file)
        execution_id = transcriber.execution_id or f"local-{uuid.uuid4().hex}"
        pipeline_context = PipelineContext(
            execution_id=execution_id,
            job_id=transcriber.job_id,
            run_id=transcriber.execution_id,
            input_path=input_file,
            output_directory=paths.base_dir,
            logger=transcriber.logger,
            cancellation_check=transcriber.cancellation_check,
            ownership_check=transcriber.ownership_check,
            event_callback=transcriber.event_callback,
            stage_callback=transcriber.stage_callback,
        )
        pipeline_executor = PipelineExecutor(
            context=pipeline_context,
            manifest_path=paths.base_dir / "pipeline_manifest.json",
            artifacts_directory=paths.base_dir / "pipeline_artifacts",
            input_fingerprint=input_fingerprint,
        )

        lifecycle.executor = pipeline_executor

        probe_execution = pipeline_executor.run(
            ProbeStage(),
            ProbeInput(
                input_path=input_file,
                input_fingerprint=input_fingerprint,
                output_directory=paths.base_dir,
            ),
        )
        probe_artifact = probe_execution.value
        original_duration = probe_artifact.duration_seconds
        media_kind = probe_artifact.media_kind
        audio_quality = audio_quality_from_payload(probe_artifact.audio_quality)
        stage_timings.probe_seconds = probe_execution.wall_seconds

        def resolve_plan() -> PlanningArtifact:
            transcriber._resolve_execution_plan(input_file=input_file, audio_quality=audio_quality)
            transcriber._ensure_plan_ready()
            assert transcriber.execution_plan is not None
            plan_payload = execution_plan_to_dict(transcriber.execution_plan)
            return PlanningArtifact(
                plan_payload=plan_payload,
                plan_hash=transcriber.execution_plan.plan_hash,
                plan_version=transcriber.execution_plan.plan_version,
                planner_version=transcriber.execution_plan.planner_version,
                selected_profile=transcriber.execution_plan.model.selected_profile,
            )

        planning_identity = hash_value(
            {
                "resolver": inspect.getsource(type(transcriber)._resolve_execution_plan),
                "planner": hash_file(_source_path("planning", "planner.py")),
            }
        )
        pipeline_executor.run(
            PlanningStage(resolve_plan),
            PlanningInput(
                input_fingerprint=input_fingerprint,
                audio_quality=probe_artifact.audio_quality,
                requested_profile=transcriber.requested_profile,
                implementation_identity=planning_identity,
            ),
        )
        transcriber._ensure_plan_ready()
        assert transcriber.execution_plan is not None
        assert transcriber.runtime is not None
        pipeline_context = pipeline_context.with_plan(transcriber.execution_plan)
        pipeline_executor.replace_context(pipeline_context)

        def prepare_audio() -> PreparedAudioArtifact:
            transcriber._emit_event("audio", "Preparing smart audio source and browser preview if needed.")
            preparation = transcriber.execution_plan.preparation
            contract = transcriber.execution_plan.resource_contract
            technical_decode = bool(contract is not None and contract.enforced) and not is_canonical_pcm16_wav(
                input_file, sample_rate=preparation.target_sample_rate,
            )
            if preparation.smart_audio_prep or technical_decode:
                # Multiple intermediate PCM files and filters can coexist.
                # Native filter/model peaks are estimates; admission is not an RSS cap.
                sample_count = int(original_duration * preparation.target_sample_rate) + 1
                transcriber._assess_resources(
                    "preparation",
                    incremental_ram_bytes=128 * 1024**2 + (
                        sample_count * 24 if preparation.neural_noise_reduction else 0
                    ),
                    additional_disk_bytes=sample_count * 12 + 128 * 1024**2,
                    directory=paths.base_dir,
                )
            prepared_path, report = transcriber._prepare_audio(input_file, paths, audio_quality)
            prepared_duration = get_media_duration_seconds(prepared_path)
            prepared_fingerprint = fingerprint_file(prepared_path)
            return PreparedAudioArtifact(
                source_path=str(input_file),
                path=str(prepared_path),
                sha256=prepared_fingerprint,
                duration_seconds=prepared_duration,
                sample_rate=transcriber.execution_plan.preparation.target_sample_rate,
                channels=(None if report is None else report.channels),
                report=None if report is None else report.to_dict(),
            )

        preparation_identity = hash_value(
            {
                "helper": inspect.getsource(type(transcriber)._prepare_audio),
                "preprocessor": hash_file(_source_path("media", "preprocessor.py")),
                "forensics": hash_file(_source_path("audio", "forensics.py")),
                "neural_backend": hash_file(_source_path("audio", "backends", "deepfilter_backend.py")),
            }
        )
        preparation_execution = pipeline_executor.run(
            PreparationStage(prepare_audio),
            PreparationInput(
                input_path=input_file,
                input_fingerprint=input_fingerprint,
                preparation_plan={
                    **execution_plan_to_dict(transcriber.execution_plan)["preparation"],
                    "require_pcm16": bool(
                        transcriber.execution_plan.resource_contract is not None
                        and transcriber.execution_plan.resource_contract.enforced
                    ),
                },
                implementation_identity=preparation_identity,
            ),
        )
        prepared_artifact = preparation_execution.value
        source_audio = prepared_artifact.resolved_path
        audio_preparation = audio_preparation_from_payload(prepared_artifact.report)
        transcription_duration = prepared_artifact.duration_seconds
        prepared_audio_fingerprint = prepared_artifact.sha256
        model_identity = transcriber.execution_plan.model.identity
        stage_timings.audio_prep_seconds = preparation_execution.wall_seconds
        if (
            audio_preparation is not None
            and audio_preparation.forensics_fallback_used
            and audio_preparation.forensics_backend_used
        ):
            transcriber._record_deviation(
                stage="audio_preparation",
                reason=audio_preparation.forensics_decision_reason or "Audio preparation fallback was used.",
                original_value=transcriber.execution_plan.preparation.forensics_backend,
                effective_value=audio_preparation.forensics_backend_used,
            )

        segmentation_executor = SegmentationExecutor(transcriber)
        segmentation_identity = hash_value(
            {
                "executor": inspect.getsource(SegmentationExecutor.run),
                "chunker": hash_file(_source_path("media", "chunker.py")),
                "vad": hash_file(_source_path("vad", "speech_windows.py")),
                "streaming_vad": hash_file(_source_path("vad", "streaming.py")),
                "audio_source": hash_file(_source_path("media", "audio_source.py")),
                "ownership": hash_file(_source_path("segmentation", "ownership.py")),
            }
        )
        segmentation_execution = pipeline_executor.run(
            SegmentationStage(
                lambda: segmentation_executor.run(
                    source_audio=source_audio,
                    transcription_duration=transcription_duration,
                )
            ),
            SegmentationInput(
                prepared_audio_fingerprint=prepared_audio_fingerprint,
                duration_seconds=transcription_duration,
                segmentation_plan={
                    **execution_plan_to_dict(transcriber.execution_plan)["segmentation"],
                    "cpu_fast_path": execution_plan_to_dict(transcriber.execution_plan).get(
                        "cpu_fast_path"
                    ),
                    "resource_contract": execution_plan_to_dict(
                        transcriber.execution_plan
                    ).get("resource_contract"),
                },
                selected_profile=transcriber.execution_plan.model.selected_profile,
                implementation_identity=segmentation_identity,
            ),
        )
        segmentation_artifact = segmentation_execution.value
        speech_plan = speech_window_plan_from_payload(segmentation_artifact.speech_window_plan)
        chunk_plan = [audio_chunk_from_payload(item) for item in segmentation_artifact.chunks]
        segmentation_report = segmentation_report_from_payload(segmentation_artifact.report)
        effective_owner = SegmentationOwner(segmentation_artifact.effective_owner)
        speech_window_plan_hash = segmentation_artifact.speech_window_plan_hash
        chunk_plan_hash = segmentation_artifact.chunk_plan_hash
        if not segmentation_execution.reused:
            stage_timings.vad_seconds = float(segmentation_artifact.timings.get("vad_seconds", 0.0))
            stage_timings.chunking_seconds = float(segmentation_artifact.timings.get("chunking_seconds", 0.0))
        elif segmentation_artifact.fallback_used:
            transcriber._record_deviation(
                stage="segmentation",
                reason=segmentation_artifact.fallback_reason or "external_vad_failed",
                original_value=segmentation_artifact.planned_owner,
                effective_value=segmentation_artifact.effective_owner,
            )

        safe_input_display = input_file.name if transcriber.config.privacy_mode else str(input_file)
        transcriber.logger.info("Input: %s", safe_input_display)
        transcriber.logger.info(
            "Kind=%s duration=%s transcription_duration=%s chunks=%d output=%s",
            media_kind,
            human_duration(original_duration),
            human_duration(transcription_duration),
            len(chunk_plan),
            paths.base_dir,
        )

        if transcriber.repair_coordinator is None:
            raise RuntimeError("Repair coordinator was not initialized with the execution plan.")
        repair_coordinator = transcriber.repair_coordinator

        store = ManifestStore(paths.manifest_path)
        all_segments: list[TranscriptSegment] = []
        first_language: str | None = None
        first_language_probability: float | None = None
        speech_windows_total = 0
        speech_duration_total = 0.0
        start_idx = 0
        asr_inference_seconds_total = 0.0
        chunk_telemetry: list[dict[str, Any]] = []

        resume_manifest: dict[str, Any] | None = None
        resume_repair_state: dict[str, Any] | None = None
        recovery_lineage: list[str] = []

        def create_manifest(
            *,
            resume_from_run_id: str | None = None,
            lineage: list[str] | None = None,
            fresh_start_reason: str | None = None,
            chunk_overrides: dict[int, dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            transcriber._check_active("before_manifest_create")
            chunk_entries = [
                {
                    "index": c.index,
                    "start": c.start,
                    "duration": c.duration,
                    "drop_overlap_before": c.drop_overlap_before,
                    "source": c.source.value,
                    "speech_window_index": c.speech_window_index,
                    "timeline_start": c.timeline_start,
                    "timeline_end": c.timeline_end,
                    "content_start": c.content_start,
                    "content_end": c.content_end,
                    "left_padding": c.left_padding,
                    "right_padding": c.right_padding,
                    "overlap_left": c.overlap_left,
                    "overlap_right": c.overlap_right,
                    "segmentation_owner": c.segmentation_owner.value,
                    "internal_vad_allowed": c.internal_vad_allowed,
                    "source_window_ids": list(c.source_window_ids),
                    "status": "pending",
                    "segment_count": 0,
                    "speech_windows_count": 0,
                    "speech_duration": 0.0,
                    "error": None,
                    "stats": {},
                    "checkpoint_sha256": None,
                    "producer_execution_id": None,
                    "committed_at_utc": None,
                }
                for c in chunk_plan
            ]
            for index, override in (chunk_overrides or {}).items():
                if not 0 <= index < len(chunk_entries):
                    raise RuntimeError(f"Recovery chunk index is outside the current plan: {index}")
                chunk_entries[index].update(override)
            created_manifest = store.create(
                input_file=input_file,
                total_duration=original_duration,
                runtime={
                    **transcriber.runtime.to_dict(),
                    "audio_preparation": None if audio_preparation is None else audio_preparation.to_dict(),
                    "transcription_input_file": str(source_audio),
                    "adaptive_strategy": None
                    if transcriber.config.adaptive_strategy is None
                    else transcriber.config.adaptive_strategy.to_dict(),
                },
                execution_plan=execution_plan_to_dict(transcriber.execution_plan),
                prepared_audio_fingerprint=prepared_audio_fingerprint,
                model_identity=model_identity,
                execution_id=transcriber.execution_id,
                job_id=transcriber.job_id,
                resume_from_run_id=resume_from_run_id,
                recovery_lineage=lineage,
                segmentation_owner=effective_owner.value,
                speech_window_plan_hash=speech_window_plan_hash,
                chunk_plan_hash=chunk_plan_hash,
                repair_policy_version=repair_coordinator.policy_version,
                repair_state=repair_coordinator.state_dict(),
                chunks=chunk_entries,
            )
            lifecycle.bind_manifest(store, created_manifest)
            if fresh_start_reason is not None:
                created_manifest["fresh_start_reason"] = fresh_start_reason
                store.save(created_manifest)
            transcriber._check_active("after_manifest_create")
            return created_manifest

        def consume_checkpoint(entry: dict[str, Any], payload: dict[str, Any]) -> None:
            nonlocal first_language
            nonlocal first_language_probability
            nonlocal speech_windows_total
            nonlocal speech_duration_total
            nonlocal start_idx
            nonlocal asr_inference_seconds_total
            nonlocal resume_repair_state

            for data in payload.get("segments", []):
                all_segments.append(segment_from_dict(data))
            speech_windows_total += int(payload.get("speech_windows_count", 0) or 0)
            speech_duration_total += float(payload.get("speech_duration", 0.0) or 0.0)
            if first_language is None and payload.get("detected_language"):
                first_language = payload.get("detected_language")
                first_language_probability = payload.get("language_probability")
            stats = entry.get("stats", {}) or {}
            asr_inference_seconds_total += float(stats.get("inference_seconds", 0.0) or 0.0)
            if stats:
                chunk_telemetry.append({"index": int(entry["index"]), **stats})
                segmentation_report.register_chunk_stats(stats)
            start_idx = int(entry["index"]) + 1
            resume_repair_state = dict(payload.get("repair_state", {}))

        if transcriber.recovery_source is not None:
            transcriber._check_active("before_recovery_import")
            transcriber._reset_output_state(paths)
            transcriber._emit_event(
                "recovering",
                f"Validating committed chunks from interrupted run {transcriber.recovery_source.run_id}.",
            )
            try:
                recovered = import_recovery_prefix(
                    transcriber.recovery_source,
                    target_checkpoints_dir=paths.checkpoints_dir,
                    expectations=RecoveryExpectations(
                        job_id=transcriber.job_id or "",
                        plan_version=transcriber.execution_plan.plan_version,
                        plan_hash=transcriber.execution_plan.plan_hash,
                        input_fingerprint=transcriber.execution_plan.input_fingerprint,
                        prepared_audio_fingerprint=prepared_audio_fingerprint,
                        model_identity=model_identity,
                        segmentation_owner=effective_owner.value,
                        speech_window_plan_hash=speech_window_plan_hash,
                        chunk_plan_hash=chunk_plan_hash,
                        repair_policy_version=repair_coordinator.policy_version,
                        audio_duration_seconds=transcription_duration,
                    ),
                )
            except RecoveryRejectedError as exc:
                transcriber.logger.warning(
                    "Recovery source rejected: run_id=%s reason=%s detail=%s",
                    transcriber.recovery_source.run_id,
                    exc.reason,
                    exc.detail,
                )
                transcriber._reset_output_state(paths)
                manifest = create_manifest(
                    resume_from_run_id=transcriber.recovery_source.run_id,
                    fresh_start_reason=exc.reason,
                )
                report = RecoveryReport(
                    source_run_id=transcriber.recovery_source.run_id,
                    reused_chunks=0,
                    reused_audio_seconds=0.0,
                    resumed_from_chunk=None,
                    fresh_start_reason=exc.reason,
                )
                transcriber._emit_event(
                    "recovering",
                    f"Recovery checkpoints were rejected ({exc.reason}); starting from the beginning.",
                )
            else:
                recovery_lineage = list(recovered.lineage_run_ids)
                fresh_reason = None if recovered.reused_chunks else "no_committed_chunks"
                recovered_entries: dict[int, dict[str, Any]] = {}
                for recovered_chunk in recovered.chunks:
                    source_entry = recovered_chunk.manifest_entry
                    recovered_entry = {
                        "status": "done",
                        "segment_count": int(source_entry.get("segment_count", 0) or 0),
                        "speech_windows_count": int(
                            source_entry.get("speech_windows_count", 0) or 0
                        ),
                        "speech_duration": float(source_entry.get("speech_duration", 0.0) or 0.0),
                        "error": None,
                        "stats": dict(source_entry.get("stats", {}) or {}),
                        "checkpoint_sha256": recovered_chunk.checkpoint_sha256,
                        "producer_execution_id": recovered_chunk.producer_run_id,
                        "recovered_from_run_id": recovered.source_run_id,
                        "committed_at_utc": source_entry.get("committed_at_utc"),
                    }
                    recovered_entries[recovered_chunk.index] = recovered_entry
                    consume_checkpoint(source_entry, recovered_chunk.checkpoint_payload)
                if resume_repair_state:
                    repair_coordinator.restore(resume_repair_state)
                manifest = create_manifest(
                    resume_from_run_id=recovered.source_run_id,
                    lineage=recovery_lineage,
                    fresh_start_reason=fresh_reason,
                    chunk_overrides=recovered_entries,
                )
                manifest["recovery_import"] = {
                    "source_run_id": recovered.source_run_id,
                    "reused_chunks": recovered.reused_chunks,
                    "reused_audio_seconds": recovered.reused_audio_seconds,
                }
                store.save(manifest)
                resumed_from_chunk = (
                    recovered.reused_chunks + 1
                    if 0 < recovered.reused_chunks < len(chunk_plan)
                    else None
                )
                report = RecoveryReport(
                    source_run_id=recovered.source_run_id,
                    reused_chunks=recovered.reused_chunks,
                    reused_audio_seconds=recovered.reused_audio_seconds,
                    resumed_from_chunk=resumed_from_chunk,
                    fresh_start_reason=fresh_reason,
                )
                if recovered.reused_chunks:
                    transcriber._emit_event(
                        "recovering",
                        f"Reused {recovered.reused_chunks} committed chunks "
                        f"({recovered.reused_audio_seconds:.1f}s); resuming from chunk "
                        f"{resumed_from_chunk}/{len(chunk_plan)}.",
                    )
                else:
                    transcriber._emit_event(
                        "recovering",
                        "Interrupted run had no committed chunks; starting from the beginning.",
                    )

            transcriber._check_active("after_recovery_import")
            if transcriber.recovery_callback is not None:
                transcriber.recovery_callback(report)
        elif transcriber.execution_plan.persistence.resume_enabled and paths.manifest_path.exists():
            candidate_manifest = store.load()
            previous_execution_id = candidate_manifest.get("execution_id")
            if transcriber.execution_id is not None and previous_execution_id != transcriber.execution_id:
                transcriber.logger.info(
                    "Resume state belongs to another run (%s); starting fresh run %s.",
                    previous_execution_id,
                    transcriber.execution_id,
                )
                transcriber._reset_output_state(paths)
                manifest = create_manifest(fresh_start_reason="execution_id_mismatch")
            else:
                if int(candidate_manifest.get("version", 0) or 0) != ManifestStore.VERSION:
                    raise RuntimeError("Resume refused: manifest schema version is unsupported.")
                identity_checks = (
                    (
                        "plan_version",
                        transcriber.execution_plan.plan_version,
                        "execution-plan version",
                    ),
                    ("plan_hash", transcriber.execution_plan.plan_hash, "execution plan"),
                    (
                        "input_fingerprint",
                        transcriber.execution_plan.input_fingerprint,
                        "input media",
                    ),
                    (
                        "prepared_audio_fingerprint",
                        prepared_audio_fingerprint,
                        "prepared audio",
                    ),
                    ("model_identity", model_identity, "model identity"),
                    ("segmentation_owner", effective_owner.value, "segmentation owner"),
                    (
                        "speech_window_plan_hash",
                        speech_window_plan_hash,
                        "speech-window plan",
                    ),
                    ("chunk_plan_hash", chunk_plan_hash, "chunk plan"),
                    (
                        "repair_policy_version",
                        repair_coordinator.policy_version,
                        "repair policy",
                    ),
                )
                for field_name, expected, label in identity_checks:
                    if candidate_manifest.get(field_name) != expected:
                        raise RuntimeError(f"Resume refused: {label} differs from the manifest.")
                if (
                    transcriber.job_id is not None
                    and candidate_manifest.get("job_id") != transcriber.job_id
                ):
                    raise RuntimeError("Resume refused: job identity differs from the manifest.")
                candidate_repair_state = dict(candidate_manifest.get("repair_state", {}))
                if candidate_manifest.get("repair_state_hash", "") != candidate_repair_state.get(
                    "state_hash", ""
                ):
                    raise RuntimeError("Resume refused: repair state identity differs from the manifest.")
                resume_manifest = candidate_manifest
                manifest = resume_manifest
                for entry in manifest.get("chunks", []):
                    if entry.get("status") != "done":
                        break
                    index = int(entry["index"])
                    cp = checkpoint_path(paths.checkpoints_dir, index)
                    if not cp.exists():
                        break
                    expected_digest = str(entry.get("checkpoint_sha256") or "")
                    if not expected_digest or hash_file(cp) != expected_digest:
                        raise RuntimeError("Resume refused: committed checkpoint digest differs.")
                    payload = load_checkpoint(
                        cp,
                        expected_job_id=transcriber.job_id,
                        expected_chunk_index=index,
                        expected_plan_version=transcriber.execution_plan.plan_version,
                        expected_plan_hash=transcriber.execution_plan.plan_hash,
                        expected_input_fingerprint=transcriber.execution_plan.input_fingerprint,
                        expected_prepared_audio_fingerprint=prepared_audio_fingerprint,
                        expected_model_identity=model_identity,
                        expected_execution_id=transcriber.execution_id,
                        expected_segmentation_owner=effective_owner.value,
                        expected_speech_window_plan_hash=speech_window_plan_hash,
                        expected_chunk_plan_hash=chunk_plan_hash,
                        expected_repair_policy_version=repair_coordinator.policy_version,
                    )
                    consume_checkpoint(entry, payload)
                if resume_repair_state:
                    repair_coordinator.restore(resume_repair_state)
                transcriber.logger.info("Resume: starting from chunk %d", start_idx)
                transcriber._emit_event(
                    "preparing",
                    f"Resume enabled: starting from chunk {start_idx + 1}.",
                )
        else:
            transcriber._reset_output_state(paths)
            transcriber._emit_event("preparing", "Creating fresh manifest and checkpoint state.")
            manifest = create_manifest()

        lifecycle.bind_manifest(store, manifest)
        if manifest.get("status") != "running" or manifest.get("last_error") is not None:
            transcriber._check_active("before_resume_manifest_activation")
            manifest["status"] = "running"
            manifest["last_error"] = None
            manifest.pop("completed_at_utc", None)
            store.save(manifest)
            transcriber._check_active("after_resume_manifest_activation")

        def persist_repair_state(state: dict[str, Any]) -> None:
            transcriber._check_active("before_repair_state_commit")
            manifest["repair_policy_version"] = repair_coordinator.policy_version
            manifest["repair_ledger_hash"] = state.get("ledger_hash", "")
            manifest["repair_state_hash"] = state.get("state_hash", "")
            manifest["repair_state"] = state
            store.save(manifest)
            transcriber._check_active("after_repair_state_commit")

        repair_coordinator.set_state_callback(persist_repair_state)

        repair_executor = TranscriptionRepairExecutor(transcriber)
        repair_stage = TranscriptionRepairStage(
            runner=lambda: repair_executor.run(
                input_file=input_file,
                source_audio=source_audio,
                original_duration=original_duration,
                transcription_duration=transcription_duration,
                chunk_plan=chunk_plan,
                speech_plan=speech_plan,
                segmentation_report=segmentation_report,
                paths=paths,
                temp_root=temp_root,
                store=store,
                manifest=manifest,
                start_idx=start_idx,
                initial_segments=all_segments,
                initial_language=first_language,
                initial_language_probability=first_language_probability,
                initial_speech_windows_total=speech_windows_total,
                initial_speech_duration_total=speech_duration_total,
                initial_asr_inference_seconds_total=asr_inference_seconds_total,
                initial_chunk_telemetry=chunk_telemetry,
                prepared_audio_fingerprint=prepared_audio_fingerprint,
                model_identity=model_identity,
                effective_owner=effective_owner,
                speech_window_plan_hash=speech_window_plan_hash,
                chunk_plan_hash=chunk_plan_hash,
                audio_quality=audio_quality,
                audio_preparation=audio_preparation,
                repair_coordinator=repair_coordinator,
            )
        )
        repair_implementation_identity = hash_value(
            {
                "pipeline_helper": hash_value(inspect.getsource(TranscriptionRepairExecutor.run)),
                "orchestrator": hash_file(_source_path("core", "asr_orchestrator.py")),
                "asr_engine": hash_file(_source_path("asr", "faster_whisper_engine.py")),
                "audio_decoder": hash_file(_source_path("media", "decoder.py")),
                "audio_source": hash_file(_source_path("media", "audio_source.py")),
                "micro_rescue": hash_file(_source_path("core", "micro_rescue.py")),
                "hallucination_guard": hash_file(
                    _source_path("core", "hallucination_guard.py")
                ),
                "repair_policy": hash_file(_source_path("repair", "policy.py")),
                "repair_evidence": hash_file(_source_path("repair", "evidence.py")),
                "repair_repetition": hash_file(_source_path("repair", "repetition.py")),
                "repair_comparator": hash_file(_source_path("repair", "comparator.py")),
                "repair_equivalence": hash_file(_source_path("repair", "equivalence.py")),
                "repair_coordinator": hash_file(_source_path("repair", "coordinator.py")),
                "repair_report": hash_file(_source_path("repair", "report.py")),
                "packages": package_versions(
                    "faster-whisper",
                    "ctranslate2",
                    "av",
                    "numpy",
                ),
            }
        )
        repair_execution = pipeline_executor.run(
            repair_stage,
            TranscriptionRepairInput(
                prepared_audio_fingerprint=prepared_audio_fingerprint,
                chunk_plan_hash=chunk_plan_hash,
                speech_window_plan_hash=speech_window_plan_hash,
                segmentation_owner=effective_owner.value,
                repair_policy_version=repair_coordinator.policy_version,
                implementation_identity=repair_implementation_identity,
                execution_plan_subset={
                    key: execution_plan_to_dict(transcriber.execution_plan).get(key)
                    for key in ("model", "decoding", "repair", "cpu_fast_path", "resource_contract")
                },
                evaluation_controls={
                    "boundary_reconciliation_enabled": transcriber.evaluation_controls.boundary_reconciliation_enabled,
                },
            ),
        )
        repair_artifact = repair_execution.value
        if repair_execution.reused:
            repair_coordinator.restore(repair_artifact.repair_state)
            manifest["stage_cache"] = {
                "repair_reused": True,
                "repair_fingerprint": repair_execution.fingerprint,
                "source_execution_id": pipeline_executor.manifest["stages"]["repair"].get(
                    "producer_execution_id"
                ),
            }
            for entry in manifest.get("chunks", []):
                entry["status"] = "done"
                entry["error"] = None
                entry["stats"] = {"stage_cache_reused": True}
            manifest["repair_policy_version"] = repair_coordinator.policy_version
            manifest["repair_ledger_hash"] = repair_artifact.repair_state.get("ledger_hash", "")
            manifest["repair_state_hash"] = repair_artifact.repair_state.get("state_hash", "")
            manifest["repair_state"] = repair_artifact.repair_state
            transcriber._check_active("before_reused_repair_manifest_commit")
            store.save(manifest)
            transcriber._check_active("after_reused_repair_manifest_commit")

        raw_transcript_path = paths.base_dir / "raw_transcript.json"
        reconciled_transcript_path = paths.base_dir / "reconciled_transcript.json"
        repaired_transcript_path = paths.base_dir / "repaired_transcript.json"
        transcriber._check_active("before_repair_artifact_views")
        write_json(
            raw_transcript_path,
            {
                "version": 1,
                "stage": "transcription",
                "segments": segments_to_payload(repair_artifact.raw_segments),
            },
        )
        write_json(
            reconciled_transcript_path,
            {
                "version": 1,
                "stage": "reconciliation",
                "segments": segments_to_payload(repair_artifact.reconciled_segments),
            },
        )
        write_json(
            repaired_transcript_path,
            {
                "version": 1,
                "stage": "repair",
                "segments": segments_to_payload(repair_artifact.repaired_segments),
            },
        )
        transcriber._check_active("after_repair_artifact_views")

        merged_segments = clone_segments(repair_artifact.repaired_segments)
        first_language = repair_artifact.first_language
        first_language_probability = repair_artifact.first_language_probability
        speech_windows_total = repair_artifact.speech_windows_total
        speech_duration_total = repair_artifact.speech_duration_total
        asr_inference_seconds_total = (
            0.0 if repair_execution.reused else repair_artifact.asr_inference_seconds_total
        )
        chunk_telemetry = repair_artifact.chunk_telemetry
        retry_report = repair_artifact.retry_report
        repair_report = repair_artifact.repair_report
        micro_rescue_report = repair_artifact.micro_rescue_report
        segmentation_report_payload = repair_artifact.segmentation_report
        speed_state_payload = repair_artifact.speed_state
        cpu_fast_path_report = repair_artifact.cpu_fast_path_report
        if not repair_execution.reused:
            for timing_name, timing_value in repair_artifact.stage_timing_deltas.items():
                if hasattr(stage_timings, timing_name):
                    setattr(
                        stage_timings,
                        timing_name,
                        float(getattr(stage_timings, timing_name)) + float(timing_value),
                    )
        pipeline_executor.record_observed_stage(
            stage_id="transcription",
            stage_label="Decoding speech chunks",
            stage_version="4",
            fingerprint_payload={
                "repair_stage_fingerprint": repair_execution.fingerprint,
                "chunk_plan_hash": chunk_plan_hash,
                "model_identity": model_identity,
            },
            wall_seconds=0.0
            if repair_execution.reused
            else (
                float(repair_artifact.stage_timing_deltas.get("asr_primary_seconds", 0.0))
                + float(repair_artifact.stage_timing_deltas.get("asr_retry_seconds", 0.0))
            ),
            dependencies=("segmentation",),
            metadata={
                "segment_count": len(repair_artifact.raw_segments),
                "cache_container": "repair",
            },
            reused=repair_execution.reused,
        )
        pipeline_executor.record_observed_stage(
            stage_id="reconciliation",
            stage_label="Reconciling chunk boundaries",
            stage_version="2",
            fingerprint_payload={
                "repair_stage_fingerprint": repair_execution.fingerprint,
                "segment_count": len(repair_artifact.reconciled_segments),
            },
            wall_seconds=0.0
            if repair_execution.reused
            else float(repair_artifact.stage_timing_deltas.get("postprocess_seconds", 0.0)),
            dependencies=("transcription",),
            metadata={
                "segment_count": len(repair_artifact.reconciled_segments),
                "cache_container": "repair",
            },
            reused=repair_execution.reused,
        )

        # No later stage decodes audio with Faster-Whisper. Returning this
        # lease is the hard boundary that lets the shared residency manager
        # evict ASR before WhisperX or PyAnnote allocates on the same GPU.
        transcriber._release_asr_engine(reason="asr_and_repair_completed")

        diarization_executor = DiarizationExecutor(transcriber)
        diarization_identity = hash_value(
            {
                "executor": inspect.getsource(DiarizationExecutor.run),
                "pyannote_wrapper": hash_file(_source_path("diarization", "pyannote_diarizer.py")),
                "speaker_assignment": hash_file(_source_path("diarization", "speaker_assignment.py")),
                "packages": package_versions("pyannote.audio", "torch"),
            }
        )
        diarization_execution = pipeline_executor.run(
            DiarizationStage(
                lambda: diarization_executor.run(
                    source_audio=source_audio,
                    segments=merged_segments,
                )
            ),
            DiarizationInput(
                segments=tuple(merged_segments),
                source_audio_fingerprint=prepared_audio_fingerprint,
                enabled=transcriber.execution_plan.enrichment.diarization,
                min_speakers=transcriber.execution_plan.enrichment.min_speakers,
                max_speakers=transcriber.execution_plan.enrichment.max_speakers,
                token_available=bool(transcriber.config.hf_token),
                implementation_identity=diarization_identity,
            ),
        )
        merged_segments = clone_segments(diarization_execution.value.segments)
        diarization_report = diarization_execution.value.report
        stage_timings.diarization_seconds = diarization_execution.wall_seconds

        alignment_executor = AlignmentExecutor(transcriber)
        alignment_identity = hash_value(
            {
                "executor": inspect.getsource(AlignmentExecutor.run),
                "whisperx_wrapper": hash_file(_source_path("alignment", "whisperx_aligner.py")),
                "packages": package_versions("whisperx", "torch", "torchaudio"),
            }
        )
        alignment_execution = pipeline_executor.run(
            AlignmentStage(
                lambda: alignment_executor.run(
                    source_audio=source_audio,
                    segments=merged_segments,
                    language=first_language,
                )
            ),
            AlignmentInput(
                segments=tuple(merged_segments),
                source_audio_fingerprint=prepared_audio_fingerprint,
                enabled=transcriber.execution_plan.enrichment.whisperx_alignment,
                language=first_language,
                device=transcriber.runtime.device,
                implementation_identity=alignment_identity,
            ),
        )
        merged_segments = clone_segments(alignment_execution.value.segments)
        alignment_report = alignment_execution.value.report
        stage_timings.alignment_seconds = alignment_execution.wall_seconds

        assembly_execution = pipeline_executor.run(
            TranscriptAssemblyStage(),
            AssemblyInput(
                segments=tuple(merged_segments),
                audio_duration_seconds=transcription_duration,
            ),
        )
        assembly_artifact = assembly_execution.value
        assembled_transcript_path = paths.base_dir / "assembled_transcript.json"
        transcriber._check_active("before_assembly_artifact")
        write_json(
            assembled_transcript_path,
            {
                "version": 1,
                "stage": "assembly",
                "merge_count": assembly_artifact.merge_count,
                "removed_boundary_punctuation": assembly_artifact.removed_boundary_punctuation,
                "segments": segments_to_payload(assembly_artifact.assembled_segments),
            },
        )
        transcriber._check_active("after_assembly_artifact")
        correction_identity = (
            hash_file(transcriber.config.correction_dict)
            if transcriber.config.correction_dict is not None
            and transcriber.config.correction_dict.is_file()
            else "no-correction-dictionary"
        )
        postprocessing_implementation_identity = hash_value(
            {
                "postprocess_helper": hash_value(
                    inspect.getsource(type(transcriber)._postprocess_segments)
                ),
                "sentence_splitter": hash_file(_source_path("postprocess", "sentence_splitter.py")),
                "segment_refiner": hash_file(_source_path("postprocess", "segment_refiner.py")),
                "normalizer": hash_file(_source_path("postprocess", "text_normalizer.py")),
                "corrections": hash_file(_source_path("postprocess", "corrections.py")),
                "hallucination_guard": hash_file(
                    _source_path("core", "hallucination_guard.py")
                ),
            }
        )
        postprocessing_execution = pipeline_executor.run(
            TranscriptPostprocessingStage(
                lambda segments: transcriber._postprocess_segments(
                    segments,
                    split_sentences=False,
                    refine=False,
                    respect_speaker=any(segment.speaker for segment in segments),
                    apply_corrections=True,
                    apply_quality=True,
                )
            ),
            PostprocessingInput(
                segments=tuple(assembly_artifact.assembled_segments),
                audio_duration_seconds=transcription_duration,
                correction_identity=correction_identity,
                implementation_identity=postprocessing_implementation_identity,
            ),
        )
        merged_segments = postprocessing_execution.value.segments
        cpu_fast = transcriber.execution_plan.cpu_fast_path
        if cpu_fast is not None and cpu_fast.enabled:
            merged_segments, _remaining_candidates, published_calibration = (
                calibrate_cpu_hallucination_flags(
                    merged_segments,
                    speech_plan=speech_plan,
                    chunks=chunk_plan,
                    max_segment_seconds=(
                        transcriber.execution_plan.repair.micro_rescue_max_segment_seconds
                    ),
                )
            )
            cpu_fast_path_report["hallucination_guard_published"] = (
                published_calibration.to_dict()
            )
        final_transcript_path = paths.base_dir / "final_transcript.json"
        transcriber._check_active("before_final_transcript_artifact")
        write_json(
            final_transcript_path,
            {
                "version": 1,
                "stage": "postprocessing",
                "segments": segments_to_payload(merged_segments),
            },
        )
        transcriber._check_active("after_final_transcript_artifact")
        stage_timings.postprocess_seconds += (
            assembly_execution.wall_seconds + postprocessing_execution.wall_seconds
        )

        summary_payload = None
        if (
            transcriber.execution_plan.enrichment.summary
            or transcriber.execution_plan.enrichment.chapters
            or transcriber.execution_plan.enrichment.action_items
            or transcriber.execution_plan.enrichment.keywords
        ):
            transcriber._check_active("before_summary")
            summary_started = time.perf_counter()
            transcriber._emit_event("summary", "Building summary, chapters, action items, or keywords.")
            summary_payload = build_summary(
                merged_segments,
                need_chapters=transcriber.execution_plan.enrichment.chapters,
                need_actions=transcriber.execution_plan.enrichment.action_items,
                need_keywords=transcriber.execution_plan.enrichment.keywords,
            )
            transcriber._check_active("after_summary")
            stage_timings.summary_seconds = time.perf_counter() - summary_started

        processing_seconds = time.perf_counter() - pipeline_started
        pipeline_telemetry = PipelineTelemetry(
            processing_seconds=round(processing_seconds, 4),
            audio_duration_seconds=round(original_duration, 4),
            transcription_duration_seconds=round(transcription_duration, 4),
            asr_inference_seconds_total=round(asr_inference_seconds_total, 4),
            rtf=round(processing_seconds / original_duration, 6) if original_duration > 0 else 0.0,
            chunk_count=len(chunk_plan),
            model_size=transcriber.runtime.model_size,
            device=transcriber.runtime.device,
            compute_type=transcriber.runtime.compute_type,
            engine=transcriber.runtime.engine,
            stage_timings=stage_timings.to_dict(),
            retry_budget=repair_coordinator.budget.to_dict(),
            speed_state=speed_state_payload,
            micro_rescue=micro_rescue_report or {},
            repair=repair_report,
            alignment=alignment_report or {},
            cpu_fast_path=cpu_fast_path_report,
        )

        transcriber._emit_event("finalizing", "Calculating quality summary and final transcript payload.")
        quality_summary = result_quality_summary(
            merged_segments,
            audio_quality,
            retry_report,
            repair_report=repair_report,
        )
        result = TranscriptResult(
            input_file=str(input_file),
            source_stem=input_file.stem,
            total_duration=original_duration,
            detected_language=first_language or transcriber.runtime.language,
            language_probability=first_language_probability,
            profile_name=transcriber.runtime.profile_name,
            model_size=transcriber.runtime.model_size,
            device=transcriber.runtime.device,
            compute_type=transcriber.runtime.compute_type,
            segments=merged_segments,
            settings=transcriber._settings_payload(
                speech_windows_total=speech_windows_total,
                speech_duration_total=speech_duration_total,
                quality_summary=quality_summary,
                manifest_path=paths.manifest_path,
                audio_preparation=audio_preparation,
                retry_report=retry_report,
                pipeline_telemetry=pipeline_telemetry,
                diarization_report=diarization_report,
                alignment_report=alignment_report,
                segmentation_report=segmentation_report_payload,
                micro_rescue_report=micro_rescue_report,
                repair_report=repair_report,
                pipeline_stage_metrics=pipeline_executor.stage_metrics(),
                pipeline_manifest_path=paths.base_dir / "pipeline_manifest.json",
            ),
            created_at_utc=now_utc_iso(),
            audio_quality=audio_quality,
            audio_preparation=audio_preparation,
            prepared_audio_path=None
            if audio_preparation is None
            else audio_preparation.prepared_audio_path,
            browser_media_path=None
            if audio_preparation is None
            else audio_preparation.browser_media_path,
            summary=summary_payload,
            pipeline_telemetry=pipeline_telemetry,
            alignment_report=alignment_report,
            adaptive_strategy=None
            if transcriber.config.adaptive_strategy is None
            else transcriber.config.adaptive_strategy.to_dict(),
        )

        def publish_exports() -> ExportArtifact:
            transcriber._check_active("before_export_publication")
            transcriber._emit_event("exporting", "Writing transcript exports to disk.")
            published = export_all(result, paths, transcriber.config)
            segmentation_report_path = paths.manifest_path.with_name("segmentation_report.json")
            write_json(segmentation_report_path, segmentation_report_payload)
            published["segmentation_report"] = segmentation_report_path
            repair_report_path = paths.manifest_path.with_name("repair_report.json")
            write_json(repair_report_path, repair_report)
            published["repair_report"] = repair_report_path
            repair_events_path = paths.manifest_path.with_name("repair_events.jsonl")
            write_repair_events_jsonl(
                repair_events_path,
                repair_report.get("repair_events", []),
            )
            published["repair_events"] = repair_events_path
            published["raw_transcript"] = raw_transcript_path
            published["reconciled_transcript"] = reconciled_transcript_path
            published["repaired_transcript"] = repaired_transcript_path
            published["assembled_transcript"] = assembled_transcript_path
            published["final_transcript"] = final_transcript_path
            transcriber._check_active("after_export_publication")
            file_hashes = {key: hash_file(path) for key, path in published.items() if path.is_file()}
            return ExportArtifact(
                files={key: str(path) for key, path in published.items()},
                file_hashes=file_hashes,
            )

        export_identity = hash_value(
            {
                "exporters": hash_file(_source_path("export", "exporters.py")),
                "subtitle_cues": hash_file(_source_path("export", "subtitle_cues.py")),
                "repair_events": hash_file(_source_path("repair", "events.py")),
                "time_format": hash_file(_source_path("export", "time_format.py")),
                "packages": package_versions("python-docx", "jinja2"),
            }
        )
        export_execution = pipeline_executor.run(
            ExportStage(publish_exports),
            ExportInput(
                result_payload=result.to_dict(),
                output_directory=str(paths.base_dir),
                implementation_identity=export_identity,
            ),
        )
        saved = {key: Path(raw_path) for key, raw_path in export_execution.value.files.items()}
        stage_timings.export_seconds = export_execution.wall_seconds
        transcriber._check_active("before_pipeline_completion")
        pipeline_executor.complete_run()
        lineage_path = paths.base_dir / "artifact_lineage.json"
        transcriber._check_active("before_lineage_artifact")
        write_json(
            lineage_path,
            {
                "version": 2,
                "pipeline_version": pipeline_executor.manifest.get("pipeline_version"),
                "execution_id": execution_id,
                "edges": list(pipeline_executor.manifest.get("lineage", [])),
            },
        )
        transcriber._check_active("after_lineage_artifact")
        saved["pipeline_manifest"] = paths.base_dir / "pipeline_manifest.json"
        saved["artifact_lineage"] = lineage_path
        if audio_preparation and audio_preparation.prepared_audio_path:
            saved["prepared_audio"] = Path(audio_preparation.prepared_audio_path)
        if audio_preparation and audio_preparation.browser_media_path:
            saved["browser_media"] = Path(audio_preparation.browser_media_path)

        manifest["status"] = "done"
        manifest["last_error"] = None
        manifest["final_files"] = {k: str(v) for k, v in saved.items()}
        manifest["audio_preparation"] = None if audio_preparation is None else audio_preparation.to_dict()
        manifest["retry_report"] = retry_report
        manifest["repair_report"] = repair_report
        manifest["repair_policy_version"] = repair_coordinator.policy_version
        final_repair_state = repair_coordinator.state_dict()
        manifest["repair_ledger_hash"] = final_repair_state["ledger_hash"]
        manifest["repair_state_hash"] = final_repair_state["state_hash"]
        manifest["repair_state"] = final_repair_state
        manifest["pipeline_metrics"] = pipeline_telemetry.to_dict()
        manifest["pipeline_manifest_path"] = str(paths.base_dir / "pipeline_manifest.json")
        manifest["pipeline_stage_metrics"] = pipeline_executor.stage_metrics()
        manifest["chunk_telemetry"] = chunk_telemetry
        manifest["diarization_report"] = diarization_report
        manifest["alignment_report"] = alignment_report
        manifest["segmentation_report"] = segmentation_report_payload
        manifest["micro_rescue_report"] = micro_rescue_report
        manifest["cpu_fast_path_report"] = cpu_fast_path_report
        manifest["adaptive_strategy"] = (
            None
            if transcriber.config.adaptive_strategy is None
            else transcriber.config.adaptive_strategy.to_dict()
        )
        manifest["execution_deviations"] = [
            {
                "stage": item.stage,
                "reason": item.reason,
                "original_value": item.original_value,
                "effective_value": item.effective_value,
            }
            for item in transcriber.execution_deviations
        ]
        transcriber._check_active("before_final_manifest_commit")
        store.save(manifest)
        transcriber._check_active("after_final_manifest_commit")
        transcriber._emit_event("completed", "Pipeline completed and manifest saved.")
        return result, saved
