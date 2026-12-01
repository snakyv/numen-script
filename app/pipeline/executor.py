from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TypeVar

from app.core.resource_contract import ResourceUnavailableError
from app.pipeline.context import PipelineContext
from app.pipeline.contracts import ArtifactDescriptor, StageExecution, StageStatus
from app.pipeline.errors import (
    PipelineCancelledError,
    PipelineOwnershipLostError,
    StageArtifactCorruptionError,
    StageDependencyError,
)
from app.pipeline.fingerprints import hash_file, stage_fingerprint
from app.pipeline.lineage import LineageEdge
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.state import PIPELINE_STAGE_WEIGHTS, PipelineManifestStore
from app.storage.manifest import write_json

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class PipelineExecutor:
    """Crash-safe stage executor with deterministic JSON artifact reuse."""

    def __init__(
        self,
        *,
        context: PipelineContext,
        manifest_path: Path,
        artifacts_directory: Path,
        input_fingerprint: str,
    ) -> None:
        self.context = context
        self.manifest_store = PipelineManifestStore(manifest_path)
        self.artifacts_directory = artifacts_directory
        self.artifacts_directory.mkdir(parents=True, exist_ok=True)
        self.root_directory = manifest_path.parent
        self.context.check_ownership(boundary="pipeline_manifest_init")
        self.manifest = self.manifest_store.load_or_create(
            execution_id=context.execution_id,
            input_fingerprint=input_fingerprint,
            plan_hash=None if context.execution_plan is None else context.execution_plan.plan_hash,
        )

    def replace_context(self, context: PipelineContext) -> None:
        self.context = context
        self.manifest["execution_id"] = context.execution_id
        self.manifest["plan_hash"] = (
            None if context.execution_plan is None else context.execution_plan.plan_hash
        )
        self._save_manifest("replace_context")

    def run(
        self,
        stage: JsonPipelineStage[InputT, OutputT],
        stage_input: InputT,
        *,
        force: bool = False,
    ) -> StageExecution[OutputT]:
        boundary_started = time.monotonic()
        self.context.stage_boundary(stage.stage_id, "started")
        self._ensure_dependencies_completed(stage)
        try:
            self.context.check_cancelled(boundary=f"before:{stage.stage_id}")
        except PipelineOwnershipLostError:
            raise
        except PipelineCancelledError as exc:
            self._record_pre_stage_cancellation(stage, exc)
            raise
        fingerprint = stage_fingerprint(
            stage_id=stage.stage_id,
            stage_version=stage.stage_version,
            input_payload=stage.fingerprint_payload(self.context, stage_input),
            plan_payload=stage.plan_fingerprint_payload(self.context),
            code_payload=stage.code_fingerprint_payload(),
        )
        existing = self.manifest.get("stages", {}).get(stage.stage_id)
        cache_rejection: str | None = None
        if not force and stage.cacheable and self._can_reuse(existing, stage, fingerprint):
            try:
                value, artifacts = self._load_cached(stage, existing)
                stage.validate(value)
            except Exception as exc:
                cache_rejection = f"{type(exc).__name__}: {exc}"
                self.context.emit(
                    stage.stage_id,
                    f"{stage.stage_label}: cached output rejected; recomputing ({cache_rejection}).",
                )
            else:
                self._check_resource_deadline(stage.stage_id, boundary_started)
                record = dict(existing)
                record.update(
                    {
                        "status": StageStatus.COMPLETED.value,
                        "reused": True,
                        "execution_id": self.context.execution_id,
                        "producer_execution_id": record.get(
                            "producer_execution_id", record.get("execution_id")
                        ),
                        "last_reused_at_utc": self._now(),
                        "reuse_count": int(record.get("reuse_count", 0) or 0) + 1,
                        "cache_rejection": None,
                    }
                )
                self.manifest["stages"][stage.stage_id] = record
                self._update_progress(stage.stage_id, stage.stage_label, state="completed", reused=True)
                self._save_manifest(f"reuse:{stage.stage_id}")
                self.context.emit(stage.stage_id, f"{stage.stage_label}: reused verified stage artifact.")
                self.context.stage_boundary(stage.stage_id, "reused")
                return StageExecution(
                    value=value,
                    stage_id=stage.stage_id,
                    stage_version=stage.stage_version,
                    fingerprint=fingerprint,
                    reused=True,
                    wall_seconds=0.0,
                    artifacts=artifacts,
                    metadata=dict(record.get("metadata", {})),
                )

        started = time.perf_counter()
        started_at = self._now()
        self.context.emit(stage.stage_id, f"{stage.stage_label}: started.")
        self._set_running(stage, fingerprint, started_at)
        try:
            value = stage.execute(self.context, stage_input)
            self._check_resource_deadline(stage.stage_id, boundary_started)
            self.context.check_cancelled(boundary=f"after_execute:{stage.stage_id}")
            stage.validate(value)
            artifact = self._persist_stage_artifact(stage, value)
            self.context.check_cancelled(boundary=f"before_commit:{stage.stage_id}")
            self._check_resource_deadline(stage.stage_id, boundary_started)
            wall_seconds = time.perf_counter() - started
            record = {
                "stage_id": stage.stage_id,
                "stage_label": stage.stage_label,
                "stage_version": stage.stage_version,
                "status": StageStatus.COMPLETED.value,
                "fingerprint": fingerprint,
                "dependencies": list(stage.dependencies),
                "started_at_utc": started_at,
                "completed_at_utc": self._now(),
                "wall_seconds": round(wall_seconds, 6),
                "reused": False,
                "reuse_count": 0,
                "execution_id": self.context.execution_id,
                "producer_execution_id": self.context.execution_id,
                "artifacts": [artifact.to_dict()],
                "metadata": {},
                "cache_rejection": cache_rejection,
                "error": None,
            }
            self.manifest["stages"][stage.stage_id] = record
            self._append_lineage(stage, (artifact,))
            self._update_progress(stage.stage_id, stage.stage_label, state="completed", reused=False)
            self._save_manifest(f"commit:{stage.stage_id}")
            self.context.emit(stage.stage_id, f"{stage.stage_label}: completed in {wall_seconds:.2f}s.")
            self.context.stage_boundary(stage.stage_id, "finished")
            return StageExecution(
                value=value,
                stage_id=stage.stage_id,
                stage_version=stage.stage_version,
                fingerprint=fingerprint,
                reused=False,
                wall_seconds=wall_seconds,
                artifacts=(artifact,),
            )
        except PipelineOwnershipLostError:
            # Ownership loss is a fencing event, not a pipeline outcome. The
            # revoked worker must not mutate even its control manifest after
            # another attempt can become active.
            raise
        except PipelineCancelledError as exc:
            self._record_stage_failure(
                stage_id=stage.stage_id,
                status=StageStatus.CANCELLED,
                started=started,
                error=exc,
            )
            raise
        except Exception as exc:
            self._record_stage_failure(
                stage_id=stage.stage_id,
                status=StageStatus.FAILED,
                started=started,
                error=exc,
            )
            raise

    def _check_resource_deadline(self, stage_id: str, started: float) -> None:
        plan = self.context.execution_plan
        contract = None if plan is None else plan.resource_contract
        if (
            contract is not None
            and contract.enforced
            and time.monotonic() - started >= contract.stage_deadline_seconds
        ):
            raise ResourceUnavailableError(f"{stage_id}: execution stage deadline exceeded.")

    def record_observed_stage(
        self,
        *,
        stage_id: str,
        stage_label: str,
        stage_version: str,
        fingerprint_payload: Any,
        wall_seconds: float,
        dependencies: tuple[str, ...] = (),
        metadata: dict[str, Any] | None = None,
        reused: bool = False,
    ) -> None:
        incomplete = [
            dependency
            for dependency in dependencies
            if self.manifest.get("stages", {}).get(dependency, {}).get("status")
            != StageStatus.COMPLETED.value
        ]
        if incomplete:
            raise StageDependencyError(
                f"Observed stage {stage_id!r} cannot be recorded before completed dependencies: "
                + ", ".join(incomplete)
            )
        fingerprint = stage_fingerprint(
            stage_id=stage_id,
            stage_version=stage_version,
            input_payload=fingerprint_payload,
            plan_payload=None
            if self.context.execution_plan is None
            else self.context.execution_plan.plan_hash,
        )
        self.manifest.setdefault("stages", {})[stage_id] = {
            "stage_id": stage_id,
            "stage_label": stage_label,
            "stage_version": stage_version,
            "status": StageStatus.COMPLETED.value,
            "fingerprint": fingerprint,
            "dependencies": list(dependencies),
            "started_at_utc": None,
            "completed_at_utc": self._now(),
            "wall_seconds": round(float(wall_seconds), 6),
            "reused": reused,
            "reuse_count": 1 if reused else 0,
            "execution_id": self.context.execution_id,
            "artifacts": [],
            "metadata": metadata or {},
            "error": None,
        }
        self._update_progress(stage_id, stage_label, state="completed", reused=reused)
        self._save_manifest(f"observe:{stage_id}")

    def complete_run(self) -> None:
        self.manifest["status"] = "completed"
        self.manifest["last_error"] = None
        self.manifest["completed_at_utc"] = self._now()
        self.manifest["progress"] = {
            "current_stage": "completed",
            "stage_label": "Completed",
            "state": "completed",
            "stage_progress": 1.0,
            "overall_progress": 1.0,
            "reused": False,
        }
        self._save_manifest("complete_run")

    def fail_run(self, error: BaseException) -> None:
        self.context.check_ownership(boundary="before_terminal_run_state")
        status = (
            "cancelled" if isinstance(error, PipelineCancelledError | KeyboardInterrupt) else "failed"
        )
        self.manifest["status"] = status
        self.manifest["last_error"] = f"{type(error).__name__}: {error}"
        self.manifest["completed_at_utc"] = self._now()
        progress = self.manifest.get("progress", {})
        self._update_progress(
            progress.get("current_stage", "pipeline"),
            progress.get("stage_label", "Pipeline"),
            state=status, reused=False,
        )
        self._save_manifest("fail_run")

    def stage_metrics(self) -> dict[str, Any]:
        return {
            stage_id: {
                "wall_seconds": record.get("wall_seconds", 0.0),
                "reused": bool(record.get("reused", False)),
                "status": record.get("status"),
                "fingerprint": record.get("fingerprint"),
            }
            for stage_id, record in self.manifest.get("stages", {}).items()
        }

    def _ensure_dependencies_completed(self, stage: JsonPipelineStage[Any, Any]) -> None:
        stages = self.manifest.get("stages", {})
        incomplete = [
            dependency
            for dependency in stage.dependencies
            if stages.get(dependency, {}).get("status") != StageStatus.COMPLETED.value
        ]
        if incomplete:
            raise StageDependencyError(
                f"Stage {stage.stage_id!r} cannot run before completed dependencies: " + ", ".join(incomplete)
            )

    def _record_pre_stage_cancellation(
        self,
        stage: JsonPipelineStage[Any, Any],
        error: PipelineCancelledError,
    ) -> None:
        error_text = f"{type(error).__name__}: {error}"
        self.manifest.setdefault("stages", {})[stage.stage_id] = {
            "stage_id": stage.stage_id,
            "stage_label": stage.stage_label,
            "stage_version": stage.stage_version,
            "status": StageStatus.CANCELLED.value,
            "fingerprint": None,
            "dependencies": list(stage.dependencies),
            "started_at_utc": None,
            "completed_at_utc": self._now(),
            "wall_seconds": 0.0,
            "reused": False,
            "reuse_count": 0,
            "execution_id": self.context.execution_id,
            "artifacts": [],
            "metadata": {"boundary": f"before:{stage.stage_id}"},
            "error": error_text,
        }
        self.manifest["status"] = "cancelled"
        self.manifest["last_error"] = error_text
        self.manifest["progress"] = {
            "current_stage": stage.stage_id,
            "stage_label": stage.stage_label,
            "state": "cancelled",
            "stage_progress": 0.0,
            "overall_progress": self._completed_weight(),
            "reused": False,
        }
        self._save_manifest(f"pre_stage_cancel:{stage.stage_id}")

    def _record_stage_failure(
        self,
        *,
        stage_id: str,
        status: StageStatus,
        started: float,
        error: Exception,
    ) -> None:
        record = self.manifest.get("stages", {}).get(stage_id, {})
        record.update(
            {
                "status": status.value,
                "completed_at_utc": self._now(),
                "wall_seconds": round(time.perf_counter() - started, 6),
                "error": f"{type(error).__name__}: {error}",
                "reused": False,
            }
        )
        self.manifest.setdefault("stages", {})[stage_id] = record
        self.manifest["last_error"] = record["error"]
        self.manifest["status"] = status.value
        self.manifest["completed_at_utc"] = self._now()
        self._update_progress(
            stage_id, record.get("stage_label", stage_id), state=status.value, reused=False,
        )
        self._save_manifest(f"stage_failure:{stage_id}")

    def _update_progress(
        self,
        stage_id: str,
        stage_label: str,
        *,
        state: str,
        reused: bool,
    ) -> None:
        stage_progress = 1.0 if state == "completed" else 0.0
        overall = self._completed_weight()
        self.manifest["progress"] = {
            "current_stage": stage_id,
            "stage_label": stage_label,
            "state": state,
            "stage_progress": stage_progress,
            "overall_progress": round(max(0.0, overall), 6),
            "reused": reused,
        }

    def _completed_weight(self) -> float:
        completed_weight = 0.0
        for completed_stage, record in self.manifest.get("stages", {}).items():
            if record.get("status") == StageStatus.COMPLETED.value:
                completed_weight += PIPELINE_STAGE_WEIGHTS.get(completed_stage, 0.0)
        return round(min(1.0, max(0.0, completed_weight)), 6)

    def _set_running(self, stage: JsonPipelineStage[Any, Any], fingerprint: str, started_at: str) -> None:
        self.manifest.setdefault("stages", {})[stage.stage_id] = {
            "stage_id": stage.stage_id,
            "stage_label": stage.stage_label,
            "stage_version": stage.stage_version,
            "status": StageStatus.RUNNING.value,
            "fingerprint": fingerprint,
            "dependencies": list(stage.dependencies),
            "started_at_utc": started_at,
            "completed_at_utc": None,
            "wall_seconds": 0.0,
            "reused": False,
            "reuse_count": 0,
            "execution_id": self.context.execution_id,
            "artifacts": [],
            "metadata": {},
            "error": None,
        }
        self._update_progress(stage.stage_id, stage.stage_label, state="running", reused=False)
        self._save_manifest(f"stage_running:{stage.stage_id}")

    def _save_manifest(self, boundary: str) -> None:
        """Fence every control-manifest mutation made by an active run."""

        self.context.check_ownership(boundary=f"before_manifest:{boundary}")
        self.manifest_store.save(self.manifest)
        self.context.check_ownership(boundary=f"after_manifest:{boundary}")

    def _persist_stage_artifact(
        self,
        stage: JsonPipelineStage[Any, OutputT],
        value: OutputT,
    ) -> ArtifactDescriptor:
        path = self.artifacts_directory / f"{stage.stage_id}.json"
        payload = {
            "stage_id": stage.stage_id,
            "stage_version": stage.stage_version,
            "artifact_schema_version": stage.artifact_schema_version,
            "value": stage.encode(value),
        }
        write_json(path, payload)
        return ArtifactDescriptor.from_path(
            key="primary",
            path=path,
            root=self.root_directory,
            sha256=hash_file(path),
            schema_version=stage.artifact_schema_version,
        )

    def _can_reuse(
        self,
        existing: dict[str, Any] | None,
        stage: JsonPipelineStage[Any, Any],
        fingerprint: str,
    ) -> bool:
        if not existing:
            return False
        if existing.get("status") != StageStatus.COMPLETED.value:
            return False
        if existing.get("stage_version") != stage.stage_version:
            return False
        if existing.get("fingerprint") != fingerprint:
            return False
        artifacts = existing.get("artifacts", [])
        return bool(artifacts) and all(
            self._artifact_valid(ArtifactDescriptor.from_dict(item)) for item in artifacts
        )

    def _artifact_valid(self, artifact: ArtifactDescriptor) -> bool:
        path = self.root_directory / artifact.path
        if not path.is_file():
            return False
        if path.stat().st_size != artifact.size_bytes:
            return False
        return hash_file(path) == artifact.sha256

    def _load_cached(
        self,
        stage: JsonPipelineStage[Any, OutputT],
        existing: dict[str, Any],
    ) -> tuple[OutputT, tuple[ArtifactDescriptor, ...]]:
        artifacts = tuple(ArtifactDescriptor.from_dict(item) for item in existing.get("artifacts", []))
        if not artifacts:
            raise StageArtifactCorruptionError(f"Stage {stage.stage_id} has no cache artifact.")
        artifact = artifacts[0]
        path = self.root_directory / artifact.path
        if not self._artifact_valid(artifact):
            raise StageArtifactCorruptionError(f"Stage artifact failed integrity validation: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StageArtifactCorruptionError(f"Cannot decode stage artifact: {path}") from exc
        if payload.get("stage_id") != stage.stage_id or payload.get("stage_version") != stage.stage_version:
            raise StageArtifactCorruptionError(f"Stage artifact identity mismatch: {path}")
        if payload.get("artifact_schema_version") != stage.artifact_schema_version:
            raise StageArtifactCorruptionError(f"Stage artifact schema mismatch: {path}")
        value_payload = payload.get("value")
        if not isinstance(value_payload, dict):
            raise StageArtifactCorruptionError(f"Stage artifact value is not an object: {path}")
        return stage.decode(value_payload), artifacts

    def _append_lineage(
        self,
        stage: JsonPipelineStage[Any, Any],
        artifacts: tuple[ArtifactDescriptor, ...],
    ) -> None:
        existing = {
            (
                item.get("parent_stage"),
                item.get("parent_artifact"),
                item.get("child_stage"),
                item.get("child_artifact"),
                item.get("parent_sha256"),
                item.get("child_sha256"),
            )
            for item in self.manifest.get("lineage", [])
        }
        parents: list[tuple[str, ArtifactDescriptor | None]] = []
        for dependency in stage.dependencies:
            record = self.manifest.get("stages", {}).get(dependency, {})
            descriptors = [ArtifactDescriptor.from_dict(item) for item in record.get("artifacts", [])]
            if descriptors:
                parents.extend((dependency, descriptor) for descriptor in descriptors)
            else:
                parents.append((dependency, None))

        if not parents:
            parents.append(("input", None))

        for parent_stage, parent in parents:
            for child in artifacts:
                edge = LineageEdge(
                    parent_stage=parent_stage,
                    parent_artifact=(
                        self.context.input_path.name
                        if parent_stage == "input"
                        else ("observed" if parent is None else parent.key)
                    ),
                    child_stage=stage.stage_id,
                    child_artifact=child.key,
                    parent_sha256=(
                        str(self.manifest.get("input_fingerprint") or "")
                        if parent_stage == "input"
                        else (None if parent is None else parent.sha256)
                    ),
                    child_sha256=child.sha256,
                    parent_path=(
                        self.context.input_path.name
                        if parent_stage == "input"
                        else (None if parent is None else parent.path)
                    ),
                    child_path=child.path,
                )
                key = (
                    edge.parent_stage,
                    edge.parent_artifact,
                    edge.child_stage,
                    edge.child_artifact,
                    edge.parent_sha256,
                    edge.child_sha256,
                )
                if key not in existing:
                    self.manifest.setdefault("lineage", []).append(edge.to_dict())
                    existing.add(key)

    @staticmethod
    def _now() -> str:
        from datetime import UTC, datetime

        return datetime.now(UTC).isoformat()
