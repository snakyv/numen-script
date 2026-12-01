from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from app.core.resource_manager import release_torch_memory
from app.media.decoder import remove_directory_silent
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError
from app.pipeline.executor import PipelineExecutor
from app.storage.manifest import ManifestStore, now_utc_iso


class PipelineRunLifecycle(AbstractContextManager):
    """Finalize every run boundary without weakening ownership fencing.

    The two JSON files are individually atomic, not a cross-file transaction.
    Secondary persistence failures are logged without replacing the primary error.
    A revoked owner never writes terminal state, including during cancellation.
    """

    def __init__(self, transcriber: Any) -> None:
        self.transcriber = transcriber
        self.executor: PipelineExecutor | None = None
        self.temporary_directory: Path | None = None
        self.store: ManifestStore | None = None
        self.manifest: dict[str, Any] | None = None

    def bind_manifest(self, store: ManifestStore, manifest: dict[str, Any]) -> None:
        self.store = store
        self.manifest = manifest

    def __enter__(self) -> PipelineRunLifecycle:
        return self

    def __exit__(self, exc_type, error, traceback) -> bool:
        try:
            if error is not None and not isinstance(error, PipelineOwnershipLostError):
                self._record_failure(error)
        finally:
            try:
                self.transcriber.close()
            except Exception as cleanup_error:
                if error is None:
                    self._record_failure(cleanup_error)
                    raise
                self.transcriber.logger.exception("Model cleanup failed after pipeline error")
            finally:
                if self.temporary_directory is not None:
                    remove_directory_silent(self.temporary_directory)
                release_torch_memory(self.transcriber.logger, reason="pipeline_finished")
        return False

    def _record_failure(self, error: BaseException) -> None:
        cancelled = isinstance(error, PipelineCancelledError | KeyboardInterrupt)
        status = "cancelled" if cancelled else "failed"
        if self.executor is not None:
            self.executor.context.check_ownership(boundary="before_run_failure")
            try:
                self.executor.fail_run(error)
            except PipelineOwnershipLostError:
                raise
            except Exception:
                self.transcriber.logger.exception("Could not persist terminal pipeline manifest")
        if self.store is None or self.manifest is None:
            return
        if self.executor is not None:
            self.executor.context.check_ownership(boundary="before_legacy_run_failure")
        self.manifest["status"] = status
        self.manifest["last_error"] = f"{type(error).__name__}: {error}"
        self.manifest["completed_at_utc"] = now_utc_iso()
        self.manifest.pop("final_files", None)
        for chunk in self.manifest.get("chunks", []):
            if chunk.get("status") == "running":
                chunk["status"] = status
                chunk["error"] = self.manifest["last_error"]
        try:
            self.store.save(self.manifest)
        except Exception:
            self.transcriber.logger.exception("Could not persist terminal transcription manifest")
