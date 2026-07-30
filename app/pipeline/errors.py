from __future__ import annotations


class PipelineStageError(RuntimeError):
    """Base error raised by the typed stage runtime."""


class PipelineCancelledError(PipelineStageError):
    """Raised when cancellation is observed between atomic stage boundaries."""


class PipelineOwnershipLostError(PipelineCancelledError):
    """Raised when a durable worker no longer owns the active run."""


class StageValidationError(PipelineStageError):
    """Raised when a stage produces an invalid output."""


class StageArtifactCorruptionError(PipelineStageError):
    """Raised when a cached stage artifact fails integrity validation."""


class StageDependencyError(PipelineStageError):
    """Raised when the declared stage graph is invalid."""
