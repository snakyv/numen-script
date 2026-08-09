"""Process-local ownership primitives for heavyweight ML models."""

from app.ml.residency import (
    PYANNOTE_DIARIZATION_ESTIMATED_MB,
    WHISPERX_ALIGNMENT_ESTIMATED_MB,
    CudaProcessGuard,
    GpuSlotUnavailableError,
    ModelAdmissionError,
    ModelLease,
    ModelResidencyManager,
    ModelSpec,
    ResidencySnapshot,
    configure_global_model_residency,
    get_global_model_residency,
)

__all__ = [
    "PYANNOTE_DIARIZATION_ESTIMATED_MB",
    "WHISPERX_ALIGNMENT_ESTIMATED_MB",
    "CudaProcessGuard",
    "GpuSlotUnavailableError",
    "ModelAdmissionError",
    "ModelLease",
    "ModelResidencyManager",
    "ModelSpec",
    "ResidencySnapshot",
    "configure_global_model_residency",
    "get_global_model_residency",
]
