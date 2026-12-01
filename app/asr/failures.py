from __future__ import annotations

from collections.abc import Iterator

from app.core.exceptions import ASRError
from app.core.resource_contract import ResourceUnavailableError
from app.ml.residency import GpuSlotUnavailableError, ModelAdmissionError


class ASRRuntimeFailure(ASRError):
    """Typed, sanitized ASR failure suitable for durable run decisions."""

    error_code = "asr_runtime_failure"
    resource_fallback_eligible = False

    def __init__(self, message: str) -> None:
        super().__init__(message)


class CudaOutOfMemoryError(ASRRuntimeFailure):
    error_code = "cuda_out_of_memory"
    resource_fallback_eligible = True


class HostMemoryExhaustedError(ASRRuntimeFailure):
    error_code = "host_memory_exhausted"


class CudaRuntimeUnavailableError(ASRRuntimeFailure):
    error_code = "cuda_runtime_unavailable"


class ModelLoadError(ASRRuntimeFailure):
    error_code = "model_load_failed"


class ModelSourceUnavailableError(ModelLoadError):
    error_code = "model_source_unavailable"


class ResourceConfigurationError(ASRRuntimeFailure):
    error_code = "resource_configuration_unsupported"


class ExecutionResourceFailure(ASRRuntimeFailure):
    """An explicit execution contract denial must never select a cheaper runtime."""

    error_code = "resource_unavailable"


class InferenceResourceExhaustedError(ASRRuntimeFailure):
    """Resource exhaustion observed while materializing an ASR iterator."""

    error_code = "inference_resource_exhausted"
    resource_fallback_eligible = True

    def __init__(self, message: str, *, resource_code: str) -> None:
        super().__init__(message)
        self.resource_code = str(resource_code)


_CUDA_OOM_MARKERS = (
    "cuda out of memory",
    "cuda_error_out_of_memory",
    "cuda error: out of memory",
    "cuda failed with error out of memory",
    "failed to allocate memory on device",
    "failed to allocate cuda memory",
    "cuda allocator",
)
_CUDA_RUNTIME_MARKERS = (
    "cuda driver version is insufficient",
    "cuda runtime",
    "cudnn",
    "cublas",
    "cudart",
    "invalid device ordinal",
    "no cuda-capable device",
)
_HOST_MEMORY_MARKERS = (
    "std::bad_alloc",
    "cannot allocate memory",
    "failed to allocate host memory",
    "not enough memory resources",
)


def classify_asr_failure(exc: BaseException) -> ASRRuntimeFailure | None:
    """Classify known resource failures without treating unknown errors as retryable.

    Native CUDA/CTranslate2 exceptions are commonly wrapped one or more times.
    Inspect the complete cause/context graph while preserving a fail-closed
    default: an unknown ``out of memory`` string is not enough to trigger a GPU
    fallback unless it carries an explicit CUDA/device marker.
    """

    chain = tuple(_exception_chain(exc))
    for item in chain:
        if isinstance(item, ResourceUnavailableError):
            return ExecutionResourceFailure(str(item))
    typed_failure: ASRRuntimeFailure | None = None
    for item in chain:
        if isinstance(item, GpuSlotUnavailableError):
            return CudaRuntimeUnavailableError(str(item))
        if isinstance(item, ModelAdmissionError):
            return ResourceConfigurationError(str(item))
        if isinstance(item, ASRRuntimeFailure):
            typed_failure = typed_failure or item
            if item.resource_fallback_eligible or isinstance(
                item,
                CudaRuntimeUnavailableError | HostMemoryExhaustedError | ModelSourceUnavailableError,
            ):
                return item
        if isinstance(item, MemoryError):
            return HostMemoryExhaustedError(
                "The ASR runtime exhausted available system memory."
            )

    normalized = " | ".join(
        f"{type(item).__name__}: {item}".lower() for item in chain
    )
    cuda_scoped_oom = "out of memory" in normalized and any(
        marker in normalized for marker in ("cuda", "cudnn", "cublas", "gpu device")
    )
    if cuda_scoped_oom or any(marker in normalized for marker in _CUDA_OOM_MARKERS):
        return CudaOutOfMemoryError(
            "CUDA ran out of memory while executing the transcription plan."
        )
    if any(marker in normalized for marker in _HOST_MEMORY_MARKERS):
        return HostMemoryExhaustedError(
            "The ASR runtime exhausted available system memory."
        )
    if any(marker in normalized for marker in _CUDA_RUNTIME_MARKERS):
        return CudaRuntimeUnavailableError(
            "The configured CUDA runtime is unavailable or incompatible."
        )
    return typed_failure


def classify_model_load_failure(exc: BaseException) -> ASRRuntimeFailure:
    # These transports are optional in the lightweight environment, and the
    # Hub client has used different HTTP libraries across supported versions.
    source_errors = {
        ("httpx", "HTTPError"),
        ("httpx2", "HTTPError"),
        ("requests", "RequestException"),
        ("huggingface_hub", "HfHubHTTPError"),
        ("huggingface_hub", "LocalEntryNotFoundError"),
        ("huggingface_hub", "OfflineModeIsEnabled"),
    }
    for cause in _exception_chain(exc):
        if any(
            (base.__module__.partition(".")[0], base.__name__) in source_errors
            for base in type(cause).__mro__
        ):
            return ModelSourceUnavailableError(
                "Could not access the faster-whisper model. Check access to Hugging Face "
                "and your proxy settings, or configure a local model."
            )
    return classify_asr_failure(exc) or ModelLoadError(
        "The configured faster-whisper model could not be loaded."
    )


def failure_code(exc: BaseException) -> str:
    classified = classify_asr_failure(exc)
    return classified.error_code if classified is not None else type(exc).__name__


def public_failure_message(exc: BaseException) -> str:
    classified = classify_asr_failure(exc)
    return str(classified) if classified is not None else str(exc)


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    pending = [exc]
    visited: set[int] = set()
    while pending:
        current = pending.pop(0)
        identity = id(current)
        if identity in visited:
            continue
        visited.add(identity)
        yield current
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
