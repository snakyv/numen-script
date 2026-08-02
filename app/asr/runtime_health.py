from __future__ import annotations

import importlib
import importlib.metadata
import logging
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.asr.failures import ResourceConfigurationError
from app.asr.model_source import (
    FasterWhisperModelSource,
    public_model_identifier,
    resolve_faster_whisper_model_source,
)
from app.asr.resource_policy import ResourceAdmissionPolicy
from app.core.config import AppConfig
from app.core.models import HardwareResources, RuntimeSettings
from app.core.runtime import (
    RuntimeResolutionError,
    detect_runtime_resources,
    resolve_runtime_settings,
)
from app.media.probe import get_binary_version


class RuntimeCheckStatus(StrEnum):
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"
    DEFERRED = "deferred"
    DISABLED = "disabled"


class RuntimeIssueKind(StrEnum):
    DEPENDENCY = "dependency"
    CONFIGURATION = "configuration"
    CAPABILITY = "capability"


@dataclass(frozen=True, slots=True)
class RuntimeCheck:
    name: str
    status: RuntimeCheckStatus
    code: str
    message: str
    kind: RuntimeIssueKind = RuntimeIssueKind.CAPABILITY
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.status == RuntimeCheckStatus.FAILED

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "code": self.code,
            "message": self.message,
            "kind": self.kind.value,
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class RuntimeHealthReport:
    enabled: bool
    strict: bool
    ready: bool
    exit_code: int
    checked_at: str
    checks: tuple[RuntimeCheck, ...]
    hardware: Mapping[str, Any]
    effective_runtime: Mapping[str, Any] | None
    model_source: Mapping[str, Any] | None

    @property
    def status(self) -> str:
        if not self.enabled:
            return "disabled"
        return "available" if self.ready else "unavailable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ready": self.ready,
            "enabled": self.enabled,
            "strict": self.strict,
            "checked_at": self.checked_at,
            "exit_code": self.exit_code,
            "checks": [check.to_dict() for check in self.checks],
            "hardware": dict(self.hardware),
            "effective_runtime": (
                None if self.effective_runtime is None else dict(self.effective_runtime)
            ),
            "model_source": (
                None if self.model_source is None else dict(self.model_source)
            ),
        }


BinaryProbe = Callable[[str], str]
ModuleLoader = Callable[[str], Any]
HardwareDetector = Callable[[logging.Logger | None], HardwareResources]
ModelSourceResolver = Callable[[str], FasterWhisperModelSource]
DatabaseProbe = Callable[[Path], bool]


class RuntimeHealthProbe:
    """Build a cached, non-invasive ASR capability report.

    The basic probe imports runtime libraries and executes FFmpeg version
    commands, but it never downloads model weights and never constructs a
    ``WhisperModel``. Heavy validation belongs to ``ModelLifecycleService``.
    """

    def __init__(
        self,
        *,
        binary_probe: BinaryProbe = get_binary_version,
        module_loader: ModuleLoader = importlib.import_module,
        hardware_detector: HardwareDetector = detect_runtime_resources,
        model_source_resolver: ModelSourceResolver = resolve_faster_whisper_model_source,
        database_probe: DatabaseProbe | None = None,
    ) -> None:
        self._binary_probe = binary_probe
        self._module_loader = module_loader
        self._hardware_detector = hardware_detector
        self._model_source_resolver = model_source_resolver
        self._database_probe = database_probe or _database_path_is_usable

    def run(
        self,
        config: AppConfig,
        logger: logging.Logger | None = None,
    ) -> RuntimeHealthReport:
        checked_at = datetime.now(UTC).isoformat()
        if not config.asr_preflight_enabled:
            disabled = RuntimeCheck(
                name="asr_preflight",
                status=RuntimeCheckStatus.DISABLED,
                code="asr_preflight_disabled",
                message="ASR runtime preflight is disabled by configuration.",
            )
            return RuntimeHealthReport(
                enabled=False,
                strict=config.asr_preflight_strict,
                ready=True,
                exit_code=0,
                checked_at=checked_at,
                checks=(disabled,),
                hardware={},
                effective_runtime=None,
                model_source=None,
            )

        checks: list[RuntimeCheck] = []
        checks.append(self._check_python())

        try:
            config.validate()
        except (TypeError, ValueError) as exc:
            checks.append(
                RuntimeCheck(
                    name="configuration",
                    status=RuntimeCheckStatus.FAILED,
                    code="invalid_runtime_configuration",
                    message=_safe_configuration_message(exc),
                    kind=RuntimeIssueKind.CONFIGURATION,
                )
            )
        else:
            checks.append(
                RuntimeCheck(
                    name="configuration",
                    status=RuntimeCheckStatus.PASSED,
                    code="runtime_configuration_valid",
                    message="Runtime configuration is valid.",
                    kind=RuntimeIssueKind.CONFIGURATION,
                )
            )

        for binary in ("ffmpeg", "ffprobe"):
            checks.append(self._check_binary(binary))

        faster_whisper_ok, faster_whisper_check = self._check_module(
            "faster_whisper",
            distribution="faster-whisper",
        )
        checks.append(faster_whisper_check)
        ctranslate_ok, ctranslate_check = self._check_module(
            "ctranslate2",
            distribution="ctranslate2",
        )
        checks.append(ctranslate_check)

        hardware: HardwareResources | None = None
        if ctranslate_ok:
            try:
                hardware = self._hardware_detector(logger)
            except Exception:
                checks.append(
                    RuntimeCheck(
                        name="hardware",
                        status=RuntimeCheckStatus.FAILED,
                        code="hardware_probe_failed",
                        message="CTranslate2 hardware capabilities could not be inspected.",
                        kind=RuntimeIssueKind.DEPENDENCY,
                    )
                )
            else:
                checks.extend(_hardware_checks(config, hardware))

        if self._database_probe(config.job_db_path):
            checks.append(
                RuntimeCheck(
                    name="job_database",
                    status=RuntimeCheckStatus.PASSED,
                    code="job_database_path_usable",
                    message="The durable job database location is usable.",
                    kind=RuntimeIssueKind.CONFIGURATION,
                )
            )
        else:
            checks.append(
                RuntimeCheck(
                    name="job_database",
                    status=RuntimeCheckStatus.FAILED,
                    code="job_database_path_unusable",
                    message="The durable job database location is not writable.",
                    kind=RuntimeIssueKind.CONFIGURATION,
                )
            )

        runtime: RuntimeSettings | None = None
        source: FasterWhisperModelSource | None = None
        if hardware is not None and faster_whisper_ok:
            runtime, runtime_checks = self._resolve_runtime(config, hardware, logger)
            checks.extend(runtime_checks)
            if runtime is not None:
                source, source_checks = self._resolve_model_source(config, runtime)
                checks.extend(source_checks)

        failed = [check for check in checks if check.failed]
        exit_code = _exit_code_for_checks(failed)
        return RuntimeHealthReport(
            enabled=True,
            strict=config.asr_preflight_strict,
            ready=not failed,
            exit_code=exit_code,
            checked_at=checked_at,
            checks=tuple(checks),
            hardware={} if hardware is None else _public_hardware(hardware),
            effective_runtime=None if runtime is None else _runtime_identity(runtime),
            model_source=(
                None
                if source is None or runtime is None
                else source.public_identity(requested_model=runtime.model_size)
            ),
        )

    @staticmethod
    def _check_python() -> RuntimeCheck:
        supported = sys.version_info >= (3, 12)
        return RuntimeCheck(
            name="python",
            status=(
                RuntimeCheckStatus.PASSED if supported else RuntimeCheckStatus.FAILED
            ),
            code="python_supported" if supported else "python_unsupported",
            message=(
                f"Python {sys.version_info.major}.{sys.version_info.minor} is supported."
                if supported
                else "Python 3.12 or newer is required."
            ),
            kind=RuntimeIssueKind.DEPENDENCY,
            details={
                "version": (
                    f"{sys.version_info.major}.{sys.version_info.minor}."
                    f"{sys.version_info.micro}"
                ),
                "bits": 64 if sys.maxsize > 2**32 else 32,
            },
        )

    def _check_binary(self, name: str) -> RuntimeCheck:
        try:
            version = self._binary_probe(name)
        except Exception:
            return RuntimeCheck(
                name=name,
                status=RuntimeCheckStatus.FAILED,
                code=f"{name}_unavailable",
                message=f"{name} is missing or cannot be executed.",
                kind=RuntimeIssueKind.DEPENDENCY,
            )
        return RuntimeCheck(
            name=name,
            status=RuntimeCheckStatus.PASSED,
            code=f"{name}_available",
            message=f"{name} is available.",
            kind=RuntimeIssueKind.DEPENDENCY,
            details={"version": version},
        )

    def _check_module(
        self,
        module_name: str,
        *,
        distribution: str,
    ) -> tuple[bool, RuntimeCheck]:
        try:
            module = self._module_loader(module_name)
        except Exception:
            return False, RuntimeCheck(
                name=module_name,
                status=RuntimeCheckStatus.FAILED,
                code=f"{module_name}_unavailable",
                message=(
                    f"{distribution} is not importable. Install the production dependencies."
                ),
                kind=RuntimeIssueKind.DEPENDENCY,
            )

        version = getattr(module, "__version__", None) or _distribution_version(
            distribution
        )
        return True, RuntimeCheck(
            name=module_name,
            status=RuntimeCheckStatus.PASSED,
            code=f"{module_name}_available",
            message=f"{distribution} is importable.",
            kind=RuntimeIssueKind.DEPENDENCY,
            details={"version": None if version is None else str(version)},
        )

    @staticmethod
    def _resolve_runtime(
        config: AppConfig,
        hardware: HardwareResources,
        logger: logging.Logger | None,
    ) -> tuple[RuntimeSettings | None, list[RuntimeCheck]]:
        checks: list[RuntimeCheck] = []
        requested_device = config.device or "auto"
        requested_compute = config.compute_type
        selected_device = (
            "cuda"
            if requested_device == "auto" and hardware.cuda_available
            else "cpu"
            if requested_device == "auto"
            else requested_device
        )
        supported = set(hardware.supported_compute_types.get(selected_device, ()))
        if (
            requested_compute
            and requested_compute not in {"auto", "default"}
            and supported
            and requested_compute not in supported
        ):
            checks.append(
                RuntimeCheck(
                    name="compute_type",
                    status=RuntimeCheckStatus.FAILED,
                    code="compute_type_unsupported",
                    message=(
                        "The configured compute type is not supported by the selected device."
                    ),
                    kind=RuntimeIssueKind.CONFIGURATION,
                    details={
                        "device": selected_device,
                        "supported": sorted(supported),
                    },
                )
            )

        try:
            requested = resolve_runtime_settings(config, logger, resources=hardware)
            decision = ResourceAdmissionPolicy.from_config(config).admit(
                requested,
                hardware=hardware,
                config=config,
            )
        except RuntimeResolutionError:
            checks.append(
                RuntimeCheck(
                    name="runtime",
                    status=RuntimeCheckStatus.FAILED,
                    code="runtime_resolution_failed",
                    message="The configured ASR device cannot be resolved on this machine.",
                    kind=RuntimeIssueKind.CONFIGURATION,
                )
            )
            return None, checks
        except ResourceConfigurationError as exc:
            checks.append(
                RuntimeCheck(
                    name="resource_admission",
                    status=RuntimeCheckStatus.FAILED,
                    code="resource_admission_failed",
                    message=_safe_resource_message(exc),
                    kind=RuntimeIssueKind.CONFIGURATION,
                )
            )
            return None, checks
        except Exception:
            if logger is not None:
                logger.exception("Unexpected ASR runtime resolution failure")
            checks.append(
                RuntimeCheck(
                    name="runtime",
                    status=RuntimeCheckStatus.FAILED,
                    code="runtime_probe_failed",
                    message="The ASR runtime could not be inspected.",
                    kind=RuntimeIssueKind.DEPENDENCY,
                )
            )
            return None, checks

        effective = decision.effective_runtime
        checks.append(
            RuntimeCheck(
                name="runtime",
                status=(
                    RuntimeCheckStatus.WARNING
                    if decision.adapted
                    else RuntimeCheckStatus.PASSED
                ),
                code=(
                    "runtime_adapted"
                    if decision.adapted
                    else "runtime_resolved"
                ),
                message=(
                    "Resource admission selected a safer effective ASR runtime."
                    if decision.adapted
                    else "The effective ASR runtime is supported."
                ),
                details=_runtime_identity(effective),
            )
        )
        if config.profile == "auto" and config.model_size is None:
            checks.append(
                RuntimeCheck(
                    name="model_selection",
                    status=RuntimeCheckStatus.DEFERRED,
                    code="adaptive_model_selection_deferred",
                    message=(
                        "The final model remains deferred until the uploaded media is analyzed."
                    ),
                    details={"provisional_model": effective.model_size},
                )
            )
        return effective, checks

    def _resolve_model_source(
        self,
        config: AppConfig,
        runtime: RuntimeSettings,
    ) -> tuple[FasterWhisperModelSource | None, list[RuntimeCheck]]:
        try:
            source = self._model_source_resolver(runtime.model_size)
        except (OSError, ValueError):
            return None, [
                RuntimeCheck(
                    name="model_source",
                    status=RuntimeCheckStatus.FAILED,
                    code="model_source_invalid",
                    message=(
                        "The configured local model directory is missing, invalid, or a symlink."
                    ),
                    kind=RuntimeIssueKind.CONFIGURATION,
                )
            ]

        checks: list[RuntimeCheck] = []
        if source.local_path is not None:
            required = (source.local_path / "model.bin", source.local_path / "config.json")
            if not all(path.is_file() for path in required):
                checks.append(
                    RuntimeCheck(
                        name="model_source",
                        status=RuntimeCheckStatus.FAILED,
                        code="local_model_incomplete",
                        message=(
                            "The local CTranslate2 model is missing model.bin or config.json."
                        ),
                        kind=RuntimeIssueKind.CONFIGURATION,
                    )
                )
            else:
                checks.append(
                    RuntimeCheck(
                        name="model_source",
                        status=RuntimeCheckStatus.PASSED,
                        code="local_model_available",
                        message="The configured local CTranslate2 model is available.",
                    )
                )
        else:
            checks.append(
                RuntimeCheck(
                    name="model_source",
                    status=RuntimeCheckStatus.PASSED,
                    code="hub_model_resolved",
                    message=(
                        "The Hub model identifier is resolved; remote availability is checked only "
                        "by deep doctor or model preparation."
                    ),
                )
            )

        public = source.public_identity(requested_model=runtime.model_size)
        if not bool(public["revision_pinned"]):
            checks.append(
                RuntimeCheck(
                    name="model_revision",
                    status=RuntimeCheckStatus.WARNING,
                    code="model_revision_not_pinned",
                    message=(
                        "The model revision is not immutable; normal transcription is allowed but "
                        "release evidence will not be reproducible."
                    ),
                )
            )
        else:
            checks.append(
                RuntimeCheck(
                    name="model_revision",
                    status=RuntimeCheckStatus.PASSED,
                    code="model_revision_pinned",
                    message="The model revision is immutable.",
                )
            )

        if not any(check.failed for check in checks):
            checks.append(
                RuntimeCheck(
                    name="model_load",
                    status=RuntimeCheckStatus.DEFERRED,
                    code="model_load_deferred",
                    message=(
                        "Model download and native construction are deferred to deep doctor, "
                        "explicit preparation, or the first matching job."
                    ),
                )
            )

        if config.asr_model_preload and config.profile == "auto" and config.model_size is None:
            checks.append(
                RuntimeCheck(
                    name="model_preload",
                    status=RuntimeCheckStatus.FAILED,
                    code="model_preload_ambiguous",
                    message=(
                        "ASR_MODEL_PRELOAD requires an explicit MODEL_SIZE when PROFILE=auto."
                    ),
                    kind=RuntimeIssueKind.CONFIGURATION,
                )
            )
        return source, checks


def _hardware_checks(
    config: AppConfig,
    hardware: HardwareResources,
) -> list[RuntimeCheck]:
    checks: list[RuntimeCheck] = []
    cpu_types = sorted(hardware.supported_compute_types.get("cpu", ()))
    if cpu_types:
        checks.append(
            RuntimeCheck(
                name="cpu_runtime",
                status=RuntimeCheckStatus.PASSED,
                code="cpu_runtime_available",
                message="CTranslate2 CPU execution is available.",
                details={"compute_types": cpu_types},
            )
        )
    else:
        checks.append(
            RuntimeCheck(
                name="cpu_runtime",
                status=RuntimeCheckStatus.FAILED,
                code="cpu_runtime_unavailable",
                message="CTranslate2 did not report a usable CPU compute type.",
                kind=RuntimeIssueKind.DEPENDENCY,
            )
        )

    if hardware.cuda_available:
        checks.append(
            RuntimeCheck(
                name="cuda_runtime",
                status=RuntimeCheckStatus.PASSED,
                code="cuda_runtime_available",
                message="CTranslate2 can see at least one CUDA device.",
                details={
                    "device_count": hardware.cuda_device_count,
                    "compute_types": sorted(
                        hardware.supported_compute_types.get("cuda", ())
                    ),
                },
            )
        )
    elif config.device == "cuda":
        checks.append(
            RuntimeCheck(
                name="cuda_runtime",
                status=RuntimeCheckStatus.FAILED,
                code="cuda_runtime_unavailable",
                message="CUDA was explicitly requested but CTranslate2 cannot see a CUDA device.",
                kind=RuntimeIssueKind.CONFIGURATION,
            )
        )
    else:
        checks.append(
            RuntimeCheck(
                name="cuda_runtime",
                status=RuntimeCheckStatus.WARNING,
                code="cuda_runtime_not_detected",
                message="CUDA is unavailable; the automatic runtime can use CPU.",
            )
        )
    return checks


def _database_path_is_usable(path: Path) -> bool:
    try:
        candidate = path.expanduser()
        if candidate.exists():
            return candidate.is_file() and os.access(candidate, os.R_OK | os.W_OK)
        parent = candidate.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        return parent.is_dir() and os.access(parent, os.W_OK)
    except OSError:
        return False


def _distribution_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _safe_configuration_message(exc: BaseException) -> str:
    message = str(exc).strip()
    if message and not any(token in message.lower() for token in ("path", "token", "secret")):
        return message[:300]
    return "The runtime configuration is invalid."


def _safe_resource_message(exc: BaseException) -> str:
    message = str(exc).strip()
    if message.startswith("The requested ASR runtime cannot be admitted safely:"):
        return message[:500]
    return "The requested ASR runtime cannot be admitted safely on this machine."


def _exit_code_for_checks(checks: list[RuntimeCheck]) -> int:
    if any(check.kind == RuntimeIssueKind.DEPENDENCY for check in checks):
        return 3
    if checks:
        return 2
    return 0


def _runtime_identity(runtime: RuntimeSettings) -> dict[str, Any]:
    return {
        "profile": runtime.profile_name,
        "model": public_model_identifier(runtime.model_size),
        "device": runtime.device,
        "compute_type": runtime.compute_type,
        "engine": runtime.engine,
        "batch_size": runtime.batch_size,
    }


def _public_hardware(hardware: HardwareResources) -> dict[str, Any]:
    return {
        "cpu_count": hardware.cpu_count,
        "available_ram_bytes": hardware.available_ram_bytes,
        "cuda_available": hardware.cuda_available,
        "cuda_device_count": hardware.cuda_device_count,
        "cuda_name": hardware.cuda_name,
        "cuda_vram_total_mb": hardware.cuda_vram_total_mb,
        "cuda_vram_free_mb": hardware.cuda_vram_free_mb,
        "supported_compute_types": {
            key: list(values)
            for key, values in hardware.supported_compute_types.items()
        },
    }


__all__ = [
    "RuntimeCheck",
    "RuntimeCheckStatus",
    "RuntimeHealthProbe",
    "RuntimeHealthReport",
    "RuntimeIssueKind",
]
