from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import Any

from app.asr.failures import ResourceConfigurationError
from app.core.config import AppConfig, get_profile_definition
from app.core.models import HardwareResources, RuntimeSettings
from app.ml.residency import (
    PYANNOTE_DIARIZATION_ESTIMATED_MB,
    WHISPERX_ALIGNMENT_ESTIMATED_MB,
)

RESOURCE_POLICY_VERSION = "resource-admission-v2"


class ResourceAdmissionStatus(StrEnum):
    ADMITTED = "admitted"
    ADAPTED = "adapted"
    CONSERVATIVE = "conservative"
    CPU_FALLBACK = "cpu_fallback"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True)
class RuntimeMemoryEstimate:
    known: bool
    model_memory_mb: int | None
    runtime_overhead_mb: int | None
    asr_peak_mb: int | None
    enrichment_peak_mb: int | None
    pipeline_peak_mb: int | None
    headroom_mb: int | None
    required_vram_mb: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResourceAdmissionDecision:
    policy_version: str
    status: ResourceAdmissionStatus
    requested_runtime: RuntimeSettings
    effective_runtime: RuntimeSettings
    free_vram_mb: int | None
    total_vram_mb: int | None
    estimate: RuntimeMemoryEstimate
    reasons: tuple[str, ...]

    @property
    def adapted(self) -> bool:
        return self.requested_runtime != self.effective_runtime

    def runtime_overrides(self) -> dict[str, Any]:
        runtime = self.effective_runtime
        return {
            "model_size": runtime.model_size,
            "device": runtime.device,
            "compute_type": runtime.compute_type,
            "engine": runtime.engine,
            "batch_size": runtime.batch_size,
        }

    def evidence(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "status": self.status.value,
            "free_vram_mb": self.free_vram_mb,
            "total_vram_mb": self.total_vram_mb,
            "estimate": self.estimate.to_dict(),
            "requested_runtime": _runtime_identity(self.requested_runtime),
            "effective_runtime": _runtime_identity(self.effective_runtime),
            "reasons": list(self.reasons),
        }


class ResourceAdmissionPolicy:
    """Deterministic model admission and bounded post-OOM fallback policy."""

    _MODEL_MEMORY_MB = {
        "tiny": 650,
        "tiny.en": 650,
        "base": 800,
        "base.en": 800,
        "small": 1100,
        "small.en": 1100,
        "medium": 1800,
        "medium.en": 1800,
        "large": 3400,
        "large-v1": 3400,
        "large-v2": 3400,
        "large-v3": 3400,
        "large-v3-turbo": 2600,
        "turbo": 2600,
        "distil-large-v2": 2100,
        "distil-large-v3": 2100,
    }
    _COMPUTE_MULTIPLIER = {
        "float32": 1.80,
        "float16": 1.00,
        "bfloat16": 1.05,
        "int8_float16": 0.72,
        "int8_bfloat16": 0.76,
        "int8": 0.63,
        "auto": 1.00,
        "default": 1.00,
    }
    _GPU_COMPUTE_PREFERENCE = (
        "float16",
        "int8_float16",
        "int8_bfloat16",
        "int8",
        "auto",
    )
    _MODEL_FALLBACKS = {
        "large": ("medium", "small"),
        "large-v1": ("medium", "small"),
        "large-v2": ("medium", "small"),
        "large-v3": ("medium", "small"),
        "large-v3-turbo": ("medium", "small"),
        "turbo": ("medium", "small"),
        "distil-large-v2": ("medium", "small"),
        "distil-large-v3": ("medium", "small"),
        "medium": ("small",),
    }

    def __init__(
        self,
        *,
        enabled: bool = True,
        headroom_ratio: float = 0.15,
        minimum_headroom_mb: int = 512,
        conservative_unknown_vram: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.headroom_ratio = max(0.0, min(0.5, float(headroom_ratio)))
        self.minimum_headroom_mb = max(0, int(minimum_headroom_mb))
        self.conservative_unknown_vram = bool(conservative_unknown_vram)

    @classmethod
    def from_config(cls, config: AppConfig) -> ResourceAdmissionPolicy:
        return cls(
            enabled=config.resource_aware_runtime,
            headroom_ratio=config.resource_vram_headroom_ratio,
            minimum_headroom_mb=config.resource_vram_headroom_mb,
            conservative_unknown_vram=config.resource_unknown_vram_conservative,
        )

    def admit(
        self,
        runtime: RuntimeSettings,
        *,
        hardware: HardwareResources,
        config: AppConfig,
    ) -> ResourceAdmissionDecision:
        if not self.enabled or runtime.device != "cuda":
            return self._decision(
                requested=runtime,
                effective=runtime,
                hardware=hardware,
                status=(
                    ResourceAdmissionStatus.DISABLED
                    if not self.enabled
                    else ResourceAdmissionStatus.ADMITTED
                ),
                reasons=(
                    "Resource admission is disabled."
                    if not self.enabled
                    else "CPU execution does not require CUDA VRAM admission."
                ,),
                config=config,
            )

        estimate = self.estimate(runtime, hardware=hardware, config=config)
        free_mb = hardware.cuda_vram_free_mb
        if estimate.known and free_mb is not None and estimate.required_vram_mb is not None:
            if estimate.required_vram_mb <= free_mb:
                return self._decision(
                    requested=runtime,
                    effective=runtime,
                    hardware=hardware,
                    status=ResourceAdmissionStatus.ADMITTED,
                    reasons=(
                        f"Estimated VRAM requirement {estimate.required_vram_mb} MB fits "
                        f"within {free_mb} MB free VRAM.",
                    ),
                    config=config,
                )
            candidate = self._first_admissible_candidate(
                runtime,
                hardware=hardware,
                config=config,
            )
            if candidate is None:
                raise self._configuration_error(runtime, hardware, estimate)
            status = (
                ResourceAdmissionStatus.CPU_FALLBACK
                if candidate.device == "cpu"
                else ResourceAdmissionStatus.ADAPTED
            )
            effective_estimate = self.estimate(candidate, hardware=hardware, config=config)
            return ResourceAdmissionDecision(
                policy_version=RESOURCE_POLICY_VERSION,
                status=status,
                requested_runtime=runtime,
                effective_runtime=candidate,
                free_vram_mb=free_mb,
                total_vram_mb=hardware.cuda_vram_total_mb,
                estimate=effective_estimate,
                reasons=(
                    f"Requested runtime needs an estimated {estimate.required_vram_mb} MB but "
                    f"only {free_mb} MB VRAM is free.",
                    f"Selected safe runtime {_format_runtime(candidate)}.",
                ),
            )

        if not self.conservative_unknown_vram:
            return self._decision(
                requested=runtime,
                effective=runtime,
                hardware=hardware,
                status=ResourceAdmissionStatus.ADMITTED,
                reasons=("VRAM capacity is unknown; requested runtime was retained by policy.",),
                config=config,
            )

        conservative = self._conservative_unknown_candidate(runtime, hardware, config)
        return self._decision(
            requested=runtime,
            effective=conservative,
            hardware=hardware,
            status=(
                ResourceAdmissionStatus.CONSERVATIVE
                if conservative.device == "cuda"
                else ResourceAdmissionStatus.CPU_FALLBACK
            ),
            reasons=(
                "Free VRAM could not be measured; a conservative automatic runtime was selected.",
                f"Selected runtime {_format_runtime(conservative)}.",
            ),
            config=config,
        )

    def next_fallback(
        self,
        runtime: RuntimeSettings,
        *,
        hardware: HardwareResources,
        config: AppConfig,
    ) -> ResourceAdmissionDecision | None:
        """Return the next strictly safer runtime after a confirmed CUDA OOM."""

        if not self.enabled or runtime.device != "cuda":
            return None
        current_estimate = self.estimate(runtime, hardware=hardware, config=config)
        for candidate in self._candidate_ladder(runtime, hardware=hardware, config=config):
            if _runtime_identity(candidate) == _runtime_identity(runtime):
                continue
            candidate_estimate = self.estimate(candidate, hardware=hardware, config=config)
            if candidate.device == "cuda":
                if not candidate_estimate.known:
                    continue
                if (
                    current_estimate.required_vram_mb is not None
                    and candidate_estimate.required_vram_mb is not None
                    and candidate_estimate.required_vram_mb >= current_estimate.required_vram_mb
                ):
                    continue
            return ResourceAdmissionDecision(
                policy_version=RESOURCE_POLICY_VERSION,
                status=(
                    ResourceAdmissionStatus.CPU_FALLBACK
                    if candidate.device == "cpu"
                    else ResourceAdmissionStatus.ADAPTED
                ),
                requested_runtime=runtime,
                effective_runtime=candidate,
                free_vram_mb=hardware.cuda_vram_free_mb,
                total_vram_mb=hardware.cuda_vram_total_mb,
                estimate=candidate_estimate,
                reasons=(
                    "Confirmed CUDA memory exhaustion requires a new immutable run.",
                    f"Selected next bounded fallback {_format_runtime(candidate)}.",
                ),
            )
        return None

    def estimate(
        self,
        runtime: RuntimeSettings,
        *,
        hardware: HardwareResources,
        config: AppConfig | None = None,
    ) -> RuntimeMemoryEstimate:
        if runtime.device != "cuda":
            return RuntimeMemoryEstimate(True, 0, 0, 0, 0, 0, 0, 0)
        model_key = str(runtime.model_size).strip().lower()
        base = self._MODEL_MEMORY_MB.get(model_key)
        multiplier = self._COMPUTE_MULTIPLIER.get(str(runtime.compute_type).lower())
        if base is None or multiplier is None:
            return RuntimeMemoryEstimate(
                False,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        model_mb = int(round(base * multiplier))
        overhead_mb = (
            512 + 220 * max(1, int(runtime.batch_size))
            if runtime.engine == "batched"
            else 512
        )
        asr_peak_mb = model_mb + overhead_mb
        enrichment_candidates = [0]
        if config is not None and config.align_words:
            enrichment_candidates.append(WHISPERX_ALIGNMENT_ESTIMATED_MB)
        if config is not None and config.diarize:
            enrichment_candidates.append(PYANNOTE_DIARIZATION_ESTIMATED_MB)
        enrichment_peak_mb = max(enrichment_candidates)
        # Enrichment stages run after the ASR lease is released. The full plan
        # peak is therefore the maximum stage, not the unsafe sum of all models.
        pipeline_peak_mb = max(asr_peak_mb, enrichment_peak_mb)
        ratio_headroom = int(round((hardware.cuda_vram_total_mb or 0) * self.headroom_ratio))
        headroom_mb = max(self.minimum_headroom_mb, ratio_headroom)
        return RuntimeMemoryEstimate(
            known=True,
            model_memory_mb=model_mb,
            runtime_overhead_mb=overhead_mb,
            asr_peak_mb=asr_peak_mb,
            enrichment_peak_mb=enrichment_peak_mb,
            pipeline_peak_mb=pipeline_peak_mb,
            headroom_mb=headroom_mb,
            required_vram_mb=pipeline_peak_mb + headroom_mb,
        )

    @classmethod
    def model_residency_mb(cls, runtime: RuntimeSettings) -> int:
        """Return a conservative per-stage allocation used at load time."""

        model_key = str(runtime.model_size).strip().lower()
        base = cls._MODEL_MEMORY_MB.get(model_key, 3_400)
        multiplier = cls._COMPUTE_MULTIPLIER.get(
            str(runtime.compute_type).lower(),
            1.0,
        )
        model_mb = int(round(base * multiplier))
        overhead_mb = (
            512 + 220 * max(1, int(runtime.batch_size))
            if runtime.engine == "batched"
            else 512
        )
        return model_mb + overhead_mb

    def _first_admissible_candidate(
        self,
        runtime: RuntimeSettings,
        *,
        hardware: HardwareResources,
        config: AppConfig,
    ) -> RuntimeSettings | None:
        free_mb = hardware.cuda_vram_free_mb
        for candidate in self._candidate_ladder(runtime, hardware=hardware, config=config):
            estimate = self.estimate(candidate, hardware=hardware, config=config)
            if candidate.device == "cpu":
                return candidate
            if (
                estimate.known
                and free_mb is not None
                and estimate.required_vram_mb is not None
                and estimate.required_vram_mb <= free_mb
            ):
                return candidate
        return None

    def _candidate_ladder(
        self,
        runtime: RuntimeSettings,
        *,
        hardware: HardwareResources,
        config: AppConfig,
    ) -> tuple[RuntimeSettings, ...]:
        explicit = set(config.explicit_overrides)
        strict_model = "model_size" in explicit or (
            config.adaptive_strategy is None and config.profile != "auto"
        )
        candidates: list[RuntimeSettings] = []

        def add(candidate: RuntimeSettings) -> None:
            identity = _runtime_identity(candidate)
            if all(_runtime_identity(item) != identity for item in candidates):
                candidates.append(candidate)

        add(runtime)
        if "batch_size" not in explicit and runtime.engine == "batched":
            size = max(1, int(runtime.batch_size))
            while size > 1:
                size = max(1, size // 2)
                add(replace(runtime, batch_size=size))
        if "engine" not in explicit:
            standard_batch = runtime.batch_size if "batch_size" in explicit else 1
            add(replace(runtime, engine="standard", batch_size=standard_batch))

        supported_cuda = tuple(hardware.supported_compute_types.get("cuda", ()))
        if "compute_type" not in explicit:
            for compute in self._GPU_COMPUTE_PREFERENCE:
                if supported_cuda and compute not in supported_cuda:
                    continue
                add(replace(runtime, compute_type=compute, engine="standard", batch_size=1))

        if not strict_model:
            for model in self._MODEL_FALLBACKS.get(str(runtime.model_size).lower(), ()):
                compute_candidates = (
                    (runtime.compute_type,)
                    if "compute_type" in explicit
                    else tuple(
                        item
                        for item in self._GPU_COMPUTE_PREFERENCE
                        if not supported_cuda or item in supported_cuda
                    )
                )
                for compute in compute_candidates:
                    add(
                        replace(
                            runtime,
                            model_size=model,
                            compute_type=compute,
                            engine=(runtime.engine if "engine" in explicit else "standard"),
                            batch_size=(runtime.batch_size if "batch_size" in explicit else 1),
                        )
                    )

        if "device" not in explicit:
            profile = get_profile_definition(runtime.profile_name)
            cpu_model = runtime.model_size if strict_model else profile.cpu_model_size
            supported_cpu = tuple(hardware.supported_compute_types.get("cpu", ()))
            cpu_compute = "int8" if not supported_cpu or "int8" in supported_cpu else "auto"
            add(
                replace(
                    runtime,
                    model_size=cpu_model,
                    device="cpu",
                    compute_type=cpu_compute,
                    engine="standard",
                    batch_size=1,
                )
            )
        return tuple(candidates)

    def _conservative_unknown_candidate(
        self,
        runtime: RuntimeSettings,
        hardware: HardwareResources,
        config: AppConfig,
    ) -> RuntimeSettings:
        explicit = set(config.explicit_overrides)
        candidate = runtime
        if "engine" not in explicit:
            candidate = replace(candidate, engine="standard")
        if "batch_size" not in explicit:
            candidate = replace(candidate, batch_size=1)
        if "compute_type" not in explicit:
            supported = tuple(hardware.supported_compute_types.get("cuda", ()))
            for compute in ("int8_float16", "int8", "float16", "auto"):
                if not supported or compute in supported:
                    candidate = replace(candidate, compute_type=compute)
                    break
        return candidate

    def _decision(
        self,
        *,
        requested: RuntimeSettings,
        effective: RuntimeSettings,
        hardware: HardwareResources,
        status: ResourceAdmissionStatus,
        reasons: tuple[str, ...],
        config: AppConfig,
    ) -> ResourceAdmissionDecision:
        return ResourceAdmissionDecision(
            policy_version=RESOURCE_POLICY_VERSION,
            status=status,
            requested_runtime=requested,
            effective_runtime=effective,
            free_vram_mb=hardware.cuda_vram_free_mb,
            total_vram_mb=hardware.cuda_vram_total_mb,
            estimate=self.estimate(effective, hardware=hardware, config=config),
            reasons=reasons,
        )

    @staticmethod
    def _configuration_error(
        runtime: RuntimeSettings,
        hardware: HardwareResources,
        estimate: RuntimeMemoryEstimate,
    ) -> ResourceConfigurationError:
        return ResourceConfigurationError(
            "The requested ASR runtime cannot be admitted safely: "
            f"{_format_runtime(runtime)} needs approximately {estimate.required_vram_mb} MB, "
            f"but only {hardware.cuda_vram_free_mb} MB VRAM is free. "
            "Choose a smaller model, a memory-efficient compute type, a smaller batch, or CPU."
        )


def apply_resource_runtime(config: AppConfig, runtime: RuntimeSettings) -> AppConfig:
    """Bind the admitted runtime to the effective per-run configuration."""

    return replace(
        config,
        model_size=runtime.model_size,
        device=runtime.device,
        compute_type=runtime.compute_type,
        engine=runtime.engine,
        batch_size=runtime.batch_size,
    )


def _runtime_identity(runtime: RuntimeSettings) -> dict[str, Any]:
    return {
        "profile": runtime.profile_name,
        "model_size": runtime.model_size,
        "device": runtime.device,
        "compute_type": runtime.compute_type,
        "engine": runtime.engine,
        "batch_size": int(runtime.batch_size),
    }


def _format_runtime(runtime: RuntimeSettings) -> str:
    values = _runtime_identity(runtime)
    return (
        f"{values['model_size']}/{values['device']}/{values['compute_type']}/"
        f"{values['engine']}/batch={values['batch_size']}"
    )
