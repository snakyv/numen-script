from __future__ import annotations

import platform as platform_module
from dataclasses import dataclass
from pathlib import Path

from app.core.models import AudioQualityReport, HardwareResources


@dataclass(frozen=True, slots=True)
class AudioFacts:
    """Measured input properties used by the execution planner.

    This object intentionally contains observations only. It must not encode
    decisions such as which model, VAD owner, or repair policy should be used.
    """

    duration_seconds: float
    file_size_bytes: int
    container: str | None
    codec: str | None
    sample_rate: int | None
    channels: int | None
    bit_rate: int | None
    mean_volume_db: float | None
    peak_volume_db: float | None
    peak_to_mean_db: float | None
    clipping_detected: bool
    low_volume_detected: bool
    silence_ratio: float | None
    speech_ratio: float | None
    speech_window_count: int | None
    longest_speech_window_seconds: float | None
    risk_level: str
    probe_warnings: tuple[str, ...]

    @classmethod
    def from_quality_report(cls, input_path: Path, report: AudioQualityReport) -> AudioFacts:
        try:
            file_size_bytes = input_path.stat().st_size
        except OSError:
            file_size_bytes = 0

        # ``estimated_snr_db`` is retained by the legacy result contract, but the
        # current probe computes peak - mean volume. That is a level-dynamic-range
        # proxy, not signal-to-noise ratio, so the planning domain names it
        # accurately and never treats it as a measured SNR.
        peak_to_mean_db = None
        if report.mean_volume_db is not None and report.peak_volume_db is not None:
            peak_to_mean_db = round(max(0.0, report.peak_volume_db - report.mean_volume_db), 3)

        return cls(
            duration_seconds=max(0.0, float(report.duration_seconds or 0.0)),
            file_size_bytes=max(0, int(file_size_bytes)),
            container=report.format_name,
            codec=report.codec_name,
            sample_rate=report.sample_rate,
            channels=report.channels,
            bit_rate=report.bit_rate,
            mean_volume_db=report.mean_volume_db,
            peak_volume_db=report.peak_volume_db,
            peak_to_mean_db=peak_to_mean_db,
            clipping_detected=bool(report.clipping_risk),
            low_volume_detected=bool(report.low_volume_risk),
            silence_ratio=report.silence_ratio,
            speech_ratio=report.speech_ratio,
            speech_window_count=None,
            longest_speech_window_seconds=None,
            risk_level=str(report.risk_level or "unknown"),
            probe_warnings=tuple(str(item) for item in report.recommendations),
        )


@dataclass(frozen=True, slots=True)
class HardwareFacts:
    """Immutable worker hardware snapshot captured before model loading."""

    platform: str
    cpu_count: int
    available_ram_bytes: int | None
    cuda_available: bool
    cuda_device_count: int
    cuda_device_name: str | None
    total_vram_bytes: int | None
    free_vram_bytes: int | None
    supported_compute_types: tuple[tuple[str, tuple[str, ...]], ...]
    available_models: tuple[str, ...] = ()

    @classmethod
    def from_resources(cls, resources: HardwareResources) -> HardwareFacts:
        compute_types = tuple(
            sorted(
                (
                    str(device),
                    tuple(sorted(str(value) for value in values)),
                )
                for device, values in resources.supported_compute_types.items()
            )
        )
        return cls(
            platform=platform_module.platform(),
            cpu_count=max(1, int(resources.cpu_count or 1)),
            available_ram_bytes=resources.available_ram_bytes,
            cuda_available=bool(resources.cuda_available),
            cuda_device_count=max(0, int(resources.cuda_device_count or 0)),
            cuda_device_name=resources.cuda_name,
            total_vram_bytes=_megabytes_to_bytes(resources.cuda_vram_total_mb),
            free_vram_bytes=_megabytes_to_bytes(resources.cuda_vram_free_mb),
            supported_compute_types=compute_types,
        )

    def compute_types_for(self, device: str) -> tuple[str, ...]:
        normalized = str(device).strip().lower()
        for name, values in self.supported_compute_types:
            if name == normalized:
                return values
        return ()


def _megabytes_to_bytes(value: int | None) -> int | None:
    return None if value is None else max(0, int(value)) * 1024 * 1024
