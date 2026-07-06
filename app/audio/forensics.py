from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.audio.backends.base import AudioEnhancer, EnhancementRequest, EnhancementResult
from app.audio.backends.deepfilter_backend import DeepFilterBackend
from app.audio.backends.ffmpeg_backend import FFmpegBackend
from app.core.models import AudioQualityReport
from app.media.probe import analyze_audio_quality, get_media_duration_seconds

BackendName = Literal["auto", "ffmpeg", "deepfilter", "none"]


@dataclass(slots=True)
class ForensicsDecision:
    """Decision produced before an enhancement backend is executed."""

    requested_backend: str
    selected_backend: str
    reason: str
    neural_requested: bool
    risk_level: str
    pre_snr: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ForensicsResult:
    """Result consumed by media.preprocessor and exported in telemetry."""

    output_path: Path | None
    backend_used: str
    decision_reason: str
    processing_seconds: float
    filters: list[str] = field(default_factory=list)
    pre_snr: float | None = None
    post_snr: float | None = None
    fallback_used: bool = False
    error: str | None = None
    backend_result: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.output_path is not None and self.output_path.exists()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_path"] = None if self.output_path is None else str(self.output_path)
        return data


class ForensicsDecisionEngine:
    """Smart audio enhancement router with zero-crash fallback.

    The engine keeps neural denoise optional. It only routes to neural backends
    when the caller enabled neural_audio_enhance and audio risk justifies the
    extra work. Low-risk audio remains on deterministic FFmpeg preparation.
    """

    def __init__(self, *, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self._ffmpeg = FFmpegBackend()
        self._deepfilter = DeepFilterBackend()

    def run(
        self,
        *,
        input_path: Path,
        output_path: Path,
        sample_rate: int,
        filters: list[str],
        source_quality: AudioQualityReport | None,
        neural_audio_enhance: bool,
        backend: str = "auto",
    ) -> ForensicsResult:
        started = time.perf_counter()
        decision = self._decide(
            source_quality=source_quality,
            neural_audio_enhance=neural_audio_enhance,
            backend=backend,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        primary_request = EnhancementRequest(
            input_path=input_path,
            output_path=output_path,
            sample_rate=sample_rate,
            filters=filters,
            source_quality=source_quality,
        )

        primary = self._backend_by_name(decision.selected_backend)
        primary_result = primary.enhance(primary_request)
        if primary_result.success and primary_result.output_path is not None:
            post_snr = self._estimate_post_snr(primary_result.output_path)
            return ForensicsResult(
                output_path=primary_result.output_path,
                backend_used=primary_result.backend_name,
                decision_reason=decision.reason,
                processing_seconds=time.perf_counter() - started,
                filters=list(primary_result.filters),
                pre_snr=decision.pre_snr,
                post_snr=post_snr,
                fallback_used=False,
                error=None,
                backend_result=primary_result.to_dict(),
            )

        # Zero-crash fallback: any neural/backend failure becomes FFmpeg.
        fallback_output = output_path
        fallback_request = EnhancementRequest(
            input_path=input_path,
            output_path=fallback_output,
            sample_rate=sample_rate,
            filters=filters,
            source_quality=source_quality,
        )
        fallback_result = self._ffmpeg.enhance(fallback_request)
        combined_error = primary_result.error

        if fallback_result.success and fallback_result.output_path is not None:
            self.logger.warning(
                "Audio forensics fallback: backend=%s failed (%s); using ffmpeg.",
                primary_result.backend_name,
                combined_error,
            )
            return ForensicsResult(
                output_path=fallback_result.output_path,
                backend_used=fallback_result.backend_name,
                decision_reason=f"{decision.reason}; fallback_to_ffmpeg_after_{primary_result.backend_name}_failure",
                processing_seconds=time.perf_counter() - started,
                filters=list(fallback_result.filters),
                pre_snr=decision.pre_snr,
                post_snr=self._estimate_post_snr(fallback_result.output_path),
                fallback_used=True,
                error=combined_error,
                backend_result={
                    "primary": primary_result.to_dict(),
                    "fallback": fallback_result.to_dict(),
                },
            )

        return ForensicsResult(
            output_path=None,
            backend_used=f"{primary_result.backend_name}->ffmpeg_failed",
            decision_reason=f"{decision.reason}; fallback_failed",
            processing_seconds=time.perf_counter() - started,
            filters=list(filters),
            pre_snr=decision.pre_snr,
            post_snr=None,
            fallback_used=True,
            error=f"primary={primary_result.error}; fallback={fallback_result.error}",
            backend_result={
                "primary": primary_result.to_dict(),
                "fallback": fallback_result.to_dict(),
            },
        )

    def _decide(
        self,
        *,
        source_quality: AudioQualityReport | None,
        neural_audio_enhance: bool,
        backend: str,
    ) -> ForensicsDecision:
        normalized_backend = (backend or "auto").strip().lower()
        if normalized_backend not in {"auto", "ffmpeg", "deepfilter", "none"}:
            normalized_backend = "auto"

        risk = "unknown" if source_quality is None else source_quality.risk_level
        pre_snr = None if source_quality is None else source_quality.estimated_snr_db
        risk_allows_neural = risk in {"medium", "high"} or (pre_snr is not None and pre_snr < 12.0)

        if normalized_backend == "none":
            return ForensicsDecision(normalized_backend, "ffmpeg", "backend=none maps to safe ffmpeg preparation", False, risk, pre_snr)
        if normalized_backend == "ffmpeg":
            return ForensicsDecision(normalized_backend, "ffmpeg", "explicit ffmpeg backend", neural_audio_enhance, risk, pre_snr)
        if normalized_backend == "deepfilter":
            return ForensicsDecision(normalized_backend, "deepfilter", "explicit deepfilter backend", True, risk, pre_snr)
        if not neural_audio_enhance:
            return ForensicsDecision(normalized_backend, "ffmpeg", "neural enhancement disabled", False, risk, pre_snr)
        if not risk_allows_neural:
            return ForensicsDecision(
                normalized_backend,
                "ffmpeg",
                f"audio risk is {risk}; neural enhancement skipped",
                True,
                risk,
                pre_snr,
            )
        if not self._deepfilter.is_available():
            return ForensicsDecision(
                normalized_backend,
                "deepfilter",
                f"audio risk is {risk}; deepfilter requested but may fallback if unavailable",
                True,
                risk,
                pre_snr,
            )
        return ForensicsDecision(
            normalized_backend,
            "deepfilter",
            f"audio risk is {risk}; neural enhancement selected",
            True,
            risk,
            pre_snr,
        )

    def _backend_by_name(self, name: str) -> AudioEnhancer:
        match name:
            case "deepfilter":
                return self._deepfilter
            case _:
                return self._ffmpeg

    def _estimate_post_snr(self, output_path: Path) -> float | None:
        try:
            duration = get_media_duration_seconds(output_path)
            return analyze_audio_quality(output_path, duration).estimated_snr_db
        except Exception:
            return None
