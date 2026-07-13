from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.core.config import AppConfig, TranscriptionStrategy
from app.core.models import AudioQualityReport, HardwareResources


@dataclass(frozen=True, slots=True)
class AdaptiveProfileThresholds:
    """Routing thresholds for adaptive profile selection."""

    short_audio_seconds: float = 5 * 60
    realtime_max_auto_seconds: float = 3 * 60
    long_audio_seconds: float = 60 * 60
    gpu_batch_min_seconds: float = 10 * 60
    high_silence_ratio: float = 0.65
    low_speech_ratio: float = 0.35
    realtime_min_speech_ratio: float = 0.45
    realtime_max_speech_ratio: float = 0.88
    low_snr_db: float = 10.0
    medium_snr_db: float = 16.0
    realtime_min_snr_db: float = 14.0
    small_gpu_vram_mb: int = 5500


class AdaptiveProfileSelector:
    """Pure heuristic selector for adaptive transcription strategies.

    The selector does not touch files, models, or FFmpeg. It receives a complete
    context snapshot and returns a TranscriptionStrategy that can be applied to
    AppConfig later by the pipeline. This separation keeps the logic easy to
    test and prevents cyclic imports.
    """

    HIGH_RISK_LEVELS = {"high", "needs_review"}
    MEDIUM_RISK_LEVELS = {"medium", "unknown"}

    def __init__(self, thresholds: AdaptiveProfileThresholds | None = None) -> None:
        self.thresholds = thresholds or AdaptiveProfileThresholds()

    def select(
        self,
        *,
        config: AppConfig,
        audio_quality: AudioQualityReport,
        hardware: HardwareResources,
    ) -> TranscriptionStrategy:
        """Build an adaptive strategy from audio quality and hardware context."""

        duration = float(audio_quality.duration_seconds or 0.0)
        reasons: list[str] = []
        updates: dict[str, Any] = {}

        high_audio_risk = self._has_high_audio_risk(audio_quality)
        medium_audio_risk = self._has_medium_audio_risk(audio_quality)
        cuda_available = bool(hardware.cuda_available)
        small_gpu = self._has_small_gpu(hardware)
        realtime_clean = self._is_realtime_auto_candidate(audio_quality, duration_seconds=duration)

        selected_profile = self._select_profile(
            duration_seconds=duration,
            cuda_available=cuda_available,
            small_gpu=small_gpu,
            high_audio_risk=high_audio_risk,
            medium_audio_risk=medium_audio_risk,
            realtime_clean=realtime_clean,
            reasons=reasons,
        )

        if high_audio_risk:
            updates.update(self._high_risk_updates())
            reasons.append("Audio risk is high, enabling preparation, stricter VAD, and confidence retry.")
        elif medium_audio_risk:
            updates.update(self._medium_risk_updates())
            reasons.append("Audio risk is moderate, enabling safe audio preparation.")

        if cuda_available and selected_profile == "balanced_batch":
            updates.setdefault("engine", "batched")
            updates.setdefault("batch_size", 8 if not small_gpu else 4)
            reasons.append("CUDA is available, using batched inference for better throughput.")

        if selected_profile == "realtime_quality":
            updates.setdefault("beam_size", 1)
            updates.setdefault("best_of", 1)
            updates.setdefault("condition_on_previous_text", False)
            updates.setdefault("confidence_retry", False)
            updates.setdefault("confidence_retry_max_segments", 0)
            updates.setdefault("realtime_quality_cascade", True)
            updates.setdefault("realtime_in_memory_chunks", True)
            updates.setdefault("realtime_target_rtf", 0.85)
            updates.setdefault("realtime_primary_beam_size", 1)
            updates.setdefault("realtime_primary_best_of", 1)
            updates.setdefault("realtime_max_orchestrator_retries_per_job", 2)
            updates.setdefault("realtime_max_orchestrator_retries_per_chunk", 1)
            updates.setdefault("realtime_retry_only_danger", True)
            updates.setdefault("realtime_confidence_retry_budget", 0)
            updates.setdefault("realtime_compact_chunking", True)
            reasons.append(
                "Short low-risk file detected, using realtime quality cascade v2 with strict retry budget."
            )

        if selected_profile == "long_cpu":
            updates.setdefault("chunk_length_seconds", 1200)
            updates.setdefault("chunk_overlap_seconds", 2)
            updates.setdefault(
                "confidence_retry_max_segments",
                3 if high_audio_risk else config.confidence_retry_max_segments,
            )
            reasons.append("Long CPU job detected, using larger chunks and conservative retry limits.")

        if duration < self.thresholds.short_audio_seconds and high_audio_risk:
            updates.setdefault("beam_size", 5)
            updates.setdefault("best_of", 5)
            reasons.append("Short noisy file can afford a quality-oriented beam search.")

        if not reasons:
            reasons.append("Default balanced strategy selected.")

        return TranscriptionStrategy(
            requested_profile=config.profile,
            selected_profile=selected_profile,
            reason=reasons[0],
            reasons=tuple(reasons),
            updates=updates,
            explicit_overrides=config.explicit_overrides,
        )

    def _select_profile(
        self,
        *,
        duration_seconds: float,
        cuda_available: bool,
        small_gpu: bool,
        high_audio_risk: bool,
        medium_audio_risk: bool,
        realtime_clean: bool,
        reasons: list[str],
    ) -> str:
        if duration_seconds >= self.thresholds.long_audio_seconds:
            if cuda_available and not small_gpu:
                reasons.append("Long file with CUDA detected, selecting balanced_batch.")
                return "balanced_batch"
            reasons.append("Long file on CPU or small GPU detected, selecting long_cpu.")
            return "long_cpu"

        if duration_seconds < self.thresholds.short_audio_seconds:
            if high_audio_risk:
                reasons.append("Short file with high audio risk detected, selecting max_quality.")
                return "max_quality"
            if realtime_clean:
                reasons.append(
                    "Short clean low-risk file detected, selecting realtime_quality for strict-budget fast decoding."
                )
                return "realtime_quality"
            reasons.append("Short file is not clean enough for realtime auto mode, selecting balanced.")
            return "balanced"

        if cuda_available and not small_gpu and duration_seconds >= self.thresholds.gpu_batch_min_seconds:
            reasons.append("Medium/long file with CUDA detected, selecting balanced_batch.")
            return "balanced_batch"

        if high_audio_risk:
            reasons.append("High audio risk detected, selecting balanced with enhanced safeguards.")
            return "balanced"

        if medium_audio_risk:
            reasons.append("Moderate audio risk detected, selecting balanced.")
            return "balanced"

        reasons.append("General-purpose audio detected, selecting balanced.")
        return "balanced"

    def _is_realtime_auto_candidate(
        self, audio_quality: AudioQualityReport, *, duration_seconds: float
    ) -> bool:
        """Allow auto→realtime_quality only for clearly safe short audio.

        Realtime mode is a latency profile, not a universal quality profile.
        Keep balanced as the default for uncertain audio so the faster mode does
        not surprise users with lower quality on noisy or language-unstable files.
        """

        if duration_seconds <= 0 or duration_seconds > self.thresholds.realtime_max_auto_seconds:
            return False
        if self._has_high_audio_risk(audio_quality) or self._has_medium_audio_risk(audio_quality):
            return False
        if audio_quality.risk_level != "low":
            return False
        speech_ratio = audio_quality.speech_ratio
        if speech_ratio is None:
            return False
        if not (
            self.thresholds.realtime_min_speech_ratio
            <= speech_ratio
            <= self.thresholds.realtime_max_speech_ratio
        ):
            return False
        if (
            audio_quality.estimated_snr_db is not None
            and audio_quality.estimated_snr_db < self.thresholds.realtime_min_snr_db
        ):
            return False
        return not (audio_quality.clipping_risk or audio_quality.low_volume_risk)

    def _has_high_audio_risk(self, audio_quality: AudioQualityReport) -> bool:
        if audio_quality.risk_level in self.HIGH_RISK_LEVELS:
            return True

        if (
            audio_quality.silence_ratio is not None
            and audio_quality.silence_ratio >= self.thresholds.high_silence_ratio
        ):
            return True

        if (
            audio_quality.speech_ratio is not None
            and audio_quality.speech_ratio <= self.thresholds.low_speech_ratio
        ):
            return True

        if (
            audio_quality.estimated_snr_db is not None
            and audio_quality.estimated_snr_db < self.thresholds.low_snr_db
        ):
            return True

        return bool(audio_quality.clipping_risk and audio_quality.low_volume_risk)

    def _has_medium_audio_risk(self, audio_quality: AudioQualityReport) -> bool:
        if self._has_high_audio_risk(audio_quality):
            return False

        if audio_quality.risk_level in self.MEDIUM_RISK_LEVELS:
            return True

        if audio_quality.silence_ratio is not None and audio_quality.silence_ratio >= 0.45:
            return True

        if (
            audio_quality.estimated_snr_db is not None
            and audio_quality.estimated_snr_db < self.thresholds.medium_snr_db
        ):
            return True

        return bool(audio_quality.clipping_risk or audio_quality.low_volume_risk)

    def _has_small_gpu(self, hardware: HardwareResources) -> bool:
        if not hardware.cuda_available:
            return False

        if hardware.cuda_vram_total_mb is None:
            return False

        return hardware.cuda_vram_total_mb < self.thresholds.small_gpu_vram_mb

    @staticmethod
    def _high_risk_updates() -> dict[str, Any]:
        return {
            "smart_audio_prep": True,
            "audio_enhance": True,
            "normalize_audio": True,
            "confidence_retry": True,
            "confidence_retry_max_segments": 8,
            "vad_filter": True,
            "vad_threshold": 0.55,
            "vad_min_silence_duration_ms": 350,
            "vad_min_speech_duration_ms": 180,
            "vad_max_speech_duration_s": 30.0,
            "vad_speech_pad_ms": 500,
        }

    @staticmethod
    def _medium_risk_updates() -> dict[str, Any]:
        return {
            "smart_audio_prep": True,
            "normalize_audio": True,
            "vad_filter": True,
            "vad_threshold": 0.5,
            "vad_min_silence_duration_ms": 450,
        }
