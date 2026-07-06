from __future__ import annotations

import time
from pathlib import Path

from app.audio.backends.base import AudioEnhancer, EnhancementRequest, EnhancementResult
from app.media.probe import run_command


class FFmpegBackend(AudioEnhancer):
    """Deterministic FFmpeg enhancement backend.

    This backend is always the safe fallback. It normalizes the audio shape for
    ASR: mono PCM WAV at the configured sample rate, with the conservative
    filter chain selected by the preprocessor/decision engine.
    """

    name = "ffmpeg"

    def is_available(self) -> bool:
        return True

    def enhance(self, request: EnhancementRequest) -> EnhancementResult:
        started = time.perf_counter()
        request.output_path.parent.mkdir(parents=True, exist_ok=True)

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(request.input_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(request.sample_rate),
        ]
        if request.filters:
            command.extend(["-af", ",".join(request.filters)])
        command.extend(["-c:a", "pcm_s16le", "-y", str(request.output_path)])

        try:
            run_command(command)
            success = request.output_path.exists() and request.output_path.stat().st_size > 0
            return EnhancementResult(
                success=success,
                backend_name=self.name,
                output_path=request.output_path if success else None,
                processing_seconds=time.perf_counter() - started,
                filters=list(request.filters),
                pre_snr=None if request.source_quality is None else request.source_quality.estimated_snr_db,
                error=None if success else "FFmpeg did not produce an output file.",
            )
        except Exception as exc:
            return EnhancementResult(
                success=False,
                backend_name=self.name,
                output_path=None,
                processing_seconds=time.perf_counter() - started,
                filters=list(request.filters),
                pre_snr=None if request.source_quality is None else request.source_quality.estimated_snr_db,
                error=str(exc),
            )
