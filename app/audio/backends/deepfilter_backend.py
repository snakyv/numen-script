from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

from app.audio.backends.base import AudioEnhancer, EnhancementRequest, EnhancementResult
from app.audio.backends.ffmpeg_backend import FFmpegBackend


def _cleanup_accelerators() -> None:
    """Release optional accelerator memory without making torch mandatory."""

    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        # Cleanup must never break the ASR pipeline.
        pass


class DeepFilterBackend(AudioEnhancer):
    """Optional DeepFilterNet speech enhancement backend.

    DeepFilterNet is intentionally imported lazily. If the package is missing,
    incompatible, or fails at runtime, the decision engine catches the failure
    and falls back to FFmpegBackend. This keeps the production pipeline zero-crash.
    """

    name = "deepfilter"

    def __init__(self) -> None:
        self._available: bool | None = None
        self._availability_error: str | None = None

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import df.enhance  # type: ignore  # noqa: F401

            self._available = True
            self._availability_error = None
        except Exception as exc:
            self._available = False
            self._availability_error = str(exc)
        return self._available

    @property
    def availability_error(self) -> str | None:
        self.is_available()
        return self._availability_error

    def enhance(self, request: EnhancementRequest) -> EnhancementResult:
        started = time.perf_counter()
        request.output_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.is_available():
            return EnhancementResult(
                success=False,
                backend_name=self.name,
                output_path=None,
                processing_seconds=time.perf_counter() - started,
                filters=list(request.filters),
                pre_snr=None if request.source_quality is None else request.source_quality.estimated_snr_db,
                error=self._availability_error or "DeepFilterNet backend is not available.",
            )

        try:
            from df.enhance import enhance, init_df, load_audio, save_audio  # type: ignore

            model, df_state, _ = init_df()
            # DeepFilterNet expects its own preferred tensor format. load_audio
            # handles decoding/resampling; a final FFmpeg normalization pass
            # guarantees mono PCM WAV at the exact ASR sample rate.
            audio, _sr = load_audio(str(request.input_path), sr=request.sample_rate)
            enhanced = enhance(model, df_state, audio)

            raw_output_path = request.output_path.with_name(f"{request.output_path.stem}.deepfilter_raw.wav")
            save_audio(str(raw_output_path), enhanced, request.sample_rate)

            ffmpeg_result = FFmpegBackend().enhance(
                EnhancementRequest(
                    input_path=raw_output_path,
                    output_path=request.output_path,
                    sample_rate=request.sample_rate,
                    filters=request.filters,
                    source_quality=request.source_quality,
                )
            )
            try:
                raw_output_path.unlink(missing_ok=True)
            except Exception:
                pass

            success = ffmpeg_result.success and request.output_path.exists() and request.output_path.stat().st_size > 0
            return EnhancementResult(
                success=success,
                backend_name=self.name,
                output_path=request.output_path if success else None,
                processing_seconds=time.perf_counter() - started,
                filters=list(request.filters),
                pre_snr=None if request.source_quality is None else request.source_quality.estimated_snr_db,
                error=None if success else (ffmpeg_result.error or "DeepFilterNet did not produce an output file."),
                metadata={"sample_rate": request.sample_rate, "post_filter_backend": "ffmpeg"},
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
        finally:
            # Important before Whisper model allocation/inference.
            try:
                del model  # type: ignore[name-defined]
            except Exception:
                pass
            try:
                del enhanced  # type: ignore[name-defined]
            except Exception:
                pass
            try:
                del audio  # type: ignore[name-defined]
            except Exception:
                pass
            _cleanup_accelerators()
