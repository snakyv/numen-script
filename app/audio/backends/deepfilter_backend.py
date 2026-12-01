from __future__ import annotations

import gc
import time
from collections.abc import Callable
from contextlib import suppress

from app.audio.backends.base import AudioEnhancer, EnhancementRequest, EnhancementResult
from app.audio.backends.ffmpeg_backend import FFmpegBackend
from app.core.resource_contract import ResourceUnavailableError
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError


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

    def __init__(
        self, *, allocation_check: Callable[[str, int], None] | None = None,
        strict_resource_admission: bool = False,
    ) -> None:
        self._allocation_check = allocation_check
        self._strict_resource_admission = strict_resource_admission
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
            self._raise_if_resource_exhausted(exc)
            self._available = False
            self._availability_error = str(exc)
        return self._available

    def _raise_if_resource_exhausted(self, exc: Exception) -> None:
        if not self._strict_resource_admission:
            return
        from app.asr.failures import classify_asr_failure

        failure = classify_asr_failure(exc)
        if isinstance(exc, MemoryError) or (
            failure is not None and failure.error_code in {
                "host_memory_exhausted", "cuda_out_of_memory", "inference_resource_exhausted",
            }
        ):
            raise ResourceUnavailableError("Neural enhancement exceeded available resources.") from exc

    @property
    def availability_error(self) -> str | None:
        self.is_available()
        return self._availability_error

    def enhance(self, request: EnhancementRequest) -> EnhancementResult:
        started = time.perf_counter()
        request.output_path.parent.mkdir(parents=True, exist_ok=True)

        if self._allocation_check is not None:
            self._allocation_check("import", 0)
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

        raw_output_path = None
        try:
            if self._allocation_check is not None:
                self._allocation_check("model", 0)
            from df.enhance import enhance, init_df, load_audio, save_audio  # type: ignore

            model, df_state, _ = init_df()
            # DeepFilterNet expects its own preferred tensor format. load_audio
            # handles decoding/resampling; a final FFmpeg normalization pass
            # guarantees mono PCM WAV at the exact ASR sample rate.
            # Use the neural model's native rate (normally 48 kHz), not the
            # ASR output rate. Resampling belongs to the final FFmpeg pass.
            model_sample_rate = int(df_state.sr())
            if model_sample_rate <= 0:
                raise ValueError("DeepFilterNet returned an invalid sample rate.")
            if self._allocation_check is not None:
                self._allocation_check("waveform", model_sample_rate)
            audio, _sr = load_audio(str(request.input_path), sr=model_sample_rate)
            if int(_sr) != model_sample_rate:
                raise ValueError("DeepFilterNet decoded audio at an unexpected sample rate.")
            enhanced = enhance(model, df_state, audio)

            raw_output_path = request.output_path.with_name(f"{request.output_path.stem}.deepfilter_raw.wav")
            save_audio(str(raw_output_path), enhanced, model_sample_rate)

            ffmpeg_result = FFmpegBackend().enhance(
                EnhancementRequest(
                    input_path=raw_output_path,
                    output_path=request.output_path,
                    sample_rate=request.sample_rate,
                    filters=request.filters,
                    source_quality=request.source_quality,
                )
            )
            with suppress(Exception):
                raw_output_path.unlink(missing_ok=True)

            success = (
                ffmpeg_result.success
                and request.output_path.exists()
                and request.output_path.stat().st_size > 0
            )
            return EnhancementResult(
                success=success,
                backend_name=self.name,
                output_path=request.output_path if success else None,
                processing_seconds=time.perf_counter() - started,
                filters=list(request.filters),
                pre_snr=None if request.source_quality is None else request.source_quality.estimated_snr_db,
                error=None
                if success
                else (ffmpeg_result.error or "DeepFilterNet did not produce an output file."),
                metadata={"sample_rate": request.sample_rate, "model_sample_rate": model_sample_rate, "post_filter_backend": "ffmpeg"},
            )
        except (ResourceUnavailableError, PipelineCancelledError, PipelineOwnershipLostError):
            raise
        except Exception as exc:
            self._raise_if_resource_exhausted(exc)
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
            if raw_output_path is not None:
                with suppress(OSError):
                    raw_output_path.unlink(missing_ok=True)
            # Important before Whisper model allocation/inference.
            with suppress(Exception):
                del model  # type: ignore[name-defined]
            with suppress(Exception):
                del enhanced  # type: ignore[name-defined]
            with suppress(Exception):
                del audio  # type: ignore[name-defined]
            _cleanup_accelerators()
