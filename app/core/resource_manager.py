from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from typing import Iterator


def release_torch_memory(logger: logging.Logger | None = None, *, reason: str | None = None) -> None:
    """Best-effort cleanup hook for long-running local ML workers.

    CTranslate2/faster-whisper and pyannote own native memory outside Python's
    garbage collector. `gc.collect()` cannot force those allocators to return all
    memory to the OS, but it does promptly release dead Python references before
    the next heavy tensor allocation. When torch/CUDA is present, emptying the
    CUDA cache also reduces allocator fragmentation between jobs and between
    ASR/diarization/alignment stages.
    """

    try:
        gc.collect()
    except Exception:
        pass

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                # ipc_collect is not available/meaningful on all CUDA builds.
                pass
    except Exception as exc:
        if logger is not None:
            suffix = f" ({reason})" if reason else ""
            logger.debug("Torch memory cleanup skipped%s: %s", suffix, exc)


@contextmanager
def heavy_allocation_guard(logger: logging.Logger | None = None, *, reason: str) -> Iterator[None]:
    """Run cleanup before and after a heavy ML allocation/inference section."""

    release_torch_memory(logger, reason=f"before {reason}")
    try:
        yield
    finally:
        release_torch_memory(logger, reason=f"after {reason}")
