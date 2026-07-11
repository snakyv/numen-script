from __future__ import annotations

import csv
import time
from pathlib import Path

from app.core.config import AppConfig
from app.core.pipeline import LocalTranscriber
from app.evaluation.metrics import calculate_cer, calculate_wer
from app.media.file_utils import iter_media_files
from app.ui.logger import setup_logger


def run_legacy_csv_benchmark(
    samples_dir: Path,
    references_dir: Path,
    config: AppConfig,
    output_csv: Path,
) -> Path:
    """Compatibility implementation for the pre-corpus CSV benchmark."""

    logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)
    files = iter_media_files(samples_dir, recursive=False)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "duration", "rtf", "wer", "cer", "profile", "model", "device"])
        for media in files:
            reference_path = references_dir / f"{media.stem}.txt"
            if not reference_path.exists():
                logger.warning("Reference not found for %s", media.name)
                continue
            transcriber = LocalTranscriber(config, logger)
            started = time.perf_counter()
            result, _ = transcriber.transcribe_file(media)
            elapsed = time.perf_counter() - started
            hypothesis = result.full_text()
            reference = reference_path.read_text(encoding="utf-8")
            writer.writerow(
                [
                    media.name,
                    f"{result.total_duration:.3f}",
                    f"{elapsed / max(result.total_duration, 0.001):.4f}",
                    f"{calculate_wer(reference, hypothesis):.4f}",
                    f"{calculate_cer(reference, hypothesis):.4f}",
                    result.profile_name,
                    result.model_size,
                    result.device,
                ]
            )
    return output_csv
