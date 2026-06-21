from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path


def setup_logger(log_dir: Path, *, privacy_mode: bool = False) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    name = "transcriber_pro_privacy" if privacy_mode else "transcriber_pro"
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_name = datetime.now(timezone.utc).strftime("transcriber_%Y%m%d_%H%M%S.log")
    file_handler = logging.FileHandler(log_dir / file_name, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    for noisy in ("faster_whisper", "huggingface_hub", "httpx", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logger
