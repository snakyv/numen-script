from __future__ import annotations

import logging

from app.asr.faster_whisper_engine import FasterWhisperEngine
from app.core.config import AppConfig
from app.core.models import RuntimeSettings


def build_asr_engine(settings: RuntimeSettings, config: AppConfig, logger: logging.Logger) -> FasterWhisperEngine:
    return FasterWhisperEngine(settings, cpu_threads=config.cpu_threads, num_workers=config.num_workers, logger=logger)
