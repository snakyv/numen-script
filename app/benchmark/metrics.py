"""Compatibility wrappers; app.evaluation is the source of truth."""

from app.evaluation.metrics import calculate_cer as cer
from app.evaluation.metrics import calculate_wer as wer

__all__ = ["cer", "wer"]
