"""Deprecated compatibility namespace; use app.evaluation."""

from app.benchmark.metrics import cer, wer
from app.benchmark.runner import run_benchmark

__all__ = ["cer", "run_benchmark", "wer"]
