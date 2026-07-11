"""Compatibility wrapper for the legacy CSV benchmark entry point."""

from app.evaluation.legacy_csv import run_legacy_csv_benchmark as run_benchmark

__all__ = ["run_benchmark"]
