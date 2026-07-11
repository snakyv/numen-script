from __future__ import annotations

from app.repair.contracts import RepairBudgetLimits


def validate_repair_limits(limits: RepairBudgetLimits) -> None:
    integer_fields = {
        "max_chunk_repairs": limits.max_chunk_repairs,
        "max_slice_repairs": limits.max_slice_repairs,
        "max_language_retries": limits.max_language_retries,
        "max_attempts_per_chunk": limits.max_attempts_per_chunk,
        "max_attempts_per_job": limits.max_attempts_per_job,
    }
    for name, value in integer_fields.items():
        if value < 0:
            raise ValueError(f"{name} must be non-negative.")
    if limits.max_attempts_per_chunk <= 0:
        raise ValueError("max_attempts_per_chunk must be at least 1.")
    if limits.max_extra_audio_seconds < 0:
        raise ValueError("max_extra_audio_seconds must be non-negative.")
    if limits.max_wall_seconds < 0:
        raise ValueError("max_wall_seconds must be non-negative.")
