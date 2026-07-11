from __future__ import annotations

from app.repair.contracts import RepairReport


def validate_repair_report(report: RepairReport) -> None:
    budget = report.budget
    limits = budget.get("limits", {})
    if report.extra_decode_attempts > int(limits.get("max_attempts_per_job", report.extra_decode_attempts)):
        raise RuntimeError("Repair report violates max_attempts_per_job.")
    if report.chunk_repairs > int(limits.get("max_chunk_repairs", report.chunk_repairs)):
        raise RuntimeError("Repair report violates max_chunk_repairs.")
    if report.slice_repairs > int(limits.get("max_slice_repairs", report.slice_repairs)):
        raise RuntimeError("Repair report violates max_slice_repairs.")
    if report.language_retries > int(limits.get("max_language_retries", report.language_retries)):
        raise RuntimeError("Repair report violates max_language_retries.")
