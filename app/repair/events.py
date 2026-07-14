from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

EVENT_SCHEMA_VERSION = 1


def write_repair_events_jsonl(path: Path, events: Iterable[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for event in events
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for line in lines:
            stream.write(line)
            stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return path


def read_repair_events_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"Repair event line {line_number} is not an object.")
        version = int(payload.get("event_schema_version", 0) or 0)
        if version != EVENT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported repair event schema at line {line_number}: {version}."
            )
        events.append(payload)
    return events


def events_from_repair_report(report: dict[str, Any]) -> list[dict[str, Any]]:
    existing = report.get("repair_events")
    if isinstance(existing, list) and all(isinstance(item, dict) for item in existing):
        return [dict(item) for item in existing]

    summaries = [
        dict(item)
        for item in report.get("candidate_summaries", [])
        if isinstance(item, dict)
    ]
    accepted = report.get("accepted_candidates", {})
    if not isinstance(accepted, dict):
        accepted = {}
    by_chunk: dict[str, list[dict[str, Any]]] = {}
    for summary in summaries:
        by_chunk.setdefault(str(summary.get("chunk_id", "")), []).append(summary)

    events: list[dict[str, Any]] = []
    for chunk_id, candidates in sorted(by_chunk.items()):
        ordered = sorted(candidates, key=lambda item: int(item.get("attempt_index", 1) or 1))
        primary = next(
            (
                item
                for item in ordered
                if item.get("action") in {"primary_decode", "baseline_evaluation"}
            ),
            None,
        )
        retries = [
            item
            for item in ordered
            if item.get("action") in {"chunk_retry", "language_retry", "slice_repair"}
        ]
        selected_id = accepted.get(chunk_id)
        selected = next(
            (item for item in ordered if item.get("candidate_id") == selected_id),
            None,
        )
        events.append(
            {
                "event_schema_version": EVENT_SCHEMA_VERSION,
                "event_id": f"legacy:{chunk_id}",
                "chunk_id": chunk_id,
                "policy_version": str(report.get("policy_version", "unknown")),
                "detector_version": "legacy",
                "comparator_version": "legacy",
                "primary_candidate": primary,
                "policy_decision": None,
                "retry_candidates": retries,
                "selected_candidate": selected,
                "selection": None,
                "decode_cost_seconds": round(
                    sum(float(item.get("processing_seconds", 0.0) or 0.0) for item in retries),
                    4,
                ),
                "extra_audio_seconds": round(
                    sum(float(item.get("extra_audio_seconds", 0.0) or 0.0) for item in retries),
                    4,
                ),
                "human_label": None,
                "actual_quality_delta": None,
            }
        )
    return events
