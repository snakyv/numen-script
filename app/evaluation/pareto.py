from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.storage.manifest import read_json, write_json


@dataclass(frozen=True, slots=True)
class ParetoPoint:
    run_id: str
    wer: float
    rtf: float
    peak_rss_bytes: int | None
    dominated: bool
    source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calculate_pareto_frontier(run_paths: list[Path | str]) -> dict[str, Any]:
    raw: list[tuple[str, float, float, int | None, str]] = []
    for path_value in run_paths:
        path = Path(path_value).expanduser().resolve()
        payload = read_json(path)
        aggregate = payload.get("aggregate", {})
        wer = aggregate.get("wer")
        rtf = aggregate.get("rtf")
        if not isinstance(wer, int | float) or not isinstance(rtf, int | float):
            continue
        peak_values = [
            sample.get("runtime", {}).get("resources", {}).get("peak_rss_bytes")
            for sample in payload.get("samples", [])
        ]
        peak_numbers = [int(item) for item in peak_values if isinstance(item, int | float)]
        raw.append((str(payload.get("run_id", path.stem)), float(wer), float(rtf), max(peak_numbers) if peak_numbers else None, str(path)))

    points: list[ParetoPoint] = []
    for run_id, wer, rtf, peak, source in raw:
        dominated = any(
            other_wer <= wer
            and other_rtf <= rtf
            and (other_wer < wer or other_rtf < rtf)
            for other_id, other_wer, other_rtf, _, _ in raw
            if other_id != run_id
        )
        points.append(ParetoPoint(run_id, wer, rtf, peak, dominated, source))
    points.sort(key=lambda item: (item.dominated, item.wer, item.rtf, item.run_id))
    return {
        "schema_version": 1,
        "frontier": [item.to_dict() for item in points if not item.dominated],
        "all_points": [item.to_dict() for item in points],
    }


def save_pareto(path: Path | str, payload: dict[str, Any]) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, payload)
    return destination
