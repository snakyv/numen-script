from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.evaluation.manifest import BenchmarkSample, CorpusManifest


@dataclass(frozen=True, slots=True)
class ReferenceWord:
    start: float
    end: float
    word: str
    speaker: str | None = None


@dataclass(frozen=True, slots=True)
class ReferenceSegment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: tuple[ReferenceWord, ...] = ()


@dataclass(frozen=True, slots=True)
class ReferenceRegion:
    start: float
    end: float
    label: str = "silence"


@dataclass(frozen=True, slots=True)
class BenchmarkReference:
    text: str
    segments: tuple[ReferenceSegment, ...] = ()
    words: tuple[ReferenceWord, ...] = ()
    silence_regions: tuple[ReferenceRegion, ...] = ()
    boundary_events: tuple[ReferenceRegion, ...] = ()
    speakers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResolvedBenchmarkSample:
    definition: BenchmarkSample
    audio_path: Path
    reference_path: Path
    reference: BenchmarkReference


def _word_from_dict(payload: dict[str, Any]) -> ReferenceWord:
    return ReferenceWord(
        start=float(payload["start"]),
        end=float(payload["end"]),
        word=str(payload.get("word", payload.get("text", ""))).strip(),
        speaker=(None if payload.get("speaker") is None else str(payload["speaker"])),
    )


def _segment_from_dict(payload: dict[str, Any]) -> ReferenceSegment:
    return ReferenceSegment(
        start=float(payload["start"]),
        end=float(payload["end"]),
        text=str(payload.get("text", "")).strip(),
        speaker=(None if payload.get("speaker") is None else str(payload["speaker"])),
        words=tuple(_word_from_dict(item) for item in payload.get("words", [])),
    )


def _region_from_dict(payload: dict[str, Any], *, default_label: str) -> ReferenceRegion:
    return ReferenceRegion(
        start=float(payload["start"]),
        end=float(payload["end"]),
        label=str(payload.get("label", default_label)),
    )


def load_benchmark_reference(path: Path | str) -> BenchmarkReference:
    reference_path = Path(path)
    suffix = reference_path.suffix.lower()
    if suffix == ".txt":
        return BenchmarkReference(text=reference_path.read_text(encoding="utf-8").strip())
    if suffix != ".json":
        raise ValueError(f"Unsupported benchmark reference format: {suffix}")

    payload = json.loads(reference_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Structured reference must be a JSON object.")
    segments = tuple(_segment_from_dict(item) for item in payload.get("segments", []))
    text = str(payload.get("text", "")).strip()
    if not text:
        text = " ".join(item.text for item in segments if item.text).strip()
    return BenchmarkReference(
        text=text,
        segments=segments,
        words=tuple(_word_from_dict(item) for item in payload.get("words", [])),
        silence_regions=tuple(
            _region_from_dict(item, default_label="silence")
            for item in payload.get("silence_regions", [])
        ),
        boundary_events=tuple(
            _region_from_dict(item, default_label="boundary")
            for item in payload.get("boundary_events", [])
        ),
        speakers=tuple(str(item) for item in payload.get("speakers", [])),
        metadata=dict(payload.get("metadata", {})),
    )


def resolve_samples(manifest: CorpusManifest, manifest_path: Path | str) -> tuple[ResolvedBenchmarkSample, ...]:
    root = Path(manifest_path).expanduser().resolve().parent
    resolved: list[ResolvedBenchmarkSample] = []
    for sample in sorted(manifest.samples, key=lambda item: item.sample_id):
        audio_path = (root / sample.audio_path).resolve()
        reference_path = (root / sample.reference_path).resolve()
        resolved.append(
            ResolvedBenchmarkSample(
                definition=sample,
                audio_path=audio_path,
                reference_path=reference_path,
                reference=load_benchmark_reference(reference_path),
            )
        )
    return tuple(resolved)
