from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.storage.manifest import now_utc_iso, write_json

CORPUS_SCHEMA_VERSION = 1


class CorpusSplit(StrEnum):
    CALIBRATION = "calibration"
    VALIDATION = "validation"
    TEST = "test"


class SampleDifficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXTREME = "extreme"


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    sample_id: str
    audio_path: str
    reference_path: str
    audio_sha256: str
    language: str
    duration_seconds: float
    split: CorpusSplit
    tags: tuple[str, ...] = ()
    expected_speakers: int | None = None
    contains_music: bool = False
    contains_code_switching: bool = False
    difficulty: SampleDifficulty = SampleDifficulty.MEDIUM
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BenchmarkSample:
        return cls(
            sample_id=str(payload["sample_id"]),
            audio_path=str(payload["audio_path"]),
            reference_path=str(payload["reference_path"]),
            audio_sha256=str(payload["audio_sha256"]).lower(),
            language=str(payload.get("language", "auto")),
            duration_seconds=float(payload["duration_seconds"]),
            split=CorpusSplit(str(payload["split"])),
            tags=tuple(sorted({str(item) for item in payload.get("tags", [])})),
            expected_speakers=(
                None if payload.get("expected_speakers") is None else int(payload["expected_speakers"])
            ),
            contains_music=bool(payload.get("contains_music", False)),
            contains_code_switching=bool(payload.get("contains_code_switching", False)),
            difficulty=SampleDifficulty(str(payload.get("difficulty", SampleDifficulty.MEDIUM.value))),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["split"] = self.split.value
        payload["difficulty"] = self.difficulty.value
        payload["tags"] = list(self.tags)
        return payload


@dataclass(frozen=True, slots=True)
class CorpusManifest:
    corpus_id: str
    corpus_version: str
    samples: tuple[BenchmarkSample, ...]
    schema_version: int = CORPUS_SCHEMA_VERSION
    created_at_utc: str = field(default_factory=now_utc_iso)
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CorpusManifest:
        schema_version = int(payload.get("schema_version", 0))
        if schema_version != CORPUS_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported corpus schema version: {schema_version}; expected {CORPUS_SCHEMA_VERSION}."
            )
        raw_samples = payload.get("samples", [])
        if not isinstance(raw_samples, list):
            raise ValueError("Corpus manifest field 'samples' must be a list.")
        return cls(
            corpus_id=str(payload["corpus_id"]),
            corpus_version=str(payload["corpus_version"]),
            samples=tuple(BenchmarkSample.from_dict(item) for item in raw_samples),
            schema_version=schema_version,
            created_at_utc=str(payload.get("created_at_utc") or now_utc_iso()),
            description=str(payload.get("description", "")),
            metadata=dict(payload.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "corpus_version": self.corpus_version,
            "created_at_utc": self.created_at_utc,
            "description": self.description,
            "metadata": self.metadata,
            "samples": [sample.to_dict() for sample in self.samples],
        }

    @property
    def identity(self) -> str:
        semantic_payload = {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "corpus_version": self.corpus_version,
            "metadata": self.metadata,
            "samples": [
                sample.to_dict()
                for sample in sorted(self.samples, key=lambda item: item.sample_id)
            ],
        }
        encoded = json.dumps(
            semantic_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_corpus_manifest(path: Path | str) -> CorpusManifest:
    manifest_path = Path(path).expanduser().resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Corpus manifest root must be a JSON object.")
    return CorpusManifest.from_dict(payload)


def save_corpus_manifest(path: Path | str, manifest: CorpusManifest) -> Path:
    destination = Path(path).expanduser().resolve()
    write_json(destination, manifest.to_dict())
    return destination


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
