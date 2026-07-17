from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.evaluation.manifest import CORPUS_SCHEMA_VERSION, BenchmarkSample, CorpusManifest
from app.evaluation.reference_schema import (
    BenchmarkReference,
    ChallengeLabel,
    ReferenceProvenance,
    ReferenceRegion,
    ReferenceSegment,
    ReferenceWord,
    load_benchmark_reference,
    save_benchmark_reference,
)


@dataclass(frozen=True, slots=True)
class ResolvedBenchmarkSample:
    definition: BenchmarkSample
    audio_path: Path
    reference_path: Path
    reference: BenchmarkReference


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def resolve_samples(
    manifest: CorpusManifest,
    manifest_path: Path | str,
) -> tuple[ResolvedBenchmarkSample, ...]:
    root = Path(manifest_path).expanduser().resolve().parent
    resolved: list[ResolvedBenchmarkSample] = []
    for sample in sorted(manifest.samples, key=lambda item: item.sample_id):
        audio_path = (root / sample.audio_path).resolve()
        reference_path = (root / sample.reference_path).resolve()
        if not _inside(root, audio_path) or not _inside(root, reference_path):
            raise ValueError(f"Sample {sample.sample_id!r} path escapes the corpus directory.")
        expected_reference_schema = (
            sample.reference_schema_version if manifest.schema_version == CORPUS_SCHEMA_VERSION else None
        )
        resolved.append(
            ResolvedBenchmarkSample(
                definition=sample,
                audio_path=audio_path,
                reference_path=reference_path,
                reference=load_benchmark_reference(
                    reference_path,
                    expected_schema_version=expected_reference_schema,
                ),
            )
        )
    return tuple(resolved)


__all__ = [
    "BenchmarkReference",
    "ChallengeLabel",
    "ReferenceProvenance",
    "ReferenceRegion",
    "ReferenceSegment",
    "ReferenceWord",
    "ResolvedBenchmarkSample",
    "load_benchmark_reference",
    "resolve_samples",
    "save_benchmark_reference",
]
