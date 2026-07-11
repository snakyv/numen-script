from __future__ import annotations

import re
import wave
from pathlib import Path

from app.evaluation.manifest import (
    BenchmarkSample,
    CorpusManifest,
    CorpusSplit,
    SampleDifficulty,
    save_corpus_manifest,
    sha256_file,
)
from app.media.file_utils import iter_media_files

_SAMPLE_ID_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _duration(path: Path) -> float:
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as stream:
                rate = stream.getframerate()
                if rate > 0:
                    return stream.getnframes() / rate
        except (wave.Error, OSError):
            pass
    from app.media.probe import get_media_duration_seconds

    return float(get_media_duration_seconds(path))


def _sample_id(path: Path, used: set[str]) -> str:
    base = _SAMPLE_ID_RE.sub("_", path.stem).strip("._-") or "sample"
    candidate = base
    index = 2
    while candidate in used:
        candidate = f"{base}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def build_corpus_manifest(
    *,
    samples_dir: Path | str,
    references_dir: Path | str,
    output_path: Path | str,
    corpus_id: str,
    corpus_version: str,
    split: CorpusSplit,
    language: str = "auto",
    recursive: bool = True,
) -> CorpusManifest:
    output = Path(output_path).expanduser().resolve()
    root = output.parent
    samples_root = Path(samples_dir).expanduser().resolve()
    references_root = Path(references_dir).expanduser().resolve()
    if root not in samples_root.parents and samples_root != root:
        raise ValueError("samples_dir must be inside the corpus manifest directory.")
    if root not in references_root.parents and references_root != root:
        raise ValueError("references_dir must be inside the corpus manifest directory.")

    media_files = iter_media_files(samples_root, recursive=recursive)
    used_ids: set[str] = set()
    samples: list[BenchmarkSample] = []
    for media in sorted(media_files):
        reference = next(
            (
                candidate
                for suffix in (".json", ".txt")
                if (candidate := references_root / f"{media.stem}{suffix}").is_file()
            ),
            None,
        )
        if reference is None:
            continue
        samples.append(
            BenchmarkSample(
                sample_id=_sample_id(media, used_ids),
                audio_path=media.relative_to(root).as_posix(),
                reference_path=reference.relative_to(root).as_posix(),
                audio_sha256=sha256_file(media),
                language=language,
                duration_seconds=round(_duration(media), 6),
                split=split,
                tags=(),
                expected_speakers=None,
                contains_music=False,
                contains_code_switching=False,
                difficulty=SampleDifficulty.MEDIUM,
                metadata={"scaffolded": True},
            )
        )
    manifest = CorpusManifest(
        corpus_id=corpus_id,
        corpus_version=corpus_version,
        samples=tuple(samples),
        description="Scaffolded corpus manifest; review tags and annotations before release use.",
        metadata={"scaffolded": True},
    )
    save_corpus_manifest(output, manifest)
    return manifest
