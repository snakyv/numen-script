from __future__ import annotations

import re
import wave
from pathlib import Path

from app.evaluation.manifest import (
    CORPUS_SCHEMA_VERSION,
    AnnotationRecord,
    AnnotationState,
    BenchmarkSample,
    CorpusManifest,
    CorpusSplit,
    CorpusState,
    SampleDifficulty,
    save_corpus_manifest,
    sha256_file,
)
from app.evaluation.reference_schema import load_benchmark_reference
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
    annotation_policy_version: str = "numen-annotation-v1",
    normalization_policy_version: str = "numen-text-v1",
) -> CorpusManifest:
    """Create a v2 authoring manifest; indexing never claims human review."""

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
                for suffix in (".v2.json", ".json", ".txt")
                if (candidate := references_root / f"{media.stem}{suffix}").is_file()
            ),
            None,
        )
        if reference is None:
            continue
        parsed_reference = load_benchmark_reference(reference)
        sample_id = _sample_id(media, used_ids)
        samples.append(
            BenchmarkSample(
                sample_id=sample_id,
                audio_path=media.relative_to(root).as_posix(),
                reference_path=reference.relative_to(root).as_posix(),
                audio_sha256=sha256_file(media),
                reference_sha256=sha256_file(reference),
                reference_schema_version=parsed_reference.schema_version,
                language=language,
                duration_seconds=round(_duration(media), 6),
                split=split,
                source_group_id=f"source:{sample_id}",
                speaker_group_ids=(),
                tags=(),
                expected_speakers=None,
                contains_music=False,
                contains_code_switching=False,
                difficulty=SampleDifficulty.MEDIUM,
                annotation=AnnotationRecord(
                    state=AnnotationState.DRAFT,
                    policy_version=annotation_policy_version,
                ),
                audio_size_bytes=media.stat().st_size,
                reference_size_bytes=reference.stat().st_size,
                metadata={"scaffolded": True},
            )
        )
    support_files = {
        "annotation_guide": root / "ANNOTATION_GUIDE.md",
        "normalization_policy": root / "NORMALIZATION_V1.json",
        "data_governance": root / "DATA_GOVERNANCE_TEMPLATE.json",
    }
    support_available = all(path.is_file() and not path.is_symlink() for path in support_files.values())
    manifest = CorpusManifest(
        corpus_id=corpus_id,
        corpus_version=corpus_version,
        samples=tuple(samples),
        schema_version=CORPUS_SCHEMA_VERSION,
        description="Draft corpus manifest; human review is required before freeze.",
        metadata={"scaffolded": True},
        annotation_policy_version=annotation_policy_version,
        normalization_policy_version=normalization_policy_version,
        state=CorpusState.DRAFT,
        corpus_revision="draft-unfrozen",
        annotation_guide_path="ANNOTATION_GUIDE.md" if support_available else None,
        annotation_guide_digest=(
            sha256_file(support_files["annotation_guide"]) if support_available else None
        ),
        normalization_policy_path="NORMALIZATION_V1.json" if support_available else None,
        normalization_policy_digest=(
            sha256_file(support_files["normalization_policy"]) if support_available else None
        ),
        data_governance_path="DATA_GOVERNANCE_TEMPLATE.json" if support_available else None,
        data_governance_digest=(
            sha256_file(support_files["data_governance"]) if support_available else None
        ),
    )
    save_corpus_manifest(output, manifest)
    return manifest


__all__ = ["build_corpus_manifest"]
