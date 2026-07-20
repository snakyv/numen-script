from __future__ import annotations

from pathlib import Path

from app.evaluation.corpus import load_benchmark_reference
from app.evaluation.manifest import (
    CORPUS_SCHEMA_VERSION,
    AnnotationRecord,
    AnnotationState,
    BenchmarkSample,
    CorpusManifest,
    CorpusState,
    load_corpus_manifest,
    save_corpus_manifest,
    sha256_file,
)
from app.evaluation.reference_schema import (
    REFERENCE_SCHEMA_VERSION,
    BenchmarkReference,
    ChallengeLabel,
    ReferenceProvenance,
    ReferenceRegion,
    ReferenceSegment,
    ReferenceWord,
    save_benchmark_reference,
)


def _word_v2(word: ReferenceWord, identifier: str) -> ReferenceWord:
    return ReferenceWord(
        start=word.start,
        end=word.end,
        word=word.word,
        speaker=word.speaker,
        word_id=word.word_id or identifier,
    )


def _reference_v2(
    reference: BenchmarkReference,
    *,
    source_name: str,
    source_revision: str,
    annotation_policy_version: str,
    normalization_policy_version: str,
) -> BenchmarkReference:
    segments = tuple(
        ReferenceSegment(
            start=segment.start,
            end=segment.end,
            text=segment.text,
            speaker=segment.speaker,
            words=tuple(
                _word_v2(word, f"seg-{segment_index:04d}-word-{word_index:04d}")
                for word_index, word in enumerate(segment.words, start=1)
            ),
            segment_id=segment.segment_id or f"seg-{segment_index:04d}",
        )
        for segment_index, segment in enumerate(reference.segments, start=1)
    )
    words = tuple(_word_v2(word, f"word-{index:05d}") for index, word in enumerate(reference.words, start=1))
    silence_regions = tuple(
        ReferenceRegion(
            start=region.start,
            end=region.end,
            label=region.label,
            region_id=region.region_id or f"silence-{index:04d}",
        )
        for index, region in enumerate(reference.silence_regions, start=1)
    )
    boundary_events = tuple(
        ReferenceRegion(
            start=region.start,
            end=region.end,
            label=region.label,
            region_id=region.region_id or f"boundary-{index:04d}",
        )
        for index, region in enumerate(reference.boundary_events, start=1)
    )
    challenges = tuple(
        ChallengeLabel(
            start=challenge.start,
            end=challenge.end,
            kind=challenge.kind,
            label_id=challenge.label_id or f"challenge-{index:04d}",
            notes=challenge.notes,
        )
        for index, challenge in enumerate(reference.challenge_labels, start=1)
    )
    return BenchmarkReference(
        text=reference.text,
        segments=segments,
        words=words,
        silence_regions=silence_regions,
        boundary_events=boundary_events,
        speakers=reference.speakers,
        metadata={
            **reference.metadata,
            "migrated_from": source_name,
            "review_required": True,
        },
        schema_version=REFERENCE_SCHEMA_VERSION,
        revision=max(1, reference.revision),
        challenge_labels=challenges,
        provenance=ReferenceProvenance(
            annotation_policy_version=annotation_policy_version,
            normalization_policy_version=normalization_policy_version,
            source_revision=source_revision,
            annotation_tool="numen-stage9-migrator",
            annotation_tool_version="1",
        ),
    )


def migrate_corpus_to_v2(
    source_manifest: Path | str,
    destination_manifest: Path | str,
    *,
    annotation_policy_version: str = "numen-annotation-v1",
    normalization_policy_version: str = "numen-text-v1",
    overwrite: bool = False,
) -> CorpusManifest:
    """Copy legacy evidence into a v2 draft without asserting that it was reviewed."""

    source_path = Path(source_manifest).expanduser().resolve()
    destination_path = Path(destination_manifest).expanduser().resolve()
    if destination_path.exists() and not overwrite:
        raise FileExistsError(f"Destination corpus already exists: {destination_path}")
    source = load_corpus_manifest(source_path)
    source_root = source_path.parent
    destination_root = destination_path.parent
    destination_references = destination_root / "references_v2"
    destination_references.mkdir(parents=True, exist_ok=True)
    migrated_samples: list[BenchmarkSample] = []

    for sample in source.samples:
        source_reference_path = (source_root / sample.reference_path).resolve()
        reference = load_benchmark_reference(source_reference_path)
        migrated_reference = _reference_v2(
            reference,
            source_name=source_reference_path.name,
            source_revision=sample.reference_sha256 or sha256_file(source_reference_path),
            annotation_policy_version=annotation_policy_version,
            normalization_policy_version=normalization_policy_version,
        )
        reference_name = f"{sample.sample_id}.v2.json"
        destination_reference_path = destination_references / reference_name
        if destination_reference_path.exists() and not overwrite:
            raise FileExistsError(f"Destination reference already exists: {destination_reference_path}")
        save_benchmark_reference(destination_reference_path, migrated_reference)

        source_audio_path = (source_root / sample.audio_path).resolve()
        if source_audio_path.exists():
            try:
                audio_path = source_audio_path.relative_to(destination_root).as_posix()
            except ValueError as exc:
                raise ValueError(
                    "Destination manifest must remain in a directory that contains the media."
                ) from exc
        else:
            audio_path = sample.audio_path
        migrated_samples.append(
            BenchmarkSample(
                sample_id=sample.sample_id,
                audio_path=audio_path,
                reference_path=destination_reference_path.relative_to(destination_root).as_posix(),
                audio_sha256=sample.audio_sha256,
                reference_sha256=sha256_file(destination_reference_path),
                reference_schema_version=REFERENCE_SCHEMA_VERSION,
                language=sample.language,
                duration_seconds=sample.duration_seconds,
                split=sample.split,
                source_group_id=sample.source_group_id or f"source:{sample.sample_id}",
                speaker_group_ids=sample.speaker_group_ids,
                tags=sample.tags,
                expected_speakers=sample.expected_speakers,
                contains_music=sample.contains_music,
                contains_code_switching=sample.contains_code_switching,
                difficulty=sample.difficulty,
                annotation=AnnotationRecord(
                    state=AnnotationState.DRAFT,
                    policy_version=annotation_policy_version,
                    notes="Machine migration only; independent human review is required.",
                ),
                audio_size_bytes=(source_audio_path.stat().st_size if source_audio_path.is_file() else None),
                reference_size_bytes=destination_reference_path.stat().st_size,
                metadata={
                    **sample.metadata,
                    "migrated_from_schema_version": source.schema_version,
                    "review_required": True,
                },
            )
        )

    migrated = CorpusManifest(
        corpus_id=source.corpus_id,
        corpus_version=f"{source.corpus_version}-v2-draft",
        samples=tuple(migrated_samples),
        schema_version=CORPUS_SCHEMA_VERSION,
        description="Migrated draft. No annotation was automatically marked reviewed.",
        metadata={
            **source.metadata,
            "migrated_from_schema_version": source.schema_version,
            "review_required": True,
        },
        annotation_policy_version=annotation_policy_version,
        normalization_policy_version=normalization_policy_version,
        state=CorpusState.DRAFT,
        tier1_languages=source.tier1_languages,
        corpus_revision="draft-unfrozen",
    )
    save_corpus_manifest(destination_path, migrated)
    return migrated


__all__ = ["migrate_corpus_to_v2"]
