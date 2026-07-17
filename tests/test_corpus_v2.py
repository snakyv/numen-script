from __future__ import annotations

import json
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from app.evaluation.manifest import (
    CORPUS_SCHEMA_VERSION,
    AnnotationRecord,
    AnnotationState,
    BenchmarkSample,
    CorpusManifest,
    CorpusSplit,
    CorpusState,
    load_corpus_manifest,
    save_corpus_manifest,
    sha256_file,
)
from app.evaluation.migration import migrate_corpus_to_v2
from app.evaluation.qualification import MetricRequirement, QualificationPolicy, qualify_corpus
from app.evaluation.reference_schema import (
    REFERENCE_SCHEMA_VERSION,
    BenchmarkReference,
    ReferenceProvenance,
    ReferenceSegment,
    ReferenceWord,
    save_benchmark_reference,
)
from app.evaluation.validation import validate_corpus_manifest


def _wave(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(b"\x00\x00" * 16_000)


def _reference(path: Path, text: str = "hello world") -> None:
    save_benchmark_reference(
        path,
        BenchmarkReference(
            text=text,
            segments=(
                ReferenceSegment(
                    0.1,
                    0.9,
                    text,
                    words=(
                        ReferenceWord(0.1, 0.4, "hello", word_id="word-1"),
                        ReferenceWord(0.5, 0.9, "world", word_id="word-2"),
                    ),
                    segment_id="segment-1",
                ),
            ),
            schema_version=REFERENCE_SCHEMA_VERSION,
            provenance=ReferenceProvenance("policy-v1", "text-v1"),
        ),
    )


def _manifest(root: Path) -> Path:
    audio = root / "samples" / "sample.wav"
    reference = root / "references" / "sample.json"
    _wave(audio)
    _reference(reference)
    manifest = CorpusManifest(
        corpus_id="test-corpus",
        corpus_version="2.0.0",
        samples=(
            BenchmarkSample(
                sample_id="sample-1",
                audio_path="samples/sample.wav",
                reference_path="references/sample.json",
                audio_sha256=sha256_file(audio),
                reference_sha256=sha256_file(reference),
                reference_schema_version=REFERENCE_SCHEMA_VERSION,
                language="en",
                duration_seconds=1.0,
                split=CorpusSplit.VALIDATION,
                source_group_id="source-1",
                speaker_group_ids=("speaker-1",),
                annotation=AnnotationRecord(
                    state=AnnotationState.REVIEWED,
                    annotator_id="annotator-1",
                    reviewer_id="reviewer-1",
                    policy_version="policy-v1",
                ),
            ),
        ),
        schema_version=CORPUS_SCHEMA_VERSION,
        annotation_policy_version="policy-v1",
        normalization_policy_version="text-v1",
        state=CorpusState.FROZEN,
        tier1_languages=("en",),
    )
    path = root / "corpus.json"
    save_corpus_manifest(path, manifest)
    return path


def test_reference_bytes_change_content_aware_corpus_identity(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path)
    first = load_corpus_manifest(manifest_path).identity
    reference_path = tmp_path / "references" / "sample.json"
    payload = json.loads(reference_path.read_text(encoding="utf-8"))
    payload["metadata"]["semantic_revision"] = 2
    reference_path.write_text(json.dumps(payload), encoding="utf-8")

    second = load_corpus_manifest(manifest_path).identity

    assert first != second
    report = validate_corpus_manifest(load_corpus_manifest(manifest_path), manifest_path)
    assert any(item.code == "reference_hash_mismatch" for item in report.errors)


def test_corpus_v2_identity_ignores_creation_time_and_sample_order(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path)
    first = load_corpus_manifest(manifest_path)
    original = first.samples[0]
    second_sample = replace(
        original,
        sample_id="sample-2",
        source_group_id="source-2",
        speaker_group_ids=("speaker-2",),
    )
    left = replace(
        first,
        samples=(original, second_sample),
        created_at_utc="2026-01-01T00:00:00+00:00",
        _manifest_path=None,
    )
    right = replace(
        first,
        samples=(second_sample, original),
        created_at_utc="2026-07-17T00:00:00+00:00",
        _manifest_path=None,
    )

    assert left.identity == right.identity


def test_reference_v2_rejects_unknown_fields(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path)
    reference = tmp_path / "references" / "sample.json"
    payload = json.loads(reference.read_text(encoding="utf-8"))
    payload["unexpected"] = True
    reference.write_text(json.dumps(payload), encoding="utf-8")

    report = validate_corpus_manifest(load_corpus_manifest(manifest_path), manifest_path)

    assert any(item.code == "invalid_reference" for item in report.errors)


def test_legacy_migration_is_always_draft(tmp_path: Path) -> None:
    audio = tmp_path / "samples" / "legacy.wav"
    reference = tmp_path / "references" / "legacy.txt"
    _wave(audio)
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text("hello world", encoding="utf-8")
    legacy = CorpusManifest(
        corpus_id="legacy",
        corpus_version="1",
        samples=(
            BenchmarkSample(
                sample_id="legacy-1",
                audio_path="samples/legacy.wav",
                reference_path="references/legacy.txt",
                audio_sha256=sha256_file(audio),
                language="en",
                duration_seconds=1.0,
                split=CorpusSplit.VALIDATION,
            ),
        ),
    )
    legacy_path = tmp_path / "legacy.json"
    save_corpus_manifest(legacy_path, legacy)

    migrated = migrate_corpus_to_v2(legacy_path, tmp_path / "corpus-v2.json")

    assert migrated.state is CorpusState.DRAFT
    assert migrated.samples[0].annotation is not None
    assert migrated.samples[0].annotation.state is AnnotationState.DRAFT
    assert migrated.samples[0].annotation.reviewer_id is None
    assert migrated.samples[0].reference_sha256


def test_corpus_v2_manifest_rejects_unknown_fields(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["unexpected"] = True

    with pytest.raises(ValueError, match="Unknown corpus manifest fields"):
        CorpusManifest.from_dict(payload)


def test_qualification_counts_independent_source_groups_per_split(tmp_path: Path) -> None:
    manifest_path = _manifest(tmp_path)
    manifest = load_corpus_manifest(manifest_path)
    duplicate = replace(
        manifest.samples[0],
        sample_id="sample-2",
    )
    duplicated_manifest = replace(manifest, samples=(manifest.samples[0], duplicate))
    policy = QualificationPolicy(
        policy_id="independent-split-test",
        policy_version="1",
        profile="test",
        release=True,
        required_metrics={"wer": MetricRequirement(required=True)},
        corpus_requirements={
            "minimum_recordings_per_split": 2,
            "required_splits": ["validation"],
        },
        normalization_policy_version="text-v1",
    )

    report = qualify_corpus(duplicated_manifest, manifest_path, policy)

    assert report.coverage["by_split"]["validation"]["samples"] == 2
    assert report.coverage["by_split"]["validation"]["recordings"] == 1
    assert any("Split 'validation' has 1 recordings; 2 required" in item for item in report.issues)
