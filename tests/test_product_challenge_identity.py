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
from app.evaluation.validation import validate_corpus_manifest
from scripts.verify_release_evidence import verify_corpus


def _write_wave(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(b"\x00\x00" * 16_000)


def _build_frozen_corpus(root: Path) -> tuple[Path, dict[str, Path]]:
    guide = root / "ANNOTATION_GUIDE.md"
    normalization = root / "NORMALIZATION_V1.json"
    governance = root / "DATA_GOVERNANCE.json"
    guide.write_text("# Frozen guide\nVerbatim annotation.\n", encoding="utf-8")
    normalization.write_text('{"schema_version":1,"policy_id":"text-v1"}\n', encoding="utf-8")
    governance.write_text(
        '{"schema_version":1,"ledger_id":"pcq-test-ledger","state":"frozen",'
        '"corpus_revision":"pcq-identity-r1","contains_personal_data":false,'
        '"records":['
        '{"record_id":"license-1","record_type":"license","status":"active"},'
        '{"record_id":"consent-1","record_type":"consent","status":"active"}'
        ']}\n',
        encoding="utf-8",
    )
    guide_digest = sha256_file(guide)
    normalization_digest = sha256_file(normalization)

    audio = root / "samples" / "sample.wav"
    reference = root / "references" / "sample.json"
    _write_wave(audio)
    save_benchmark_reference(
        reference,
        BenchmarkReference(
            text="hello world",
            segments=(
                ReferenceSegment(
                    start=0.1,
                    end=0.9,
                    text="hello world",
                    speaker="S1",
                    words=(
                        ReferenceWord(0.1, 0.4, "hello", "S1", "word-1"),
                        ReferenceWord(0.5, 0.9, "world", "S1", "word-2"),
                    ),
                    segment_id="segment-1",
                ),
            ),
            silence_regions=(ReferenceRegion(0.0, 0.1, "silence", "silence-1"),),
            boundary_events=(ReferenceRegion(0.4, 0.5, "boundary", "boundary-1"),),
            speakers=("S1",),
            schema_version=REFERENCE_SCHEMA_VERSION,
            revision=1,
            challenge_labels=(ChallengeLabel(0.2, 0.3, "accented_english", "challenge-1"),),
            provenance=ReferenceProvenance(
                annotation_policy_version="numen-annotation-v1",
                normalization_policy_version="numen-text-v1",
                source_revision="recording-r1",
                annotation_tool="fixture",
                annotation_tool_version="1",
                annotation_state="frozen",
                annotator_id="annotator-1",
                reviewer_id="reviewer-1",
                adjudicator_id="adjudicator-1",
                reviewed_components=(
                    "text",
                    "segments",
                    "words",
                    "speakers",
                    "silence",
                    "boundaries",
                    "challenges",
                ),
                annotation_guide_digest=guide_digest,
                normalization_policy_digest=normalization_digest,
                automated_transcript_used=True,
            ),
        ),
    )
    manifest = CorpusManifest(
        corpus_id="pcq-identity-fixture",
        corpus_version="1.0.0",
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
                split=CorpusSplit.TEST,
                source_group_id="source-1",
                speaker_group_ids=("speaker-1",),
                expected_speakers=1,
                annotation=AnnotationRecord(
                    state=AnnotationState.FROZEN,
                    annotator_id="annotator-1",
                    reviewer_id="reviewer-1",
                    adjudicator_id="adjudicator-1",
                    secondary_annotator_id="annotator-2",
                    policy_version="numen-annotation-v1",
                    agreement_score=1.0,
                    adjudication_required=True,
                    adjudication_complete=True,
                ),
                audio_size_bytes=audio.stat().st_size,
                reference_size_bytes=reference.stat().st_size,
                license_record_id="license-1",
                consent_record_id="consent-1",
            ),
        ),
        schema_version=CORPUS_SCHEMA_VERSION,
        description="Portable PCQ identity fixture.",
        annotation_policy_version="numen-annotation-v1",
        normalization_policy_version="numen-text-v1",
        state=CorpusState.FROZEN,
        tier1_languages=("en",),
        corpus_revision="pcq-identity-r1",
        frozen_at_utc="2026-07-20T00:00:00+00:00",
        annotation_guide_path="ANNOTATION_GUIDE.md",
        annotation_guide_digest=guide_digest,
        normalization_policy_path="NORMALIZATION_V1.json",
        normalization_policy_digest=normalization_digest,
        data_governance_path="DATA_GOVERNANCE.json",
        data_governance_digest=sha256_file(governance),
    )
    manifest_path = root / "corpus_v2.json"
    save_corpus_manifest(manifest_path, manifest)
    return manifest_path, {
        "audio": audio,
        "reference": reference,
        "guide": guide,
        "normalization": normalization,
        "governance": governance,
    }


def test_root_matches_dependency_light_verifier_and_is_cross_platform(tmp_path: Path) -> None:
    manifest_path, _ = _build_frozen_corpus(tmp_path)
    manifest = load_corpus_manifest(manifest_path)
    validation = validate_corpus_manifest(manifest, manifest_path)
    independent = verify_corpus(manifest_path)

    assert validation.valid, validation.to_dict()
    assert independent["valid"], independent["failures"]
    assert independent["root_sha256"] == manifest.identity
    assert independent["manifest_sha256"] == manifest.revision_record.manifest_sha256

    windows_payload = manifest.to_dict()
    windows_payload["samples"][0]["audio_path"] = "samples\\sample.wav"
    windows_payload["samples"][0]["reference_path"] = "references\\sample.json"
    windows_manifest = CorpusManifest.from_dict(windows_payload)
    object.__setattr__(windows_manifest, "_manifest_path", str(manifest_path))
    assert windows_manifest.identity == manifest.identity


def test_every_content_byte_family_changes_root_and_tamper_fails(tmp_path: Path) -> None:
    manifest_path, targets = _build_frozen_corpus(tmp_path)
    original_identity = load_corpus_manifest(manifest_path).identity

    for label, path in targets.items():
        original = path.read_bytes()
        path.write_bytes(original + b"\nPCQ-TAMPER")
        try:
            assert load_corpus_manifest(manifest_path).identity != original_identity, label
        finally:
            path.write_bytes(original)

    reference = targets["reference"]
    reference.write_bytes(reference.read_bytes() + b"\n")
    validation = validate_corpus_manifest(load_corpus_manifest(manifest_path), manifest_path)
    independent = verify_corpus(manifest_path)

    assert any(item.code == "reference_hash_mismatch" for item in validation.errors)
    assert any(item.code == "corpus_identity_mismatch" for item in validation.errors)
    assert not independent["valid"]
    assert any("reference SHA-256 mismatch" in item for item in independent["failures"])


def test_frozen_corpus_missing_governance_is_a_blocking_error(tmp_path: Path) -> None:
    manifest_path, targets = _build_frozen_corpus(tmp_path)
    targets["governance"].unlink()

    report = validate_corpus_manifest(load_corpus_manifest(manifest_path), manifest_path)

    assert not report.valid
    assert any(item.code == "missing_supporting_artifact" for item in report.errors)


def test_frozen_corpus_governance_records_are_cross_checked(tmp_path: Path) -> None:
    manifest_path, targets = _build_frozen_corpus(tmp_path)
    governance = targets["governance"]
    payload = json.loads(governance.read_text(encoding="utf-8"))
    payload["records"] = [payload["records"][0]]
    governance.write_text(json.dumps(payload), encoding="utf-8")
    manifest = load_corpus_manifest(manifest_path)
    save_corpus_manifest(
        manifest_path,
        replace(manifest, data_governance_digest=sha256_file(governance)),
    )

    report = validate_corpus_manifest(load_corpus_manifest(manifest_path), manifest_path)
    independent = verify_corpus(manifest_path)

    assert not report.valid
    assert any(item.code == "missing_data_governance_record" for item in report.errors)
    assert not independent["valid"]
    assert any("no valid consent ledger link" in item for item in independent["failures"])


def test_frozen_corpus_rejects_personal_data_in_sanitized_ledger(tmp_path: Path) -> None:
    manifest_path, targets = _build_frozen_corpus(tmp_path)
    governance = targets["governance"]
    payload = json.loads(governance.read_text(encoding="utf-8"))
    payload["contains_personal_data"] = True
    governance.write_text(json.dumps(payload), encoding="utf-8")
    manifest = load_corpus_manifest(manifest_path)
    save_corpus_manifest(
        manifest_path,
        replace(manifest, data_governance_digest=sha256_file(governance)),
    )

    report = validate_corpus_manifest(load_corpus_manifest(manifest_path), manifest_path)

    assert not report.valid
    assert any(item.code == "unsafe_data_governance_content" for item in report.errors)


def test_frozen_corpus_rejects_non_sanitized_governance_record_fields(
    tmp_path: Path,
) -> None:
    manifest_path, targets = _build_frozen_corpus(tmp_path)
    governance = targets["governance"]
    payload = json.loads(governance.read_text(encoding="utf-8"))
    payload["records"][1]["subject_email"] = "must-not-enter-release-evidence@example.test"
    governance.write_text(json.dumps(payload), encoding="utf-8")
    manifest = load_corpus_manifest(manifest_path)
    save_corpus_manifest(
        manifest_path,
        replace(manifest, data_governance_digest=sha256_file(governance)),
    )

    report = validate_corpus_manifest(load_corpus_manifest(manifest_path), manifest_path)
    independent = verify_corpus(manifest_path)

    assert not report.valid
    assert any(
        item.code == "unsafe_data_governance_record_fields" for item in report.errors
    )
    assert not independent["valid"]
    assert any("non-sanitized fields" in item for item in independent["failures"])


def test_frozen_corpus_rejects_intermediate_symlink_components(tmp_path: Path) -> None:
    manifest_path, _ = _build_frozen_corpus(tmp_path)
    references = tmp_path / "references"
    physical_references = tmp_path / "physical-references"
    references.rename(physical_references)
    try:
        references.symlink_to(physical_references, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks are unavailable on this platform: {exc}")

    report = validate_corpus_manifest(load_corpus_manifest(manifest_path), manifest_path)
    independent = verify_corpus(manifest_path)

    assert not report.valid
    assert any(item.code == "unsafe_sample_artifact" for item in report.errors)
    assert not independent["valid"]
    assert any("Symbolic links are not allowed" in item for item in independent["failures"])
