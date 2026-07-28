from __future__ import annotations

import io
import json
import tarfile
import wave
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

import scripts.prepare_benchmark_data as benchmark_importer
from app.evaluation.manifest import CorpusSplit, SampleDifficulty, load_corpus_manifest
from app.evaluation.reference_schema import REFERENCE_SCHEMA_VERSION
from app.evaluation.validation import validate_corpus_manifest
from scripts.prepare_benchmark_data import (
    ImportedItem,
    _resolve_manifest,
    _simple_reference,
    discover_librispeech,
    flac_duration_seconds,
    import_ami_item,
    import_common_voice_items,
    materialize_corpus,
    safe_extract_tar,
    split_librispeech,
)


def _fake_flac(path: Path, *, duration_seconds: float = 1.0) -> None:
    sample_rate = 16_000
    total_samples = int(sample_rate * duration_seconds)
    streaminfo = bytearray(34)
    streaminfo[0:2] = (4096).to_bytes(2, "big")
    streaminfo[2:4] = (4096).to_bytes(2, "big")
    packed = (sample_rate << 44) | (15 << 36) | total_samples
    streaminfo[10:18] = packed.to_bytes(8, "big")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fLaC" + bytes([0x80]) + (34).to_bytes(3, "big") + streaminfo)


def _wave(path: Path, *, duration_seconds: float = 4.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(b"\x00\x00" * int(16_000 * duration_seconds))


def test_librispeech_discovery_and_splits_are_speaker_disjoint(tmp_path: Path) -> None:
    partition = tmp_path / "LibriSpeech" / "test-clean"
    for speaker_index in range(1, 7):
        speaker = str(1000 + speaker_index)
        chapter = str(2000 + speaker_index)
        chapter_root = partition / speaker / chapter
        transcript_lines: list[str] = []
        for clip_index in range(2):
            upstream_id = f"{speaker}-{chapter}-{clip_index:04d}"
            _fake_flac(chapter_root / f"{upstream_id}.flac")
            transcript_lines.append(f"{upstream_id} HELLO FROM SPEAKER {speaker}")
        (chapter_root / f"{speaker}-{chapter}.trans.txt").write_text(
            "\n".join(transcript_lines), encoding="utf-8"
        )

    candidates = discover_librispeech(
        tmp_path,
        partition="test-clean",
        archive_md5="m" * 32,
        archive_sha256="s" * 64,
    )
    selected = split_librispeech(candidates, clips_per_split=2)

    assert len(candidates) == 12
    assert flac_duration_seconds(candidates[0].audio_source) == 1.0
    speakers_by_split = {split: {item.speaker_id for item in items} for split, items in selected.items()}
    assert all(len(items) == 2 for items in selected.values())
    assert speakers_by_split[CorpusSplit.CALIBRATION].isdisjoint(speakers_by_split[CorpusSplit.VALIDATION])
    assert speakers_by_split[CorpusSplit.CALIBRATION].isdisjoint(speakers_by_split[CorpusSplit.TEST])
    assert speakers_by_split[CorpusSplit.VALIDATION].isdisjoint(speakers_by_split[CorpusSplit.TEST])


def test_safe_tar_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        payload = b"escape"
        member = tarfile.TarInfo("../outside.txt")
        member.size = len(payload)
        bundle.addfile(member, io.BytesIO(payload))

    with pytest.raises(ValueError, match="Unsafe path"):
        safe_extract_tar(archive, tmp_path / "extract", archive_identity="a" * 64)

    assert not (tmp_path / "outside.txt").exists()


def test_ami_manual_words_become_draft_segments_and_speakers(tmp_path: Path) -> None:
    audio = tmp_path / "ES2004a.Mix-Headset.wav"
    annotations = tmp_path / "ami_public_manual_1.6.2.zip"
    _wave(audio)
    speaker_a = b"""<?xml version="1.0" encoding="ISO-8859-1"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/">
  <w nite:id="a0" starttime="0.50" endtime="0.80">Hello</w>
  <w nite:id="a1" starttime="0.80" endtime="0.80" punc="true">.</w>
  <w nite:id="a2" starttime="1.00" endtime="1.20">Again</w>
</nite:root>"""
    speaker_b = b"""<?xml version="1.0" encoding="ISO-8859-1"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/">
  <w nite:id="b0" starttime="2.00" endtime="2.40">Welcome</w>
</nite:root>"""
    with zipfile.ZipFile(annotations, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("words/ES2004a.A.words.xml", speaker_a)
        bundle.writestr("words/ES2004a.B.words.xml", speaker_b)

    item = import_ami_item(annotations, audio, meeting="ES2004a")

    assert item.expected_speakers == 2
    assert item.reference.schema_version == REFERENCE_SCHEMA_VERSION
    assert set(item.reference.speakers) == {"AMI_A", "AMI_B"}
    assert item.reference.text == "Hello. Again Welcome"
    assert sum(len(segment.words) for segment in item.reference.segments) == 3
    assert item.reference.silence_regions
    assert all(
        word.start >= segment.start and word.end <= segment.end
        for segment in item.reference.segments
        for word in segment.words
    )


def test_common_voice_selection_keeps_hashed_speakers_in_one_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "common-voice-ru"
    clips = root / "clips"
    clips.mkdir(parents=True)
    rows = ["client_id\tpath\tsentence"]
    for speaker_index in range(6):
        for clip_index in range(2):
            name = f"speaker-{speaker_index}-clip-{clip_index}.mp3"
            (clips / name).write_bytes(b"fixture")
            rows.append(f"private-speaker-{speaker_index}\t{name}\tТест {speaker_index} {clip_index}")
    (root / "validated.tsv").write_text("\n".join(rows), encoding="utf-8")
    monkeypatch.setattr(benchmark_importer, "_probe_duration", lambda _path: 1.25)

    items = import_common_voice_items(
        root,
        clips_per_split=2,
        release_name="fixture-release",
    )

    assert len(items) == 6
    assert all(item.language == "ru" for item in items)
    assert all("private-speaker" not in item.speaker_group_ids[0] for item in items)
    speakers_by_split = {
        split: {speaker for item in items if item.split == split for speaker in item.speaker_group_ids}
        for split in (CorpusSplit.CALIBRATION, CorpusSplit.VALIDATION, CorpusSplit.TEST)
    }
    assert speakers_by_split[CorpusSplit.CALIBRATION].isdisjoint(speakers_by_split[CorpusSplit.VALIDATION])
    assert speakers_by_split[CorpusSplit.CALIBRATION].isdisjoint(speakers_by_split[CorpusSplit.TEST])
    assert speakers_by_split[CorpusSplit.VALIDATION].isdisjoint(speakers_by_split[CorpusSplit.TEST])


def test_materialization_validates_and_refuses_accidental_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    _wave(source, duration_seconds=1.0)
    reference = _simple_reference(
        "hello world",
        source_revision="fixture:1",
        license_name="test-only",
        source_url="https://example.test",
        metadata={},
    )
    item = ImportedItem(
        sample_id="fixture-1",
        audio_source=source,
        reference=reference,
        language="en",
        duration_seconds=1.0,
        split=CorpusSplit.VALIDATION,
        source_group_id="source:fixture:1",
        speaker_group_ids=("speaker:fixture:1",),
        tags=("fixture",),
        expected_speakers=1,
        contains_music=False,
        contains_code_switching=False,
        difficulty=SampleDifficulty.EASY,
        metadata={"scaffolded": True},
    )
    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir()
    (benchmarks / "ANNOTATION_GUIDE.md").write_text(
        "# Test annotation guide\n",
        encoding="utf-8",
        newline="\n",
    )
    (benchmarks / "NORMALIZATION_V1.json").write_text(
        '{"schema_version": 1, "policy_id": "test-normalization-v1"}\n',
        encoding="utf-8",
        newline="\n",
    )
    (benchmarks / "DATA_GOVERNANCE_TEMPLATE.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "ledger_id": "test-ledger",
                "state": "template",
                "corpus_revision": None,
                "contains_personal_data": False,
                "records": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = benchmarks / "corpus.fixture.local.json"

    report, backup = materialize_corpus(
        project_root=tmp_path,
        manifest_path=manifest_path,
        dataset_key="fixture",
        corpus_id="fixture-corpus",
        corpus_version="1.0.0-draft.1",
        items=[item],
        extraction_roots=[],
        force=False,
    )

    assert report.is_file()
    assert backup is None
    manifest = load_corpus_manifest(manifest_path)
    assert validate_corpus_manifest(manifest, manifest_path).valid
    original_manifest = manifest_path.read_bytes()

    with pytest.raises(FileExistsError, match="Nothing was changed"):
        materialize_corpus(
            project_root=tmp_path,
            manifest_path=manifest_path,
            dataset_key="fixture",
            corpus_id="fixture-corpus",
            corpus_version="1.0.0-draft.1",
            items=[item],
            extraction_roots=[],
            force=False,
        )

    assert manifest_path.read_bytes() == original_manifest

    _, replacement_backup = materialize_corpus(
        project_root=tmp_path,
        manifest_path=manifest_path,
        dataset_key="fixture",
        corpus_id="fixture-corpus",
        corpus_version="1.0.0-draft.2",
        items=[item],
        extraction_roots=[],
        force=True,
    )
    assert replacement_backup is not None
    assert replacement_backup.is_dir()

    replacement_manifest = manifest_path.read_bytes()
    invalid_item = replace(item, source_group_id="invalid group with spaces")
    with pytest.raises(ValueError, match="Generated corpus did not pass validation"):
        materialize_corpus(
            project_root=tmp_path,
            manifest_path=manifest_path,
            dataset_key="fixture",
            corpus_id="fixture-corpus",
            corpus_version="broken-draft",
            items=[invalid_item],
            extraction_roots=[],
            force=True,
        )

    assert manifest_path.read_bytes() == replacement_manifest
    restored = load_corpus_manifest(manifest_path)
    assert restored.corpus_version == "1.0.0-draft.2"


def test_manifest_destination_must_be_local_and_directly_inside_benchmarks(
    tmp_path: Path,
) -> None:
    (tmp_path / "benchmarks").mkdir()

    with pytest.raises(ValueError, match="local.json"):
        _resolve_manifest(tmp_path, "benchmarks/corpus.json")
    with pytest.raises(ValueError, match="directly inside"):
        _resolve_manifest(tmp_path, "benchmarks/nested/corpus.local.json")
