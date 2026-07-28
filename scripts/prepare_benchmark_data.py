from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid
import wave
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from xml.etree import ElementTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.manifest import (  # noqa: E402
    CORPUS_SCHEMA_VERSION,
    AnnotationRecord,
    AnnotationState,
    BenchmarkSample,
    CorpusManifest,
    CorpusSplit,
    CorpusState,
    SampleDifficulty,
    load_corpus_manifest,
    save_corpus_manifest,
    sha256_file,
)
from app.evaluation.reference_schema import (  # noqa: E402
    REFERENCE_SCHEMA_VERSION,
    BenchmarkReference,
    ReferenceProvenance,
    ReferenceRegion,
    ReferenceSegment,
    ReferenceWord,
    save_benchmark_reference,
)
from app.evaluation.validation import validate_corpus_manifest  # noqa: E402
from app.storage.manifest import write_json  # noqa: E402

IMPORTER_ID = "numen-public-benchmark-importer"
IMPORTER_VERSION = "1.0.0"
ANNOTATION_POLICY_VERSION = "numen-annotation-v1"
NORMALIZATION_POLICY_VERSION = "numen-text-v1"
SPLITS = (CorpusSplit.CALIBRATION, CorpusSplit.VALIDATION, CorpusSplit.TEST)
DATASET_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
AMI_MEETING_RE = re.compile(r"^[A-Z]{2}\d{4}[a-z]$")


@dataclass(frozen=True, slots=True)
class DownloadSpec:
    name: str
    url: str
    md5: str | None = None


@dataclass(frozen=True, slots=True)
class ImportedItem:
    sample_id: str
    audio_source: Path
    reference: BenchmarkReference
    language: str
    duration_seconds: float
    split: CorpusSplit
    source_group_id: str
    speaker_group_ids: tuple[str, ...]
    tags: tuple[str, ...]
    expected_speakers: int | None
    contains_music: bool
    contains_code_switching: bool
    difficulty: SampleDifficulty
    metadata: dict[str, object]


@dataclass(frozen=True, slots=True)
class LibriCandidate:
    sample_id: str
    audio_source: Path
    text: str
    duration_seconds: float
    speaker_id: str
    chapter_id: str
    partition: str
    archive_md5: str
    archive_sha256: str
    upstream_path: str


@dataclass(frozen=True, slots=True)
class AmiToken:
    start: float
    end: float
    text: str
    speaker: str


LIBRISPEECH_TEST_CLEAN = DownloadSpec(
    name="test-clean.tar.gz",
    url="https://www.openslr.org/resources/12/test-clean.tar.gz",
    md5="32fa31d27d2e1cad72775fee3f4849a9",
)
LIBRISPEECH_TEST_OTHER = DownloadSpec(
    name="test-other.tar.gz",
    url="https://www.openslr.org/resources/12/test-other.tar.gz",
    md5="fb5a50374b501bb3bac4815ee91d3135",
)
AMI_ANNOTATIONS = DownloadSpec(
    name="ami_public_manual_1.6.2.zip",
    url=(
        "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/"
        "ami_public_manual_1.6.2.zip"
    ),
)


def _hash_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_within(parent: Path, child: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _require_regular_file(path: Path, description: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{description} not found: {resolved}")
    if resolved.is_symlink():
        raise ValueError(f"{description} must not be a symbolic link: {resolved}")
    return resolved


def _verify_download(path: Path, spec: DownloadSpec) -> None:
    if path.stat().st_size <= 0:
        raise ValueError(f"Downloaded file is empty: {path}")
    if spec.md5 is not None:
        actual = _hash_file(path, "md5")
        if actual != spec.md5:
            raise ValueError(
                f"Integrity check failed for {path.name}: expected MD5 {spec.md5}, got {actual}. "
                "The file was not used."
            )


def _download(spec: DownloadSpec, destination: Path, *, offline: bool) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        _verify_download(destination, spec)
        print(f"Using cached download: {destination}")
        return destination
    if offline:
        raise FileNotFoundError(
            f"Offline mode is enabled and the required cache file is absent: {destination}"
        )

    partial = destination.with_name(f"{destination.name}.part")
    for attempt in range(1, 6):
        try:
            existing = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": f"NumenBenchmarkImporter/{IMPORTER_VERSION}"}
            if existing:
                headers["Range"] = f"bytes={existing}-"
            request = urllib.request.Request(spec.url, headers=headers)
            print(
                f"Downloading {spec.name}"
                + (f" (resume at {existing} bytes)" if existing else "")
                + f": {spec.url}"
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                status = getattr(response, "status", response.getcode())
                append = existing > 0 and status == 206
                mode = "ab" if append else "wb"
                if existing and not append:
                    existing = 0
                expected = response.headers.get("Content-Length")
                expected_bytes = None if expected is None else int(expected) + existing
                _copy_download_stream(response, partial, mode, existing, expected_bytes)
            if spec.md5 is not None:
                actual_md5 = _hash_file(partial, "md5")
                if actual_md5 != spec.md5:
                    rejected = partial.with_name(
                        f"{partial.name}.rejected-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
                    )
                    os.replace(partial, rejected)
                    raise RuntimeError(
                        f"Downloaded {spec.name} failed MD5 verification: expected {spec.md5}, "
                        f"got {actual_md5}. Rejected file retained at {rejected}."
                    )
            os.replace(partial, destination)
            _verify_download(destination, spec)
            return destination
        except (OSError, urllib.error.URLError, ValueError) as exc:
            if attempt == 5:
                raise RuntimeError(f"Could not download {spec.url}: {exc}") from exc
            delay = 2 ** (attempt - 1)
            print(f"Download attempt {attempt} failed: {exc}. Retrying in {delay}s.")
            time.sleep(delay)
    raise AssertionError("Unreachable download retry state")


def _copy_download_stream(
    source: BinaryIO,
    destination: Path,
    mode: str,
    existing: int,
    expected_bytes: int | None,
) -> None:
    copied = existing
    next_report = copied + 32 * 1024 * 1024
    with destination.open(mode) as output:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            copied += len(chunk)
            if copied >= next_report:
                print(f"  received {copied / (1024 * 1024):.1f} MiB")
                next_report = copied + 32 * 1024 * 1024
        output.flush()
        os.fsync(output.fileno())
    if expected_bytes is not None and copied != expected_bytes:
        raise OSError(f"Incomplete response: expected {expected_bytes} bytes, received {copied}.")


def acquire_file(
    spec: DownloadSpec,
    provided_path: Path | None,
    cache_downloads: Path,
    *,
    offline: bool,
) -> Path:
    if provided_path is not None:
        source = _require_regular_file(provided_path, spec.name)
        _verify_download(source, spec)
        print(f"Using provided file: {source}")
        return source
    return _download(spec, cache_downloads / spec.name, offline=offline)


def _validate_tar_member(member: tarfile.TarInfo) -> None:
    path = PurePosixPath(member.name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe path in TAR archive: {member.name!r}")
    if not (member.isfile() or member.isdir()):
        raise ValueError(f"Unsupported TAR member type: {member.name!r}")


def safe_extract_tar(archive: Path, destination: Path, *, archive_identity: str) -> Path:
    marker = destination / ".numen-extraction.json"
    if marker.is_file():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if payload.get("archive_sha256") == archive_identity:
            print(f"Using cached extraction: {destination}")
            return destination

    temporary = destination.with_name(f"{destination.name}.tmp-{uuid.uuid4().hex}")
    temporary.mkdir(parents=True, exist_ok=False)
    try:
        with tarfile.open(archive, "r:gz") as bundle:
            members = bundle.getmembers()
            for member in members:
                _validate_tar_member(member)
            print(f"Extracting {archive.name} into cache: {destination}")
            bundle.extractall(temporary, members=members, filter="data")
        write_json(
            temporary / marker.name,
            {
                "archive_sha256": archive_identity,
                "archive_name": archive.name,
                "importer_version": IMPORTER_VERSION,
            },
        )
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(temporary, destination)
        return destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def flac_duration_seconds(path: Path) -> float:
    with path.open("rb") as stream:
        if stream.read(4) != b"fLaC":
            raise ValueError(f"Not a FLAC file: {path}")
        while True:
            header = stream.read(4)
            if len(header) != 4:
                raise ValueError(f"FLAC STREAMINFO block not found: {path}")
            is_last = bool(header[0] & 0x80)
            block_type = header[0] & 0x7F
            length = int.from_bytes(header[1:4], "big")
            block = stream.read(length)
            if len(block) != length:
                raise ValueError(f"Truncated FLAC metadata: {path}")
            if block_type == 0:
                if length != 34:
                    raise ValueError(f"Invalid FLAC STREAMINFO length in {path}")
                packed = int.from_bytes(block[10:18], "big")
                sample_rate = packed >> 44
                total_samples = packed & ((1 << 36) - 1)
                if sample_rate <= 0 or total_samples <= 0:
                    raise ValueError(f"Invalid FLAC duration metadata: {path}")
                return total_samples / sample_rate
            if is_last:
                raise ValueError(f"FLAC STREAMINFO block not found: {path}")


def _read_librispeech_transcripts(partition_root: Path) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    for transcript_file in sorted(partition_root.rglob("*.trans.txt")):
        for line_number, raw_line in enumerate(
            transcript_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            sample_id, separator, text = raw_line.partition(" ")
            if not separator or not sample_id or not text.strip():
                raise ValueError(
                    f"Malformed LibriSpeech transcript at {transcript_file}:{line_number}"
                )
            if sample_id in transcripts:
                raise ValueError(f"Duplicate LibriSpeech transcript id: {sample_id}")
            transcripts[sample_id] = text.strip()
    if not transcripts:
        raise ValueError(f"No LibriSpeech transcripts found below {partition_root}")
    return transcripts


def discover_librispeech(
    extracted_root: Path,
    *,
    partition: str,
    archive_md5: str,
    archive_sha256: str,
) -> list[LibriCandidate]:
    candidates = list(extracted_root.rglob(partition))
    partition_roots = [item for item in candidates if item.is_dir() and item.parent.name == "LibriSpeech"]
    if len(partition_roots) != 1:
        raise ValueError(
            f"Expected one LibriSpeech/{partition} directory in {extracted_root}, "
            f"found {len(partition_roots)}."
        )
    partition_root = partition_roots[0]
    transcripts = _read_librispeech_transcripts(partition_root)
    result: list[LibriCandidate] = []
    prefix = "tc" if partition == "test-clean" else "to"
    for audio in sorted(partition_root.rglob("*.flac")):
        upstream_id = audio.stem
        parts = upstream_id.split("-")
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"Unexpected LibriSpeech filename: {audio.name}")
        if upstream_id not in transcripts:
            raise ValueError(f"Missing transcript for LibriSpeech audio: {audio}")
        speaker_id, chapter_id, _ = parts
        result.append(
            LibriCandidate(
                sample_id=f"ls_{prefix}_{upstream_id.replace('-', '_')}",
                audio_source=audio,
                text=transcripts[upstream_id],
                duration_seconds=round(flac_duration_seconds(audio), 6),
                speaker_id=speaker_id,
                chapter_id=chapter_id,
                partition=partition,
                archive_md5=archive_md5,
                archive_sha256=archive_sha256,
                upstream_path=audio.relative_to(extracted_root).as_posix(),
            )
        )
    if not result:
        raise ValueError(f"No FLAC files found in {partition_root}")
    return result


def _interleave_groups(
    groups: dict[str, list[LibriCandidate]], limit: int
) -> list[LibriCandidate]:
    ordered_groups = sorted(groups)
    queues = {key: sorted(groups[key], key=lambda item: item.sample_id) for key in ordered_groups}
    selected: list[LibriCandidate] = []
    index = 0
    while ordered_groups and (limit == 0 or len(selected) < limit):
        key = ordered_groups[index]
        selected.append(queues[key].pop(0))
        if not queues[key]:
            ordered_groups.pop(index)
            if not ordered_groups:
                break
            index %= len(ordered_groups)
        else:
            index = (index + 1) % len(ordered_groups)
    return selected


def split_librispeech(
    candidates: Sequence[LibriCandidate], clips_per_split: int
) -> dict[CorpusSplit, list[LibriCandidate]]:
    by_speaker: dict[str, list[LibriCandidate]] = defaultdict(list)
    for item in candidates:
        by_speaker[item.speaker_id].append(item)
    if len(by_speaker) < len(SPLITS):
        raise ValueError("At least three LibriSpeech speakers are required for leakage-safe splits.")

    totals = {split: 0.0 for split in SPLITS}
    assignments: dict[CorpusSplit, dict[str, list[LibriCandidate]]] = {
        split: {} for split in SPLITS
    }
    ordered_speakers = sorted(
        by_speaker,
        key=lambda speaker: (-sum(item.duration_seconds for item in by_speaker[speaker]), speaker),
    )
    for speaker in ordered_speakers:
        split = min(SPLITS, key=lambda candidate: (totals[candidate], SPLITS.index(candidate)))
        assignments[split][speaker] = by_speaker[speaker]
        totals[split] += sum(item.duration_seconds for item in by_speaker[speaker])

    selected = {
        split: _interleave_groups(assignments[split], clips_per_split) for split in SPLITS
    }
    if any(not items for items in selected.values()):
        raise ValueError("LibriSpeech selection produced an empty split.")
    return selected


def _simple_reference(
    text: str,
    *,
    source_revision: str,
    license_name: str,
    source_url: str,
    metadata: dict[str, object],
) -> BenchmarkReference:
    return BenchmarkReference(
        text=text,
        schema_version=REFERENCE_SCHEMA_VERSION,
        revision=1,
        provenance=ReferenceProvenance(
            annotation_policy_version=ANNOTATION_POLICY_VERSION,
            normalization_policy_version=NORMALIZATION_POLICY_VERSION,
            source_revision=source_revision,
            annotation_tool=IMPORTER_ID,
            annotation_tool_version=IMPORTER_VERSION,
            metadata={
                "license": license_name,
                "source_url": source_url,
                **metadata,
            },
        ),
        metadata={
            "scaffolded": True,
            "review_required": True,
            "timing_status": "not_annotated",
        },
    )


def import_librispeech_items(
    selected: dict[CorpusSplit, list[LibriCandidate]],
) -> list[ImportedItem]:
    items: list[ImportedItem] = []
    for split in SPLITS:
        for candidate in selected[split]:
            difficulty = (
                SampleDifficulty.EASY
                if candidate.partition == "test-clean"
                else SampleDifficulty.HARD
            )
            reference = _simple_reference(
                candidate.text,
                source_revision=f"librispeech-slr12:{candidate.partition}:{candidate.sample_id}",
                license_name="CC BY 4.0",
                source_url="https://www.openslr.org/12/",
                metadata={
                    "archive_md5": candidate.archive_md5,
                    "archive_sha256": candidate.archive_sha256,
                    "upstream_audio_path": candidate.upstream_path,
                },
            )
            items.append(
                ImportedItem(
                    sample_id=candidate.sample_id,
                    audio_source=candidate.audio_source,
                    reference=reference,
                    language="en",
                    duration_seconds=candidate.duration_seconds,
                    split=split,
                    source_group_id=(
                        f"source:librispeech:{candidate.speaker_id}:{candidate.chapter_id}"
                    ),
                    speaker_group_ids=(f"speaker:librispeech:{candidate.speaker_id}",),
                    tags=("librispeech", candidate.partition, "read_speech"),
                    expected_speakers=1,
                    contains_music=False,
                    contains_code_switching=False,
                    difficulty=difficulty,
                    metadata={
                        "scaffolded": True,
                        "review_required": True,
                        "dataset": "LibriSpeech",
                        "partition": candidate.partition,
                        "upstream_path": candidate.upstream_path,
                    },
                )
            )
    return items


def _find_common_voice_files(root: Path) -> tuple[Path, Path]:
    resolved = root.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Common Voice directory not found: {resolved}")
    direct = resolved / "validated.tsv"
    matches = [direct] if direct.is_file() else sorted(resolved.rglob("validated.tsv"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one validated.tsv below {resolved}, found {len(matches)}. "
            "Pass the extracted Russian release directory directly."
        )
    clips = matches[0].parent / "clips"
    if not clips.is_dir():
        raise FileNotFoundError(f"Common Voice clips directory not found: {clips}")
    return matches[0], clips


def _stable_group_splits(groups: Iterable[str]) -> dict[str, CorpusSplit]:
    ordered = sorted(
        set(groups),
        key=lambda value: (hashlib.sha256(value.encode("utf-8")).hexdigest(), value),
    )
    return {group: SPLITS[index % len(SPLITS)] for index, group in enumerate(ordered)}


def _probe_duration(path: Path) -> float:
    import subprocess

    try:
        process = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe is required to import Common Voice audio.") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Could not probe media duration: {path}") from exc
    try:
        duration = float(process.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"ffprobe returned an invalid duration for {path}") from exc
    if duration <= 0:
        raise RuntimeError(f"ffprobe returned a non-positive duration for {path}")
    return round(duration, 6)


def import_common_voice_items(
    root: Path,
    *,
    clips_per_split: int,
    release_name: str,
) -> list[ImportedItem]:
    tsv_path, clips_root = _find_common_voice_files(root)
    rows_by_speaker: dict[str, list[dict[str, str]]] = defaultdict(list)
    with tsv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"client_id", "path", "sentence"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"Common Voice TSV must contain {sorted(required)}; got {reader.fieldnames}."
            )
        for row in reader:
            speaker = (row.get("client_id") or "").strip()
            relative_path = (row.get("path") or "").strip()
            sentence = (row.get("sentence") or "").strip()
            if speaker and relative_path and sentence:
                rows_by_speaker[speaker].append(
                    {"client_id": speaker, "path": relative_path, "sentence": sentence}
                )
    if len(rows_by_speaker) < len(SPLITS):
        raise ValueError("Common Voice import requires at least three non-empty speaker groups.")

    assignments = _stable_group_splits(rows_by_speaker)
    by_split: dict[CorpusSplit, dict[str, list[dict[str, str]]]] = {
        split: {} for split in SPLITS
    }
    for speaker, rows in rows_by_speaker.items():
        by_split[assignments[speaker]][speaker] = sorted(rows, key=lambda row: row["path"])

    selected: dict[CorpusSplit, list[dict[str, str]]] = {split: [] for split in SPLITS}
    for split in SPLITS:
        speakers = sorted(by_split[split])
        queues = {speaker: list(by_split[split][speaker]) for speaker in speakers}
        index = 0
        while speakers and (clips_per_split == 0 or len(selected[split]) < clips_per_split):
            speaker = speakers[index]
            selected[split].append(queues[speaker].pop(0))
            if not queues[speaker]:
                speakers.pop(index)
                if not speakers:
                    break
                index %= len(speakers)
            else:
                index = (index + 1) % len(speakers)
        if not selected[split]:
            raise ValueError(f"Common Voice selection produced an empty {split.value} split.")

    result: list[ImportedItem] = []
    for split in SPLITS:
        for row in selected[split]:
            audio = (clips_root / row["path"]).resolve()
            if not _is_within(clips_root, audio) or not audio.is_file():
                raise FileNotFoundError(f"Common Voice clip is missing or unsafe: {row['path']}")
            clip_digest = hashlib.sha256(row["path"].encode("utf-8")).hexdigest()[:16]
            speaker_digest = hashlib.sha256(row["client_id"].encode("utf-8")).hexdigest()[:16]
            sample_id = f"cv_ru_{clip_digest}"
            reference = _simple_reference(
                row["sentence"],
                source_revision=f"common-voice:{release_name}:{row['path']}",
                license_name="CC0 1.0; verify the terms bundled with the selected release",
                source_url="https://commonvoice.mozilla.org/datasets",
                metadata={"upstream_audio_path": row["path"], "release": release_name},
            )
            result.append(
                ImportedItem(
                    sample_id=sample_id,
                    audio_source=audio,
                    reference=reference,
                    language="ru",
                    duration_seconds=_probe_duration(audio),
                    split=split,
                    source_group_id=f"source:commonvoice:{clip_digest}",
                    speaker_group_ids=(f"speaker:commonvoice:{speaker_digest}",),
                    tags=("common_voice", "scripted_speech", "ru"),
                    expected_speakers=1,
                    contains_music=False,
                    contains_code_switching=False,
                    difficulty=SampleDifficulty.MEDIUM,
                    metadata={
                        "scaffolded": True,
                        "review_required": True,
                        "dataset": "Mozilla Common Voice",
                        "release": release_name,
                        "upstream_path": row["path"],
                        "speaker_id_is_pseudonymous_hash": True,
                    },
                )
            )
    return result


def _ami_audio_spec(meeting: str) -> DownloadSpec:
    return DownloadSpec(
        name=f"{meeting}.Mix-Headset.wav",
        url=(
            "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/"
            f"{meeting}/audio/{meeting}.Mix-Headset.wav"
        ),
    )


def _wave_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as stream:
            rate = stream.getframerate()
            if rate <= 0 or stream.getnframes() <= 0:
                raise ValueError(f"Invalid WAV metadata: {path}")
            return stream.getnframes() / rate
    except wave.Error as exc:
        raise ValueError(f"Invalid WAV file: {path}") from exc


def _xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_ami_speaker_words(payload: bytes, speaker: str) -> list[AmiToken]:
    root = ElementTree.fromstring(payload)
    words: list[AmiToken] = []
    for element in root.iter():
        if _xml_local_name(element.tag) != "w":
            continue
        text = "".join(element.itertext()).strip()
        if not text:
            continue
        start_raw = element.attrib.get("starttime")
        end_raw = element.attrib.get("endtime")
        is_punctuation = element.attrib.get("punc", "").lower() == "true"
        if is_punctuation or start_raw is None or end_raw is None:
            if words:
                previous = words[-1]
                words[-1] = replace(previous, text=f"{previous.text}{text}")
            continue
        start = float(start_raw)
        end = float(end_raw)
        if end <= start:
            if words:
                previous = words[-1]
                words[-1] = replace(previous, text=f"{previous.text}{text}")
            continue
        words.append(AmiToken(start=start, end=end, text=text, speaker=speaker))
    return words


def _ami_segments(tokens: Sequence[AmiToken], duration: float) -> tuple[ReferenceSegment, ...]:
    sorted_tokens = sorted(tokens, key=lambda item: (item.start, item.end, item.speaker, item.text))
    groups: list[list[AmiToken]] = []
    for token in sorted_tokens:
        clipped = AmiToken(
            start=max(0.0, min(token.start, duration)),
            end=max(0.0, min(token.end, duration)),
            text=token.text,
            speaker=token.speaker,
        )
        if clipped.end <= clipped.start:
            continue
        if (
            groups
            and groups[-1][-1].speaker == clipped.speaker
            and clipped.start - groups[-1][-1].end <= 0.5
        ):
            groups[-1].append(clipped)
        else:
            groups.append([clipped])

    segments: list[ReferenceSegment] = []
    word_index = 1
    for segment_index, group in enumerate(groups, start=1):
        words: list[ReferenceWord] = []
        for token in group:
            words.append(
                ReferenceWord(
                    start=round(token.start, 3),
                    end=round(token.end, 3),
                    word=token.text,
                    speaker=token.speaker,
                    word_id=f"word-{word_index:06d}",
                )
            )
            word_index += 1
        segments.append(
            ReferenceSegment(
                start=min(word.start for word in words),
                end=max(word.end for word in words),
                text=" ".join(word.word for word in words),
                speaker=group[0].speaker,
                words=tuple(words),
                segment_id=f"segment-{segment_index:06d}",
            )
        )
    return tuple(segments)


def _ami_silence_regions(
    tokens: Sequence[AmiToken], duration: float, minimum_gap: float = 1.0
) -> tuple[ReferenceRegion, ...]:
    intervals = sorted(
        (max(0.0, item.start), min(duration, item.end))
        for item in tokens
        if min(duration, item.end) > max(0.0, item.start)
    )
    merged: list[list[float]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    regions: list[ReferenceRegion] = []
    cursor = 0.0
    for start, end in merged:
        if start - cursor >= minimum_gap:
            regions.append(
                ReferenceRegion(
                    start=round(cursor, 3),
                    end=round(start, 3),
                    label="annotation_gap_candidate",
                    region_id=f"silence-{len(regions) + 1:06d}",
                )
            )
        cursor = max(cursor, end)
    if duration - cursor >= minimum_gap:
        regions.append(
            ReferenceRegion(
                start=round(cursor, 3),
                end=round(duration, 3),
                label="annotation_gap_candidate",
                region_id=f"silence-{len(regions) + 1:06d}",
            )
        )
    return tuple(regions)


def import_ami_item(
    annotations_zip: Path,
    audio_path: Path,
    *,
    meeting: str,
    split: CorpusSplit = CorpusSplit.TEST,
) -> ImportedItem:
    duration = round(_wave_duration(audio_path), 6)
    tokens: list[AmiToken] = []
    speakers: set[str] = set()
    archive_sha256 = sha256_file(annotations_zip)
    with zipfile.ZipFile(annotations_zip) as bundle:
        bad_member = bundle.testzip()
        if bad_member is not None:
            raise ValueError(f"AMI annotation ZIP failed CRC validation at {bad_member}")
        pattern = re.compile(rf"(?:^|/){re.escape(meeting)}\.([A-Za-z0-9]+)\.words\.xml$")
        matches: list[tuple[str, str]] = []
        for name in bundle.namelist():
            match = pattern.search(name.replace("\\", "/"))
            if match:
                matches.append((name, match.group(1)))
        if not matches:
            raise ValueError(f"No word annotations for AMI meeting {meeting} were found.")
        for name, speaker_code in sorted(matches):
            speaker = f"AMI_{speaker_code}"
            speakers.add(speaker)
            tokens.extend(_parse_ami_speaker_words(bundle.read(name), speaker))
    if not tokens:
        raise ValueError(f"AMI meeting {meeting} has no usable timed words.")

    segments = _ami_segments(tokens, duration)
    reference = BenchmarkReference(
        text=" ".join(segment.text for segment in segments),
        segments=segments,
        silence_regions=_ami_silence_regions(tokens, duration),
        speakers=tuple(sorted(speakers)),
        schema_version=REFERENCE_SCHEMA_VERSION,
        revision=1,
        provenance=ReferenceProvenance(
            annotation_policy_version=ANNOTATION_POLICY_VERSION,
            normalization_policy_version=NORMALIZATION_POLICY_VERSION,
            source_revision=f"ami_public_manual_1.6.2:{meeting}",
            annotation_tool=IMPORTER_ID,
            annotation_tool_version=IMPORTER_VERSION,
            metadata={
                "license": "CC BY 4.0",
                "source_url": "https://groups.inf.ed.ac.uk/ami/corpus/",
                "annotations_archive_sha256": archive_sha256,
                "silence_regions_are_automatic_candidates": True,
            },
        ),
        metadata={
            "scaffolded": True,
            "review_required": True,
            "upstream_manual_annotations": True,
            "silence_review_required": True,
        },
    )
    family = meeting[:-1]
    return ImportedItem(
        sample_id=f"ami_en_{meeting}_mix_headset",
        audio_source=audio_path,
        reference=reference,
        language="en",
        duration_seconds=duration,
        split=split,
        source_group_id=f"source:ami:{meeting}",
        speaker_group_ids=tuple(
            f"speaker:ami:{family}:{speaker.removeprefix('AMI_')}" for speaker in sorted(speakers)
        ),
        tags=("ami", "meeting", "multi_speaker", "mix_headset"),
        expected_speakers=len(speakers),
        contains_music=False,
        contains_code_switching=False,
        difficulty=SampleDifficulty.HARD,
        metadata={
            "scaffolded": True,
            "review_required": True,
            "dataset": "AMI Meeting Corpus",
            "meeting_id": meeting,
            "microphone": "Mix-Headset",
            "upstream_manual_annotations": True,
        },
    )


def _copy_source_licenses(extraction_roots: Sequence[Path], destination: Path) -> None:
    copied: set[str] = set()
    for extraction_root in extraction_roots:
        for name in ("LICENSE.TXT", "README.TXT", "SPEAKERS.TXT"):
            matches = sorted(extraction_root.rglob(name))
            if not matches:
                continue
            source = matches[0]
            output_name = name if name not in copied else f"{extraction_root.name}-{name}"
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination / output_name)
            copied.add(output_name)


def _annotation_record() -> AnnotationRecord:
    return AnnotationRecord(
        state=AnnotationState.DRAFT,
        tool_name=IMPORTER_ID,
        tool_version=IMPORTER_VERSION,
        policy_version=ANNOTATION_POLICY_VERSION,
        notes=(
            "Automatically imported upstream reference; independent listening, timing review, "
            "and lifecycle promotion are required."
        ),
    )


def _backup_existing(paths: Sequence[Path], benchmarks_root: Path) -> tuple[Path | None, list[tuple[Path, Path]]]:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return None, []
    symbolic_links = [path for path in existing if path.is_symlink()]
    if symbolic_links:
        formatted = ", ".join(str(path) for path in symbolic_links)
        raise ValueError(f"Refusing to replace symbolic-link destinations: {formatted}")
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_root = benchmarks_root / ".benchmark-backups" / f"{timestamp}-{uuid.uuid4().hex[:8]}"
    moved: list[tuple[Path, Path]] = []
    for source in existing:
        relative = source.relative_to(benchmarks_root)
        backup = backup_root / relative
        backup.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, backup)
        moved.append((source, backup))
    return backup_root, moved


def _rollback_outputs(
    generated_paths: Sequence[Path], moved: Sequence[tuple[Path, Path]]
) -> None:
    for path in generated_paths:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists() or path.is_symlink():
            path.unlink(missing_ok=True)
    for original, backup in reversed(moved):
        original.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists():
            os.replace(backup, original)


def materialize_corpus(
    *,
    project_root: Path,
    manifest_path: Path,
    dataset_key: str,
    corpus_id: str,
    corpus_version: str,
    items: Sequence[ImportedItem],
    extraction_roots: Sequence[Path],
    force: bool,
) -> tuple[Path, Path | None]:
    benchmarks_root = project_root / "benchmarks"
    support_paths = {
        "annotation_guide": benchmarks_root / "ANNOTATION_GUIDE.md",
        "normalization_policy": benchmarks_root / "NORMALIZATION_V1.json",
        "data_governance": benchmarks_root / "DATA_GOVERNANCE_TEMPLATE.json",
    }
    missing_support = [str(path) for path in support_paths.values() if not path.is_file()]
    if missing_support:
        formatted = "\n".join(f"- {path}" for path in missing_support)
        raise FileNotFoundError(
            "Benchmark governance artifacts must exist before corpus materialization:\n"
            f"{formatted}"
        )
    support_digests = {name: sha256_file(path) for name, path in support_paths.items()}
    samples_root = benchmarks_root / "samples" / dataset_key
    references_root = benchmarks_root / "references" / dataset_key
    report_path = benchmarks_root / f"{dataset_key}.import-report.local.json"
    generated_paths = (samples_root, references_root, manifest_path, report_path)
    existing = [path for path in generated_paths if path.exists()]
    if existing and not force:
        formatted = "\n".join(f"- {path}" for path in existing)
        raise FileExistsError(
            "Benchmark import destination already exists. Nothing was changed. "
            "Choose another -DatasetKey/-ManifestPath, or use -Force to create a backup:\n"
            f"{formatted}"
        )

    backup_root: Path | None = None
    moved: list[tuple[Path, Path]] = []
    if force:
        backup_root, moved = _backup_existing(generated_paths, benchmarks_root)
    try:
        samples_root.mkdir(parents=True, exist_ok=False)
        references_root.mkdir(parents=True, exist_ok=False)
        _copy_source_licenses(extraction_roots, samples_root / "_SOURCE_DOCUMENTS")

        samples: list[BenchmarkSample] = []
        seen_ids: set[str] = set()
        for item in sorted(items, key=lambda value: (value.split.value, value.sample_id)):
            if item.sample_id in seen_ids:
                raise ValueError(f"Duplicate imported sample id: {item.sample_id}")
            seen_ids.add(item.sample_id)
            split_samples = samples_root / item.split.value
            split_references = references_root / item.split.value
            split_samples.mkdir(parents=True, exist_ok=True)
            split_references.mkdir(parents=True, exist_ok=True)
            audio_destination = split_samples / f"{item.sample_id}{item.audio_source.suffix.lower()}"
            reference_destination = split_references / f"{item.sample_id}.v2.json"
            shutil.copy2(item.audio_source, audio_destination)
            if sha256_file(audio_destination) != sha256_file(item.audio_source):
                raise OSError(f"Post-copy SHA-256 mismatch: {audio_destination}")
            reference = replace(
                item.reference,
                provenance=replace(
                    item.reference.provenance,
                    annotation_guide_digest=support_digests["annotation_guide"],
                    normalization_policy_digest=support_digests["normalization_policy"],
                ),
            )
            save_benchmark_reference(reference_destination, reference)
            samples.append(
                BenchmarkSample(
                    sample_id=item.sample_id,
                    audio_path=audio_destination.relative_to(benchmarks_root).as_posix(),
                    reference_path=reference_destination.relative_to(benchmarks_root).as_posix(),
                    audio_sha256=sha256_file(audio_destination),
                    reference_sha256=sha256_file(reference_destination),
                    reference_schema_version=REFERENCE_SCHEMA_VERSION,
                    language=item.language,
                    duration_seconds=item.duration_seconds,
                    split=item.split,
                    source_group_id=item.source_group_id,
                    speaker_group_ids=item.speaker_group_ids,
                    tags=item.tags,
                    expected_speakers=item.expected_speakers,
                    contains_music=item.contains_music,
                    contains_code_switching=item.contains_code_switching,
                    difficulty=item.difficulty,
                    annotation=_annotation_record(),
                    audio_size_bytes=audio_destination.stat().st_size,
                    reference_size_bytes=reference_destination.stat().st_size,
                    metadata=item.metadata,
                )
            )

        manifest = CorpusManifest(
            corpus_id=corpus_id,
            corpus_version=corpus_version,
            samples=tuple(samples),
            schema_version=CORPUS_SCHEMA_VERSION,
            description=(
                "Automatically assembled public benchmark draft. Upstream references require "
                "independent human review before any release qualification."
            ),
            metadata={
                "scaffolded": True,
                "review_required": True,
                "importer_id": IMPORTER_ID,
                "importer_version": IMPORTER_VERSION,
                "dataset_key": dataset_key,
            },
            annotation_policy_version=ANNOTATION_POLICY_VERSION,
            normalization_policy_version=NORMALIZATION_POLICY_VERSION,
            state=CorpusState.DRAFT,
            tier1_languages=tuple(sorted({item.language for item in items})),
            annotation_guide_path="ANNOTATION_GUIDE.md",
            annotation_guide_digest=support_digests["annotation_guide"],
            normalization_policy_path="NORMALIZATION_V1.json",
            normalization_policy_digest=support_digests["normalization_policy"],
            data_governance_path="DATA_GOVERNANCE_TEMPLATE.json",
            data_governance_digest=support_digests["data_governance"],
        )
        save_corpus_manifest(manifest_path, manifest)
        loaded = load_corpus_manifest(manifest_path)
        validation = validate_corpus_manifest(loaded, manifest_path)
        write_json(
            report_path,
            {
                "schema_version": 1,
                "importer_id": IMPORTER_ID,
                "importer_version": IMPORTER_VERSION,
                "manifest": manifest_path.relative_to(project_root).as_posix(),
                "manifest_sha256": sha256_file(manifest_path),
                "corpus_identity": loaded.identity,
                "sample_count": len(samples),
                "duration_seconds": round(sum(sample.duration_seconds for sample in samples), 6),
                "samples_by_split": {
                    split.value: sum(sample.split == split for sample in samples) for split in SPLITS
                },
                "languages": sorted({sample.language for sample in samples}),
                "validation": validation.to_dict(),
                "release_qualified": False,
                "human_review_required": True,
            },
        )
        if not validation.valid:
            details = "; ".join(f"{issue.code}: {issue.message}" for issue in validation.errors)
            raise ValueError(f"Generated corpus did not pass validation: {details}")
        return report_path, backup_root
    except Exception:
        _rollback_outputs(generated_paths, moved)
        raise


def _resolve_manifest(project_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    resolved = (project_root / path).resolve() if not path.is_absolute() else path.resolve()
    benchmarks_root = (project_root / "benchmarks").resolve()
    if resolved.parent != benchmarks_root:
        raise ValueError(
            "ManifestPath must point directly inside the project's benchmarks directory so that "
            "relative media paths remain portable."
        )
    if resolved.suffix.lower() != ".json":
        raise ValueError("ManifestPath must use the .json extension.")
    if not resolved.name.lower().endswith(".local.json"):
        raise ValueError(
            "ManifestPath must end with .local.json. This protects checked-in corpus manifests."
        )
    return resolved


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely download and assemble a local Stage 9 public benchmark draft."
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--manifest", default="benchmarks/corpus.public-smoke.local.json")
    parser.add_argument("--dataset-key", default="public_seed")
    parser.add_argument("--corpus-id", default="numen-public-seed")
    parser.add_argument("--corpus-version", default="1.0.0-draft.1")
    parser.add_argument("--clips-per-split", type=int, default=12)
    parser.add_argument("--test-clean-archive")
    parser.add_argument("--include-test-other", action="store_true")
    parser.add_argument("--test-other-archive")
    parser.add_argument("--include-ami", action="store_true")
    parser.add_argument("--ami-meeting", default="ES2004a")
    parser.add_argument("--common-voice-root")
    parser.add_argument("--common-voice-release", default="local-release")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    project_root = Path(args.project_root).expanduser().resolve()
    if not (project_root / "main.py").is_file() or not (project_root / "app" / "evaluation").is_dir():
        raise ValueError(f"Not a Numen project root: {project_root}")
    if not DATASET_KEY_RE.fullmatch(args.dataset_key):
        raise ValueError("DatasetKey must contain only letters, digits, dot, underscore, or hyphen.")
    if args.clips_per_split < 0:
        raise ValueError("ClipsPerSplit must be zero (all clips) or a positive integer.")
    if not AMI_MEETING_RE.fullmatch(args.ami_meeting):
        raise ValueError("AmiMeeting must look like ES2004a.")
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_downloads = cache_dir / "downloads"
    cache_extracted = cache_dir / "extracted"
    cache_extracted.mkdir(parents=True, exist_ok=True)
    manifest_path = _resolve_manifest(project_root, args.manifest)

    extraction_roots: list[Path] = []
    clean_archive = acquire_file(
        LIBRISPEECH_TEST_CLEAN,
        None if args.test_clean_archive is None else Path(args.test_clean_archive),
        cache_downloads,
        offline=args.offline,
    )
    clean_sha256 = sha256_file(clean_archive)
    clean_root = safe_extract_tar(
        clean_archive,
        cache_extracted / f"librispeech-test-clean-{LIBRISPEECH_TEST_CLEAN.md5}",
        archive_identity=clean_sha256,
    )
    extraction_roots.append(clean_root)
    libri_candidates = discover_librispeech(
        clean_root,
        partition="test-clean",
        archive_md5=LIBRISPEECH_TEST_CLEAN.md5 or "",
        archive_sha256=clean_sha256,
    )

    if args.include_test_other:
        other_archive = acquire_file(
            LIBRISPEECH_TEST_OTHER,
            None if args.test_other_archive is None else Path(args.test_other_archive),
            cache_downloads,
            offline=args.offline,
        )
        other_sha256 = sha256_file(other_archive)
        other_root = safe_extract_tar(
            other_archive,
            cache_extracted / f"librispeech-test-other-{LIBRISPEECH_TEST_OTHER.md5}",
            archive_identity=other_sha256,
        )
        extraction_roots.append(other_root)
        libri_candidates.extend(
            discover_librispeech(
                other_root,
                partition="test-other",
                archive_md5=LIBRISPEECH_TEST_OTHER.md5 or "",
                archive_sha256=other_sha256,
            )
        )

    selected_librispeech = split_librispeech(libri_candidates, args.clips_per_split)
    items = import_librispeech_items(selected_librispeech)

    if args.common_voice_root:
        items.extend(
            import_common_voice_items(
                Path(args.common_voice_root),
                clips_per_split=args.clips_per_split,
                release_name=args.common_voice_release,
            )
        )

    if args.include_ami:
        annotations = acquire_file(
            AMI_ANNOTATIONS,
            None,
            cache_downloads,
            offline=args.offline,
        )
        audio_spec = _ami_audio_spec(args.ami_meeting)
        ami_audio = acquire_file(audio_spec, None, cache_downloads, offline=args.offline)
        items.append(import_ami_item(annotations, ami_audio, meeting=args.ami_meeting))

    report_path, backup_root = materialize_corpus(
        project_root=project_root,
        manifest_path=manifest_path,
        dataset_key=args.dataset_key,
        corpus_id=args.corpus_id,
        corpus_version=args.corpus_version,
        items=items,
        extraction_roots=extraction_roots,
        force=args.force,
    )
    total_duration = sum(item.duration_seconds for item in items)
    print()
    print("Benchmark draft prepared successfully.")
    print(f"Manifest: {manifest_path}")
    print(f"Import report: {report_path}")
    print(f"Samples: {len(items)}")
    print(f"Duration: {total_duration / 60:.2f} minutes")
    print("State: draft (human review is required before full_release)")
    if backup_root is not None:
        print(f"Previous generated data backup: {backup_root}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("ERROR: benchmark import was cancelled; generated project outputs were rolled back.", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
