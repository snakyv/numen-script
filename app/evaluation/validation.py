from __future__ import annotations

import re
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.evaluation.corpus import BenchmarkReference, load_benchmark_reference
from app.evaluation.manifest import CorpusManifest, CorpusSplit, sha256_file

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LANGUAGE_RE = re.compile(r"^(auto|[a-z]{2,3}(?:-[A-Z]{2})?)$")


@dataclass(frozen=True, slots=True)
class CorpusValidationIssue:
    severity: str
    code: str
    message: str
    sample_id: str | None = None


@dataclass(frozen=True, slots=True)
class CorpusValidationReport:
    issues: tuple[CorpusValidationIssue, ...]
    sample_count: int

    @property
    def errors(self) -> tuple[CorpusValidationIssue, ...]:
        return tuple(item for item in self.issues if item.severity == "error")

    @property
    def warnings(self) -> tuple[CorpusValidationIssue, ...]:
        return tuple(item for item in self.issues if item.severity == "warning")

    @property
    def valid(self) -> bool:
        return not self.errors

    def raise_for_errors(self) -> None:
        if self.valid:
            return
        lines = [f"[{item.code}] {item.message}" for item in self.errors]
        raise ValueError("Invalid benchmark corpus:\n" + "\n".join(lines))


def _validate_intervals(reference: BenchmarkReference, duration: float, sample_id: str) -> list[CorpusValidationIssue]:
    issues: list[CorpusValidationIssue] = []
    groups: tuple[tuple[str, Sequence[Any]], ...] = (
        ("segments", reference.segments),
        ("words", reference.words),
        ("silence_regions", reference.silence_regions),
        ("boundary_events", reference.boundary_events),
    )
    for group_name, items in groups:
        previous_start = -1.0
        for index, item in enumerate(items):
            start = float(item.start)
            end = float(item.end)
            if start < 0.0 or end <= start or end > duration + 0.25:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "invalid_interval",
                        f"{group_name}[{index}] has invalid interval {start:.3f}..{end:.3f} for duration {duration:.3f}.",
                        sample_id,
                    )
                )
            if start < previous_start:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "non_monotonic_intervals",
                        f"{group_name} is not sorted by start time.",
                        sample_id,
                    )
                )
            previous_start = start
    return issues



def _probe_duration(path: Path) -> float | None:
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as stream:
                rate = stream.getframerate()
                return stream.getnframes() / rate if rate > 0 else None
        except (wave.Error, OSError):
            return None
    try:
        from app.media.probe import get_media_duration_seconds

        return float(get_media_duration_seconds(path))
    except Exception:
        return None

def validate_corpus_manifest(manifest: CorpusManifest, manifest_path: Path | str) -> CorpusValidationReport:
    root = Path(manifest_path).expanduser().resolve().parent
    issues: list[CorpusValidationIssue] = []
    seen_ids: set[str] = set()
    sha_splits: dict[str, set[CorpusSplit]] = {}

    if not manifest.samples:
        issues.append(CorpusValidationIssue("warning", "empty_corpus", "Corpus contains no samples."))

    for sample in manifest.samples:
        if sample.sample_id in seen_ids:
            issues.append(
                CorpusValidationIssue("error", "duplicate_sample_id", "Duplicate sample_id.", sample.sample_id)
            )
        seen_ids.add(sample.sample_id)

        if not _SHA256_RE.fullmatch(sample.audio_sha256):
            issues.append(
                CorpusValidationIssue("error", "invalid_sha256", "audio_sha256 must contain 64 lowercase hex characters.", sample.sample_id)
            )
        if not _LANGUAGE_RE.fullmatch(sample.language):
            issues.append(
                CorpusValidationIssue("error", "invalid_language", f"Unsupported language code: {sample.language}", sample.sample_id)
            )
        if sample.duration_seconds <= 0.0:
            issues.append(
                CorpusValidationIssue("error", "invalid_duration", "duration_seconds must be > 0.", sample.sample_id)
            )
        if sample.expected_speakers is not None and sample.expected_speakers <= 0:
            issues.append(
                CorpusValidationIssue("error", "invalid_speaker_count", "expected_speakers must be > 0.", sample.sample_id)
            )

        audio_path = (root / sample.audio_path).resolve()
        reference_path = (root / sample.reference_path).resolve()
        if root not in audio_path.parents or root not in reference_path.parents:
            issues.append(
                CorpusValidationIssue("error", "path_escape", "Audio/reference path escapes corpus directory.", sample.sample_id)
            )
            continue
        if not audio_path.is_file():
            issues.append(
                CorpusValidationIssue("error", "missing_audio", f"Audio file does not exist: {sample.audio_path}", sample.sample_id)
            )
        else:
            actual_sha = sha256_file(audio_path)
            if actual_sha != sample.audio_sha256:
                issues.append(
                    CorpusValidationIssue(
                        "error",
                        "audio_hash_mismatch",
                        f"Expected {sample.audio_sha256}, got {actual_sha}.",
                        sample.sample_id,
                    )
                )
            actual_duration = _probe_duration(audio_path)
            if actual_duration is None:
                issues.append(
                    CorpusValidationIssue(
                        "warning",
                        "duration_not_verified",
                        "Could not independently verify media duration.",
                        sample.sample_id,
                    )
                )
            else:
                tolerance = max(0.5, sample.duration_seconds * 0.02)
                if abs(actual_duration - sample.duration_seconds) > tolerance:
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "duration_mismatch",
                            f"Declared duration {sample.duration_seconds:.3f}s differs from measured "
                            f"{actual_duration:.3f}s beyond tolerance {tolerance:.3f}s.",
                            sample.sample_id,
                        )
                    )
        if not reference_path.is_file():
            issues.append(
                CorpusValidationIssue("error", "missing_reference", f"Reference does not exist: {sample.reference_path}", sample.sample_id)
            )
        else:
            try:
                reference = load_benchmark_reference(reference_path)
                issues.extend(_validate_intervals(reference, sample.duration_seconds, sample.sample_id))
                if not reference.text and not reference.silence_regions:
                    issues.append(
                        CorpusValidationIssue(
                            "error",
                            "empty_reference",
                            "Reference must contain text or explicitly labelled silence regions.",
                            sample.sample_id,
                        )
                    )
            except Exception as exc:
                issues.append(
                    CorpusValidationIssue("error", "invalid_reference", str(exc), sample.sample_id)
                )

        sha_splits.setdefault(sample.audio_sha256, set()).add(sample.split)

    for digest, splits in sha_splits.items():
        if CorpusSplit.CALIBRATION in splits and (
            CorpusSplit.VALIDATION in splits or CorpusSplit.TEST in splits
        ):
            issues.append(
                CorpusValidationIssue(
                    "error",
                    "split_leakage",
                    f"Audio hash {digest[:12]} appears in calibration and validation/test splits.",
                )
            )

    return CorpusValidationReport(tuple(issues), len(manifest.samples))
