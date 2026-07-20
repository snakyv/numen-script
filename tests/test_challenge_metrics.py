from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from app.core.models import TranscriptResult
from app.evaluation.challenge_metrics import (
    calculate_interval_detection_metrics,
    calculate_subtitle_diagnostics,
)
from app.evaluation.identity import sha256_file
from app.evaluation.runner import _vad_evidence
from app.storage.manifest import write_json


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    text: str = "speech"


def test_interval_detection_uses_exact_unions_without_double_counting() -> None:
    result = calculate_interval_detection_metrics(
        (Interval(0.0, 2.0),),
        (Interval(0.0, 1.5), Interval(1.0, 2.5)),
        duration_seconds=3.0,
    )

    assert result.reference_seconds == pytest.approx(2.0)
    assert result.hypothesis_seconds == pytest.approx(2.5)
    assert result.true_positive_seconds == pytest.approx(2.0)
    assert result.false_alarm_seconds == pytest.approx(0.5)
    assert result.missed_seconds == pytest.approx(0.0)
    assert result.precision == pytest.approx(0.8)
    assert result.recall == pytest.approx(1.0)


def _result(manifest_path: Path) -> TranscriptResult:
    return TranscriptResult(
        input_file="sample.wav",
        source_stem="sample",
        total_duration=1.0,
        detected_language="en",
        language_probability=1.0,
        profile_name="balanced",
        model_size="medium",
        device="cpu",
        compute_type="int8",
        segments=[],
        settings={"pipeline_manifest_path": str(manifest_path)},
        created_at_utc="2026-07-20T00:00:00+00:00",
    )


def test_vad_evidence_reads_hashed_segmentation_plan_and_removes_internal_silence(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "pipeline_artifacts" / "segmentation.json"
    write_json(
        artifact,
        {
            "stage_id": "segmentation",
            "stage_version": "3",
            "artifact_schema_version": "1",
            "value": {
                "effective_owner": "external_vad",
                "speech_window_plan_hash": "a" * 64,
                "speech_window_plan": {
                    "enabled": True,
                    "algorithm": "fixture-vad",
                    "windows": [
                        {
                            "start": 0.0,
                            "end": 1.0,
                            "content_start": 0.1,
                            "content_end": 0.9,
                            "internal_silences": [{"start": 0.4, "end": 0.5}],
                        }
                    ],
                },
            },
        },
    )
    manifest = tmp_path / "pipeline_manifest.json"
    write_json(
        manifest,
        {
            "stages": {
                "segmentation": {
                    "artifacts": [
                        {
                            "path": "pipeline_artifacts/segmentation.json",
                            "size_bytes": artifact.stat().st_size,
                            "sha256": sha256_file(artifact),
                        }
                    ]
                }
            }
        },
    )

    evidence = _vad_evidence(_result(manifest))

    assert evidence["status"] == "measured"
    assert evidence["source"] == "external_vad_speech_window_plan"
    assert evidence["speech_intervals"] == [
        {"start": 0.1, "end": 0.4},
        {"start": 0.5, "end": 0.9},
    ]

    artifact.write_text("{}\n", encoding="utf-8")
    tampered = _vad_evidence(_result(manifest))
    assert tampered["status"] == "failed"
    assert "does not match" in tampered["reason"]


def test_subtitle_diagnostics_reports_speed_and_timing_violations() -> None:
    result = calculate_subtitle_diagnostics(
        (
            Interval(0.0, 1.0, "x" * 30),
            Interval(0.8, 0.8, "zero"),
        ),
        max_characters_per_second=20.0,
    )

    assert result.cue_count == 2
    assert result.reading_speed_violation_count == 1
    assert result.timing_violation_count >= 2
