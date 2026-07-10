from __future__ import annotations

import pytest

from app.evaluation.metrics import (
    BoundaryReferenceSegment,
    calculate_boundary_quality_metrics,
)


def test_boundary_metrics_measure_deletions_short_recall_and_timestamps() -> None:
    references = [
        BoundaryReferenceSegment(0.0, 0.5, "Да"),
        BoundaryReferenceSegment(2.0, 3.0, "Hello world"),
    ]
    hypotheses = [
        BoundaryReferenceSegment(0.05, 0.45, "Да"),
        BoundaryReferenceSegment(2.1, 2.9, "world"),
    ]

    metrics = calculate_boundary_quality_metrics(
        references,
        hypotheses,
        audio_duration_seconds=10.0,
    )

    assert metrics.reference_segment_count == 2
    assert metrics.matched_segment_count == 2
    assert metrics.short_utterance_count == 2
    assert metrics.short_utterance_recall == 1.0
    assert metrics.first_token_deletion_rate == 0.5
    assert metrics.last_token_deletion_rate == 0.0
    assert metrics.timestamp_boundary_mae_seconds == pytest.approx(0.075)


def test_boundary_metrics_detect_overlap_duplicate_words_per_hour() -> None:
    references = [BoundaryReferenceSegment(0.0, 4.0, "hello world again")]
    hypotheses = [
        BoundaryReferenceSegment(0.0, 2.0, "hello world"),
        BoundaryReferenceSegment(1.5, 4.0, "world again"),
    ]

    metrics = calculate_boundary_quality_metrics(
        references,
        hypotheses,
        audio_duration_seconds=3600.0,
    )

    assert metrics.duplicate_words_per_audio_hour == 1.0


def test_boundary_metrics_handle_empty_reference_without_division_errors() -> None:
    metrics = calculate_boundary_quality_metrics(
        [],
        [],
        audio_duration_seconds=0.0,
    )

    assert metrics.boundary_wer is None
    assert metrics.first_token_deletion_rate is None
    assert metrics.last_token_deletion_rate is None
    assert metrics.short_utterance_recall is None
    assert metrics.duplicate_words_per_audio_hour == 0.0
