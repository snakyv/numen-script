from __future__ import annotations

from dataclasses import dataclass

from app.evaluation.timing_invariants import validate_nested_words, validate_timing_sequence


@dataclass(frozen=True)
class Interval:
    start: float
    end: float


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    words: tuple[Interval, ...]


def test_timing_sequence_reports_nonmonotonic_overlap_zero_and_outside() -> None:
    summary = validate_timing_sequence(
        (
            Interval(0.0, 0.5),
            Interval(0.4, 0.6),
            Interval(0.3, 0.3),
            Interval(1.8, 2.1),
        ),
        path="words",
        duration_seconds=2.0,
    )

    assert not summary.valid
    assert summary.overlap_count == 2
    assert summary.non_monotonic_count == 1
    assert summary.zero_duration_count == 1
    assert summary.outside_duration_count == 1
    assert {item.code for item in summary.issues} >= {
        "overlap",
        "non_monotonic",
        "non_positive_duration",
        "outside_duration",
    }


def test_nested_word_validation_is_scoped_to_each_parent_segment() -> None:
    summary = validate_nested_words(
        (
            Segment(0.0, 1.0, (Interval(0.1, 0.4), Interval(0.5, 0.9))),
            Segment(1.0, 2.0, (Interval(0.9, 1.2), Interval(1.2, 1.2))),
        )
    )

    assert summary.outside_parent_count == 1
    assert summary.zero_duration_count == 1
    assert summary.item_count == 4


def test_overlap_can_be_explicitly_allowed_for_multi_speaker_streams() -> None:
    summary = validate_timing_sequence(
        (Interval(0.0, 1.0), Interval(0.5, 1.5)),
        path="speaker_turns",
        allow_overlap=True,
    )

    assert summary.valid
    assert summary.overlap_count == 0
