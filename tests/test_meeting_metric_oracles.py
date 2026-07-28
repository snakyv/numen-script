from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.evaluation.diarization_metrics import calculate_diarization_metrics
from app.evaluation.meeting_metrics import (
    calculate_meeting_word_metrics,
    calculate_standard_diarization_metrics,
    canonical_seglst,
)
from app.evaluation.qualification import (
    execution_qualification_issues,
    load_qualification_policy,
)


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None


def test_canonical_seglst_has_stable_meeteval_fields() -> None:
    records = canonical_seglst(
        (Segment(0.0, 1.0, " hello world ", "speaker-a"),),
        session_id="meeting-1",
    )

    assert records == [
        {
            "session_id": "meeting-1",
            "speaker": "speaker-a",
            "start_time": 0.0,
            "end_time": 1.0,
            "words": "hello world",
            "segment_index": 0,
        }
    ]


def test_hungarian_mapping_remains_exact_above_eight_speakers() -> None:
    references = tuple(
        Segment(float(index), float(index + 1), f"word-{index}", f"reference-{index}") for index in range(10)
    )
    hypotheses = tuple(
        Segment(float(index), float(index + 1), f"word-{index}", f"hypothesis-{9 - index}")
        for index in range(10)
    )

    result = calculate_diarization_metrics(
        references,
        hypotheses,
        audio_duration_seconds=10.0,
        frame_seconds=0.05,
        prefer_standard_scorer=False,
    )

    assert result.der == pytest.approx(0.0)
    assert result.jer == pytest.approx(0.0)
    assert len(result.speaker_mapping) == 10


def test_pyannote_standard_scorer_golden_speaker_permutation() -> None:
    pytest.importorskip("pyannote.metrics")
    references = (
        Segment(0.0, 1.0, "one", "A"),
        Segment(1.0, 2.0, "two", "B"),
    )
    hypotheses = (
        Segment(0.0, 1.0, "one", "Y"),
        Segment(1.0, 2.0, "two", "X"),
    )

    result = calculate_standard_diarization_metrics(references, hypotheses)

    assert result.status == "measured"
    assert result.der == pytest.approx(0.0)
    assert result.jer == pytest.approx(0.0)
    assert result.speaker_confusion_seconds == pytest.approx(0.0)
    assert result.missed_speech_seconds == pytest.approx(0.0)
    assert result.false_alarm_seconds == pytest.approx(0.0)


def test_meeteval_adapter_is_exact_or_explicitly_unavailable() -> None:
    references = (
        Segment(0.0, 1.0, "hello world", "A"),
        Segment(1.0, 2.0, "second turn", "B"),
    )
    hypotheses = (
        Segment(0.0, 1.0, "hello world", "Y"),
        Segment(1.0, 2.0, "second turn", "X"),
    )

    result = calculate_meeting_word_metrics(references, hypotheses, session_id="meeting")

    if result.status == "unavailable":
        assert result.cpwer is None
        assert "MeetEval scorer is unavailable" in str(result.reason)
    else:
        assert result.status == "measured", result.reason
        assert result.cpwer == pytest.approx(0.0)
        assert result.tcpwer == pytest.approx(0.0)
        assert result.cp_errors == 0
        assert result.tcp_errors == 0


def test_meeteval_numeric_oracle_one_substitution() -> None:
    pytest.importorskip("meeteval")
    references = (
        Segment(0.0, 1.0, "one two", "A"),
        Segment(1.0, 2.0, "three four", "B"),
    )
    hypotheses = (
        Segment(0.0, 1.0, "one wrong", "Y"),
        Segment(1.0, 2.0, "three four", "X"),
    )

    result = calculate_meeting_word_metrics(references, hypotheses, session_id="oracle-sub")

    assert result.status == "measured", result.reason
    assert result.scorer_version == "0.4.3"
    assert result.cp_errors == 1
    assert result.tcp_errors == 1
    assert result.cpwer == pytest.approx(0.25)
    assert result.tcpwer == pytest.approx(0.25)


def test_meeteval_numeric_oracle_distinguishes_time_constrained_swap() -> None:
    pytest.importorskip("meeteval")
    references = (
        Segment(0.0, 1.0, "one two", "A"),
        Segment(1.0, 2.0, "three four", "B"),
    )
    hypotheses = (
        Segment(0.0, 1.0, "three four", "Y"),
        Segment(1.0, 2.0, "one two", "X"),
    )

    result = calculate_meeting_word_metrics(references, hypotheses, session_id="oracle-time")

    assert result.status == "measured", result.reason
    assert result.cpwer == pytest.approx(0.0)
    assert result.tcpwer == pytest.approx(1.0)
    assert result.cp_errors == 0
    assert result.tcp_errors == 4


def test_empty_speaker_hypotheses_are_diagnostic_not_pass_evidence() -> None:
    pytest.importorskip("meeteval")
    pytest.importorskip("pyannote.metrics")
    references = (
        Segment(0.0, 1.0, "one", "A"),
        Segment(1.0, 2.0, "two", "B"),
    )
    meeting = calculate_meeting_word_metrics(references, (), session_id="oracle-empty")
    diarization = calculate_standard_diarization_metrics(references, ())

    assert meeting.cpwer == pytest.approx(1.0)
    assert meeting.tcpwer == pytest.approx(1.0)
    assert "cannot qualify as a pass" in str(meeting.reason)
    assert diarization.der == pytest.approx(1.0)
    assert diarization.jer == pytest.approx(1.0)
    assert "cannot qualify as a diarization pass" in str(diarization.reason)

    policy = load_qualification_policy("multi_speaker_quality")
    sample = {
        "sample_id": "meeting-empty",
        "status": "completed",
        "expected_speakers": 2,
        "metrics": {
            "diarization": {
                "reference_speaker_count": 2,
                "hypothesis_speaker_count": 0,
                "scorer": "pyannote.metrics",
                "scorer_status": "measured",
            },
            "meeting": {
                "reference_speakers": 2,
                "hypothesis_speakers": 0,
                "scorer": "MeetEval",
                "status": "measured",
            },
            "alignment": {"reference_words": 2, "matched_words": 2},
        },
    }
    issues = execution_qualification_issues(
        [sample],
        policy,
        configuration={
            "transcriber": {
                "diarize": False,
                "align_words": False,
                "hf_token_configured": False,
            }
        },
    )

    assert any("no speaker hypotheses" in issue for issue in issues)
    assert any("diarize=false" in issue for issue in issues)
    assert any("align_words=true" in issue for issue in issues)

    missing_configuration = execution_qualification_issues([sample], policy)
    assert any("configuration evidence is unavailable" in issue for issue in missing_configuration)
