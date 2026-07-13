from __future__ import annotations

from app.core.models import (
    SpeechSilenceGap,
    SpeechWindow,
    SpeechWindowPlan,
    TranscriptSegment,
    TranscriptWord,
)
from app.media.chunker import build_smart_chunk_plan
from app.postprocess.segment_refiner import refine_segments
from app.postprocess.sentence_splitter import split_segment_into_sentences


def test_sentence_splitter_interpolates_timestamps_without_words() -> None:
    segment = TranscriptSegment(id=1, start=0.0, end=10.0, text="Hello world. Second sentence!")

    pieces = split_segment_into_sentences(segment)

    assert len(pieces) == 2
    assert pieces[0].start == 0.0
    assert pieces[-1].end == 10.0
    assert pieces[0].text.endswith(".")


def test_sentence_splitter_uses_word_timestamps_when_available() -> None:
    segment = TranscriptSegment(
        id=1,
        start=0.0,
        end=4.0,
        text="Hello world. Bye now.",
        words=[
            TranscriptWord(0.1, 0.4, "Hello"),
            TranscriptWord(0.5, 0.9, "world"),
            TranscriptWord(2.0, 2.3, "Bye"),
            TranscriptWord(2.4, 2.8, "now"),
        ],
    )

    pieces = split_segment_into_sentences(segment)

    assert len(pieces) == 2
    assert pieces[0].start == 0.1
    assert pieces[1].start == 2.0


def test_segment_refiner_merges_micro_segments_same_speaker() -> None:
    segments = [
        TranscriptSegment(id=1, start=0.0, end=0.5, text="Yes", speaker="SPEAKER_00"),
        TranscriptSegment(id=2, start=0.6, end=2.0, text="that works.", speaker="SPEAKER_00"),
    ]

    refined = refine_segments(segments)

    assert len(refined) == 1
    assert refined[0].speaker == "SPEAKER_00"
    assert "Yes" in refined[0].text


def test_smart_chunker_splits_long_window_at_internal_pause() -> None:
    plan = SpeechWindowPlan(
        enabled=True,
        sample_rate=16000,
        total_duration_seconds=80.0,
        raw_window_count=2,
        speech_duration_seconds=60.0,
        windows=[
            SpeechWindow(
                start=0.0,
                end=70.0,
                speech_duration_seconds=60.0,
                internal_silences=[SpeechSilenceGap(start=32.0, end=38.0)],
            )
        ],
    )

    chunks = build_smart_chunk_plan(80.0, 900, 2, speech_plan=plan, max_speech_window_seconds=30.0)

    assert len(chunks) >= 2
    assert chunks[0].end <= 32.0
    assert chunks[1].start >= 38.0
    assert all(chunk.source == "vad" for chunk in chunks)
