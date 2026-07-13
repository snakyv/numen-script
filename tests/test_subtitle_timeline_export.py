from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

from app.core.models import TranscriptResult, TranscriptSegment
from app.export.exporters import export_all, export_srt, export_vtt
from app.export.subtitle_cues import SubtitleCuePolicy, build_subtitle_track

_WORD_RE = re.compile(r"[\w']+", flags=re.UNICODE)


def _segments_with_real_stage7_overlap() -> list[TranscriptSegment]:
    return [
        TranscriptSegment(id=1, start=0.0, end=1.88, text="Hi, my name is Vitaly."),
        TranscriptSegment(id=2, start=1.88, end=4.08, text="I'm 20 years old."),
        TranscriptSegment(
            id=3,
            start=4.08,
            end=17.68,
            text=(
                "I'm Ukrainian, but now I live in Spain and I'm studying informational "
                "system and technologies my university. Also I'm a football player and "
                "member of one volunteer organization."
            ),
        ),
        TranscriptSegment(
            id=4,
            start=25.936,
            end=57.52,
            text=(
                "For me, this project is like a huge opportunity to myself to improve my "
                "soft skills to improve my creativity that I can show my creativity to "
                "people not hide this inside of me because some ways it's difficult to "
                "show what you want to show."
            ),
        ),
        TranscriptSegment(
            id=5,
            start=52.801,
            end=54.672,
            text="It's only on your mind.",
        ),
        TranscriptSegment(
            id=6,
            start=55.312,
            end=69.776,
            text=(
                "And I know that this project can help me with this and I can show this "
                "project my experience, my experience in Spain with my volunteer "
                "organization."
            ),
        ),
        TranscriptSegment(id=7, start=71.216, end=72.416, text="So, uh."),
        TranscriptSegment(
            id=8,
            start=74.368,
            end=96.544,
            text=(
                "For me, it's really good one opportunity to improve my creativity, "
                "improve my soft skills and to grow up with another guys who can help me "
                "and I can help them."
            ),
        ),
        TranscriptSegment(
            id=9,
            start=96.544,
            end=100.384,
            text="That's what I want to tell you.",
        ),
    ]


def _result(segments: list[TranscriptSegment]) -> TranscriptResult:
    return TranscriptResult(
        input_file="audio_example1.MOV",
        source_stem="audio_example1",
        total_duration=101.705,
        detected_language="en",
        language_probability=0.99,
        profile_name="realtime_quality",
        model_size="medium",
        device="cpu",
        compute_type="int8",
        segments=segments,
        settings={},
        created_at_utc="2026-07-13T00:00:00Z",
    )


def _tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _WORD_RE.finditer(text)]


def _timestamp_seconds(value: str) -> float:
    hours, minutes, seconds = value.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _srt_intervals(path: Path) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if " --> " not in line:
            continue
        start, end = line.split(" --> ", maxsplit=1)
        intervals.append((_timestamp_seconds(start), _timestamp_seconds(end)))
    return intervals


def _assert_monotonic(intervals: list[tuple[float, float]]) -> None:
    previous_end = 0.0
    for start, end in intervals:
        assert start >= previous_end
        assert end > start
        previous_end = end


def test_subtitle_track_repairs_real_nested_interval_and_preserves_words() -> None:
    segments = _segments_with_real_stage7_overlap()
    original_payload = [segment.to_dict() for segment in segments]
    policy = SubtitleCuePolicy()

    track = build_subtitle_track(
        segments,
        audio_duration_seconds=101.705,
        policy=policy,
    )

    assert track.report.overlap_repairs == 1
    assert track.report.clipped_previous_boundaries == 1
    assert track.report.shifted_next_boundaries == 0
    assert track.report.source_token_count == track.report.cue_token_count
    assert track.report.warnings == ()
    assert len(track.cues) > len(segments)
    assert [segment.to_dict() for segment in segments] == original_payload

    source_tokens = _tokens(" ".join(segment.text for segment in segments))
    cue_tokens = _tokens(" ".join(cue.text for cue in track.cues))
    assert cue_tokens == source_tokens

    previous_end = 0.0
    for cue in track.cues:
        assert cue.start >= previous_end
        assert cue.end > cue.start
        assert cue.duration <= policy.max_duration_seconds + 1e-6
        assert cue.word_count <= policy.max_words
        assert cue.character_count <= policy.max_characters
        visible_lines = cue.display_text().splitlines()
        assert len(visible_lines) <= policy.max_lines
        assert all(len(line) <= policy.max_line_characters for line in visible_lines)
        previous_end = cue.end


def test_srt_and_vtt_use_timeline_safe_cues_not_readable_segment_boundaries(
    tmp_path: Path,
) -> None:
    segments = _segments_with_real_stage7_overlap()
    result = _result(segments)
    srt_path = tmp_path / "result.srt"
    vtt_path = tmp_path / "result.vtt"

    export_srt(result, srt_path)
    export_vtt(result, vtt_path)

    srt_intervals = _srt_intervals(srt_path)
    _assert_monotonic(srt_intervals)
    assert len(srt_intervals) > len(segments)
    assert max(end - start for start, end in srt_intervals) <= 7.001

    vtt_intervals = []
    for line in vtt_path.read_text(encoding="utf-8").splitlines():
        if " --> " not in line:
            continue
        start, end = line.split(" --> ", maxsplit=1)
        vtt_intervals.append((_timestamp_seconds(start), _timestamp_seconds(end)))
    _assert_monotonic(vtt_intervals)
    assert vtt_intervals == srt_intervals


def test_export_all_publishes_subtitle_manifest_and_preserves_readable_json(
    tmp_path: Path,
) -> None:
    segments = _segments_with_real_stage7_overlap()
    result = _result(segments)
    paths = SimpleNamespace(
        base_dir=tmp_path,
        txt_path=tmp_path / "result.txt",
        txt_timestamps_path=tmp_path / "result_timestamps.txt",
        srt_path=tmp_path / "result.srt",
        vtt_path=tmp_path / "result.vtt",
        ass_path=tmp_path / "result.ass",
        csv_path=tmp_path / "result.csv",
        json_path=tmp_path / "result.json",
        markdown_path=tmp_path / "result.md",
        html_path=tmp_path / "result.html",
        lrc_path=tmp_path / "result.lrc",
        docx_path=tmp_path / "result.docx",
    )
    config = SimpleNamespace(
        export_txt=True,
        export_txt_timestamps=True,
        export_srt=True,
        export_vtt=True,
        export_ass=False,
        export_csv=False,
        export_json=True,
        export_markdown=False,
        export_html=False,
        export_lrc=False,
        export_docx=False,
    )

    saved = export_all(result, paths, config)

    assert "subtitle_cues" in saved
    subtitle_payload = json.loads(saved["subtitle_cues"].read_text(encoding="utf-8"))
    assert subtitle_payload["kind"] == "timeline_safe_subtitle_track"
    assert subtitle_payload["report"]["overlap_repairs"] == 1
    assert subtitle_payload["report"]["source_token_count"] == subtitle_payload["report"][
        "cue_token_count"
    ]

    readable_payload = json.loads(paths.json_path.read_text(encoding="utf-8"))
    assert len(readable_payload["segments"]) == len(segments)
    assert readable_payload["segments"][3]["end"] == 57.52
    assert readable_payload["segments"][4]["start"] == 52.801

    intervals = _srt_intervals(paths.srt_path)
    _assert_monotonic(intervals)
    assert len(intervals) == subtitle_payload["report"]["cue_count"]


def test_subtitle_policy_keeps_speaker_prefix_within_visible_line_limit() -> None:
    segment = TranscriptSegment(
        id=1,
        start=0.0,
        end=12.0,
        speaker="SPEAKER_01",
        text=(
            "This sentence is intentionally long enough to require multiple subtitle "
            "cues while keeping the speaker label readable."
        ),
    )

    track = build_subtitle_track([segment], audio_duration_seconds=12.0)

    assert len(track.cues) >= 2
    for cue in track.cues:
        lines = cue.display_text().splitlines()
        assert len(lines) <= track.policy.max_lines
        assert all(len(line) <= track.policy.max_line_characters for line in lines)


def test_export_stage_version_invalidates_pre_timeline_safe_cache() -> None:
    from app.pipeline.stages.export import ExportStage

    assert ExportStage.stage_version == "3"


def test_subtitle_implementation_source_is_available_for_export_fingerprint() -> None:
    from app.pipeline.runner import _source_path

    path = _source_path("export", "subtitle_cues.py")
    assert path.is_file()
    assert path.as_posix().endswith("app/export/subtitle_cues.py")
