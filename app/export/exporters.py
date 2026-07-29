from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from app.core.models import TranscriptResult, TranscriptSegment
from app.export.subtitle_cues import (
    SubtitleCue,
    SubtitleTrack,
    build_subtitle_track,
    write_subtitle_track,
)
from app.export.time_format import format_ass_time, format_timestamp


def _speaker_prefix(segment: TranscriptSegment) -> str:
    return f"{segment.speaker}: " if segment.speaker else ""


def export_txt(result: TranscriptResult, output_path: Path) -> None:
    output_path.write_text(result.full_text(include_speakers=True) + "\n", encoding="utf-8")


def _cue_speaker_prefix(cue: SubtitleCue) -> str:
    return f"{cue.speaker}: " if cue.speaker else ""


def _subtitle_track(result: TranscriptResult, track: SubtitleTrack | None) -> SubtitleTrack:
    return track or build_subtitle_track(
        result.segments,
        audio_duration_seconds=result.total_duration,
    )


def export_txt_with_timestamps(
    result: TranscriptResult,
    output_path: Path,
    *,
    track: SubtitleTrack | None = None,
) -> None:
    lines = []
    for cue in _subtitle_track(result, track).cues:
        lines.append(
            f"[{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}] "
            f"{_cue_speaker_prefix(cue)}{cue.text.replace(chr(10), ' ')}"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_srt(
    result: TranscriptResult,
    output_path: Path,
    *,
    track: SubtitleTrack | None = None,
) -> None:
    output_path.write_text(render_srt(result, track=track), encoding="utf-8")


def render_srt(
    result: TranscriptResult,
    *,
    track: SubtitleTrack | None = None,
) -> str:
    """Render SRT in memory using the same canonical subtitle timeline."""

    blocks = []
    for cue in _subtitle_track(result, track).cues:
        start = format_timestamp(cue.start, decimal_marker=",")
        end = format_timestamp(cue.end, decimal_marker=",")
        blocks.append(
            f"{cue.index}\n{start} --> {end}\n"
            f"{_cue_speaker_prefix(cue)}{cue.text}"
        )
    return "\n\n".join(blocks) + "\n"


def export_vtt(
    result: TranscriptResult,
    output_path: Path,
    *,
    track: SubtitleTrack | None = None,
) -> None:
    output_path.write_text(render_vtt(result, track=track), encoding="utf-8")


def render_vtt(
    result: TranscriptResult,
    *,
    track: SubtitleTrack | None = None,
) -> str:
    """Render WebVTT in memory using the same canonical subtitle timeline."""

    blocks = ["WEBVTT", ""]
    for cue in _subtitle_track(result, track).cues:
        blocks.append(f"{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}")
        blocks.append(f"{_cue_speaker_prefix(cue)}{cue.text}")
        blocks.append("")
    return "\n".join(blocks)


def export_ass(
    result: TranscriptResult,
    output_path: Path,
    *,
    track: SubtitleTrack | None = None,
) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,80,80,80,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for cue in _subtitle_track(result, track).cues:
        text = cue.text.replace("\n", "\\N")
        name = cue.speaker or ""
        events.append(
            f"Dialogue: 0,{format_ass_time(cue.start)},{format_ass_time(cue.end)},"
            f"Default,{name},0,0,0,,{text}"
        )
    output_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def export_csv(result: TranscriptResult, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "start", "end", "speaker", "text", "quality_flags", "avg_logprob", "no_speech_prob", "compression_ratio"])
        for s in result.segments:
            writer.writerow([
                s.id,
                f"{s.start:.3f}",
                f"{s.end:.3f}",
                s.speaker or "",
                s.text,
                ";".join(s.quality_flags),
                s.avg_logprob,
                s.no_speech_prob,
                s.compression_ratio,
            ])


def export_json(result: TranscriptResult, output_path: Path) -> None:
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def export_markdown(result: TranscriptResult, output_path: Path) -> None:
    lines = [f"# Transcript: {Path(result.input_file).name}", ""]
    lines.append(f"- Duration: {format_timestamp(result.total_duration)}")
    lines.append(f"- Language: {result.detected_language}")
    lines.append(f"- Profile: {result.profile_name}")
    lines.append("")
    if result.summary:
        lines.append("## Summary")
        lines.append(result.summary.get("short_summary", ""))
        lines.append("")
        if result.summary.get("keywords"):
            lines.append("**Keywords:** " + ", ".join(result.summary["keywords"]))
            lines.append("")
    lines.append("## Transcript")
    for s in result.segments:
        if s.text.strip():
            lines.append(f"**[{format_timestamp(s.start)}] {_speaker_prefix(s)}** {s.text.strip()}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_html(result: TranscriptResult, output_path: Path) -> None:
    rows = []
    for s in result.segments:
        if not s.text.strip():
            continue
        rows.append(
            f"<section class='segment' data-start='{s.start:.3f}'>"
            f"<div class='time'>{format_timestamp(s.start)} → {format_timestamp(s.end)}</div>"
            f"<div class='speaker'>{html.escape(s.speaker or '')}</div>"
            f"<textarea>{html.escape(s.text.strip())}</textarea>"
            f"<div class='flags'>{html.escape(', '.join(s.quality_flags))}</div>"
            f"</section>"
        )
    title = html.escape(Path(result.input_file).name)
    newline_separator = json.dumps("\n")
    doc = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Transcript editor - {title}</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; background: #f7f5ef; color: #242424; }}
.header {{ display:flex; justify-content:space-between; align-items:center; gap:16px; }}
.segment {{ background:white; border:1px solid #ddd; border-radius:12px; padding:12px; margin:10px 0; box-shadow:0 1px 3px rgba(0,0,0,.05); }}
.time {{ color:#6b6b6b; font-size:13px; }}
.speaker {{ font-weight:bold; color:#4a5b36; margin:4px 0; }}
textarea {{ width:100%; min-height:68px; border:1px solid #ddd; border-radius:8px; padding:8px; font-size:15px; }}
.flags {{ color:#a05a00; font-size:12px; margin-top:4px; }}
button {{ border:0; border-radius:8px; padding:8px 12px; cursor:pointer; }}
</style>
</head>
<body>
<div class="header"><h1>{title}</h1><button onclick="downloadText()">Download edited TXT</button></div>
<p>Клик по сегменту показывает таймкод. Текст можно редактировать прямо здесь.</p>
{''.join(rows)}
<script>
function downloadText() {{
  const lines = [...document.querySelectorAll('.segment')].map(s => s.querySelector('textarea').value.trim()).filter(Boolean);
  const blob = new Blob([lines.join({newline_separator})], {{type:'text/plain;charset=utf-8'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'edited_transcript.txt';
  a.click();
}}
document.querySelectorAll('.segment').forEach(s => s.addEventListener('click', () => console.log('start', s.dataset.start)));
</script>
</body>
</html>"""
    output_path.write_text(doc, encoding="utf-8")


def export_lrc(
    result: TranscriptResult,
    output_path: Path,
    *,
    track: SubtitleTrack | None = None,
) -> None:
    lines = []
    for cue in _subtitle_track(result, track).cues:
        timestamp = format_timestamp(
            cue.start,
            always_include_hours=False,
            decimal_marker=".",
        )
        text = cue.text.replace("\n", " ")
        lines.append(f"[{timestamp}]{_cue_speaker_prefix(cue)}{text}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_docx(result: TranscriptResult, output_path: Path) -> None:
    try:
        from docx import Document
    except Exception as exc:
        raise RuntimeError("Для DOCX export нужен python-docx. Выполните: pip install python-docx") from exc
    doc = Document()
    doc.add_heading(f"Transcript: {Path(result.input_file).name}", level=1)
    doc.add_paragraph(f"Duration: {format_timestamp(result.total_duration)}")
    doc.add_paragraph(f"Language: {result.detected_language}")
    doc.add_paragraph(f"Profile: {result.profile_name}")
    if result.summary:
        doc.add_heading("Summary", level=2)
        doc.add_paragraph(result.summary.get("short_summary", ""))
    doc.add_heading("Transcript", level=2)
    for s in result.segments:
        if s.text.strip():
            p = doc.add_paragraph()
            p.add_run(f"[{format_timestamp(s.start)}] {_speaker_prefix(s)}").bold = True
            p.add_run(s.text.strip())
    doc.save(output_path)


def export_all(result: TranscriptResult, paths, config) -> dict[str, Path]:
    saved: dict[str, Path] = {}
    timed_export_enabled = any(
        (
            config.export_txt_timestamps,
            config.export_srt,
            config.export_vtt,
            config.export_ass,
            config.export_lrc,
        )
    )
    subtitle_track = (
        build_subtitle_track(
            result.segments,
            audio_duration_seconds=result.total_duration,
        )
        if timed_export_enabled
        else None
    )
    if subtitle_track is not None:
        subtitle_cues_path = paths.base_dir / "subtitle_cues.json"
        write_subtitle_track(subtitle_track, subtitle_cues_path)
        saved["subtitle_cues"] = subtitle_cues_path

    operations = [
        (config.export_txt, "txt", paths.txt_path, lambda p: export_txt(result, p)),
        (
            config.export_txt_timestamps,
            "txt_timestamps",
            paths.txt_timestamps_path,
            lambda p: export_txt_with_timestamps(result, p, track=subtitle_track),
        ),
        (
            config.export_srt,
            "srt",
            paths.srt_path,
            lambda p: export_srt(result, p, track=subtitle_track),
        ),
        (
            config.export_vtt,
            "vtt",
            paths.vtt_path,
            lambda p: export_vtt(result, p, track=subtitle_track),
        ),
        (
            config.export_ass,
            "ass",
            paths.ass_path,
            lambda p: export_ass(result, p, track=subtitle_track),
        ),
        (config.export_csv, "csv", paths.csv_path, lambda p: export_csv(result, p)),
        (config.export_json, "json", paths.json_path, lambda p: export_json(result, p)),
        (
            config.export_markdown,
            "markdown",
            paths.markdown_path,
            lambda p: export_markdown(result, p),
        ),
        (config.export_html, "html", paths.html_path, lambda p: export_html(result, p)),
        (
            config.export_lrc,
            "lrc",
            paths.lrc_path,
            lambda p: export_lrc(result, p, track=subtitle_track),
        ),
        (config.export_docx, "docx", paths.docx_path, lambda p: export_docx(result, p)),
    ]
    for enabled, key, path, operation in operations:
        if not enabled:
            continue
        operation(path)
        saved[key] = path
    return saved
