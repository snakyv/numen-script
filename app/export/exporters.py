from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from app.core.models import TranscriptResult, TranscriptSegment
from app.export.time_format import format_ass_time, format_timestamp


def _speaker_prefix(segment: TranscriptSegment) -> str:
    return f"{segment.speaker}: " if segment.speaker else ""


def export_txt(result: TranscriptResult, output_path: Path) -> None:
    output_path.write_text(result.full_text(include_speakers=True) + "\n", encoding="utf-8")


def export_txt_with_timestamps(result: TranscriptResult, output_path: Path) -> None:
    lines = []
    for s in result.segments:
        if not s.text.strip():
            continue
        flags = f" [{' '.join(s.quality_flags)}]" if s.quality_flags else ""
        lines.append(
            f"[{format_timestamp(s.start)} --> {format_timestamp(s.end)}]{flags} {_speaker_prefix(s)}{s.text.strip()}"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_srt(result: TranscriptResult, output_path: Path) -> None:
    blocks = []
    index = 1
    for s in result.segments:
        text = s.text.strip()
        if not text:
            continue
        start = format_timestamp(s.start, decimal_marker=",")
        end = format_timestamp(s.end, decimal_marker=",")
        blocks.append(f"{index}\n{start} --> {end}\n{_speaker_prefix(s)}{text}")
        index += 1
    output_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def export_vtt(result: TranscriptResult, output_path: Path) -> None:
    blocks = ["WEBVTT", ""]
    for s in result.segments:
        text = s.text.strip()
        if not text:
            continue
        blocks.append(f"{format_timestamp(s.start)} --> {format_timestamp(s.end)}")
        blocks.append(f"{_speaker_prefix(s)}{text}")
        blocks.append("")
    output_path.write_text("\n".join(blocks), encoding="utf-8")


def export_ass(result: TranscriptResult, output_path: Path) -> None:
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
    for s in result.segments:
        text = s.text.strip().replace("\n", "\\N")
        if not text:
            continue
        name = s.speaker or ""
        events.append(f"Dialogue: 0,{format_ass_time(s.start)},{format_ass_time(s.end)},Default,{name},0,0,0,,{text}")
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


def export_lrc(result: TranscriptResult, output_path: Path) -> None:
    lines = []
    for s in result.segments:
        text = s.text.strip()
        if text:
            lines.append(f"[{format_timestamp(s.start, always_include_hours=False, decimal_marker='.')}]{_speaker_prefix(s)}{text}")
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
    operations = [
        (config.export_txt, "txt", paths.txt_path, export_txt),
        (config.export_txt_timestamps, "txt_timestamps", paths.txt_timestamps_path, export_txt_with_timestamps),
        (config.export_srt, "srt", paths.srt_path, export_srt),
        (config.export_vtt, "vtt", paths.vtt_path, export_vtt),
        (config.export_ass, "ass", paths.ass_path, export_ass),
        (config.export_csv, "csv", paths.csv_path, export_csv),
        (config.export_json, "json", paths.json_path, export_json),
        (config.export_markdown, "markdown", paths.markdown_path, export_markdown),
        (config.export_html, "html", paths.html_path, export_html),
        (config.export_lrc, "lrc", paths.lrc_path, export_lrc),
        (config.export_docx, "docx", paths.docx_path, export_docx),
    ]
    for enabled, key, path, func in operations:
        if not enabled:
            continue
        func(result, path)
        saved[key] = path
    return saved
