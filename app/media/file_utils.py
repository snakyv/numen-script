from __future__ import annotations

import hashlib
import re
from pathlib import Path

from app.core.models import OutputPaths

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".wmv", ".flv", ".mpeg", ".mpg", ".3gp"
}
AUDIO_EXTENSIONS = {
    ".aac",
    ".aiff",
    ".alac",
    ".amr",
    ".ape",
    ".flac",
    ".m4a",
    ".mp3",
    ".mpga",
    ".ogg",
    ".opus",
    ".wav",
    ".wma",
}
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS


def validate_input_file(path_str: str | Path) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Указанный путь не является файлом: {path}")
    if path.suffix.lower() not in MEDIA_EXTENSIONS:
        raise ValueError(f"Неподдерживаемое расширение файла: {path.suffix}")
    return path


def iter_media_files(root: Path, recursive: bool = False) -> list[Path]:
    iterator = root.rglob("*") if recursive else root.glob("*")
    return sorted(p for p in iterator if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS)


def detect_media_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    return "unknown"


def sanitize_filename(value: str) -> str:
    value = re.sub(r"[^\w\s.-]", "_", value, flags=re.UNICODE)
    value = re.sub(r"\s+", "_", value, flags=re.UNICODE).strip("._")
    return value or "transcript"


def short_file_hash(path: Path) -> str:
    stat = path.stat()
    payload = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8", errors="ignore")
    return hashlib.sha1(payload).hexdigest()[:10]


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_directory_name(input_file: Path) -> str:
    """Return the deterministic pipeline directory name without creating it."""

    safe_stem = sanitize_filename(input_file.stem)
    return f"{safe_stem}_{short_file_hash(input_file)}"


def build_output_paths(output_root: Path, input_file: Path) -> OutputPaths:
    safe_stem = sanitize_filename(input_file.stem)
    base_dir = ensure_directory(output_root / output_directory_name(input_file))
    checkpoints_dir = ensure_directory(base_dir / "checkpoints")
    return OutputPaths(
        base_dir=base_dir,
        txt_path=base_dir / f"{safe_stem}.txt",
        txt_timestamps_path=base_dir / f"{safe_stem}_timestamps.txt",
        srt_path=base_dir / f"{safe_stem}.srt",
        vtt_path=base_dir / f"{safe_stem}.vtt",
        ass_path=base_dir / f"{safe_stem}.ass",
        csv_path=base_dir / f"{safe_stem}.csv",
        json_path=base_dir / f"{safe_stem}.json",
        markdown_path=base_dir / f"{safe_stem}.md",
        html_path=base_dir / f"{safe_stem}_editor.html",
        lrc_path=base_dir / f"{safe_stem}.lrc",
        docx_path=base_dir / f"{safe_stem}.docx",
        partial_txt_path=base_dir / f"{safe_stem}_partial.txt",
        partial_txt_timestamps_path=base_dir / f"{safe_stem}_partial_timestamps.txt",
        checkpoints_dir=checkpoints_dir,
        manifest_path=base_dir / "manifest.json",
    )
