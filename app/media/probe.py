from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from app.core.exceptions import MediaError
from app.core.models import AudioQualityReport


def ensure_binary_available(binary_name: str) -> None:
    if shutil.which(binary_name) is None:
        raise MediaError(f"Не найден '{binary_name}'. Установите FFmpeg и добавьте его в PATH.")


def check_ffmpeg() -> None:
    ensure_binary_available("ffmpeg")
    ensure_binary_available("ffprobe")


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            text=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        stdout = (exc.stdout or "").strip()
        raise MediaError(stderr or stdout or "Неизвестная ошибка FFmpeg/FFprobe.") from exc
    except FileNotFoundError as exc:
        raise MediaError(f"Команда не найдена: {command[0]}") from exc


def get_media_duration_seconds(input_path: Path) -> float:
    command = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(input_path)]
    result = run_command(command)
    payload = json.loads(result.stdout)
    raw = payload.get("format", {}).get("duration")
    if raw is None:
        raise MediaError(f"Не удалось определить длительность файла: {input_path}")
    return float(raw)


def inspect_media(input_path: Path) -> dict:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(input_path),
    ]
    result = run_command(command)
    return json.loads(result.stdout)


def analyze_audio_quality(input_path: Path, duration_seconds: float) -> AudioQualityReport:
    # volumedetect is cheap and works for most formats. It is not a full audio QA tool, but enough for recommendations.
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(input_path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    try:
        completed = run_command(command)
        text = completed.stderr + completed.stdout
    except MediaError:
        return AudioQualityReport(duration_seconds=duration_seconds, risk_level="unknown")

    mean_volume = None
    max_volume = None
    for line in text.splitlines():
        if "mean_volume:" in line:
            try:
                mean_volume = float(line.split("mean_volume:", 1)[1].split("dB", 1)[0].strip())
            except ValueError:
                pass
        if "max_volume:" in line:
            try:
                max_volume = float(line.split("max_volume:", 1)[1].split("dB", 1)[0].strip())
            except ValueError:
                pass

    recommendations: list[str] = []
    risk = "low"
    if mean_volume is not None and mean_volume < -30:
        risk = "medium"
        recommendations.append("Низкая средняя громкость: включите --normalize-audio или --audio-enhance.")
    if max_volume is not None and max_volume > -1:
        risk = "medium" if risk == "low" else "high"
        recommendations.append("Пик близко к 0 dB: возможна перегрузка/клиппинг.")
    if not recommendations:
        recommendations.append("Критичных проблем громкости не обнаружено.")
    return AudioQualityReport(
        duration_seconds=duration_seconds,
        mean_volume_db=mean_volume,
        peak_volume_db=max_volume,
        risk_level=risk,
        recommendations=recommendations,
    )
