from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from contextlib import suppress
from pathlib import Path
from typing import Any

from app.core.exceptions import MediaDependencyError, MediaError
from app.core.models import AudioQualityReport

_WINDOWS_PATH_RE = re.compile(r"(?i)(?<!\w)[a-z]:[\\/][^\s]+")
_POSIX_PATH_RE = re.compile(r"(?<![\w:])/(?:[^/\s]+/)+[^/\s]+")


def ensure_binary_available(binary_name: str) -> None:
    if shutil.which(binary_name) is None:
        raise MediaDependencyError(
            f"Не найден '{binary_name}'. Установите FFmpeg и добавьте его в PATH."
        )


def check_ffmpeg() -> None:
    ensure_binary_available("ffmpeg")
    ensure_binary_available("ffprobe")


def get_binary_version(binary_name: str) -> str:
    """Execute a media binary and return its public first version line.

    ``shutil.which`` alone is insufficient for readiness: a stale executable
    can exist on PATH while failing to start because one of its native
    dependencies is missing. The returned line deliberately contains no
    executable path or command stderr.
    """

    ensure_binary_available(binary_name)
    completed = run_command([binary_name, "-version"], timeout_seconds=5.0)
    output = (completed.stdout or completed.stderr or "").strip()
    first_line = output.splitlines()[0].strip() if output else ""
    if not first_line:
        raise MediaDependencyError(
            f"'{binary_name}' started but did not return version information."
        )
    public_line = _WINDOWS_PATH_RE.sub("<path>", first_line)
    public_line = _POSIX_PATH_RE.sub("<path>", public_line)
    return public_line[:240]


def run_command(
    command: list[str],
    *,
    timeout_seconds: float | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            text=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        stdout = (exc.stdout or "").strip()
        raise MediaError(stderr or stdout or "Неизвестная ошибка FFmpeg/FFprobe.") from exc
    except FileNotFoundError as exc:
        raise MediaDependencyError(f"Команда не найдена: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaDependencyError(
            f"Команда '{command[0]}' не ответила за отведённое время."
        ) from exc


def get_media_duration_seconds(input_path: Path) -> float:
    command = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(input_path)]
    result = run_command(command, timeout_seconds=30.0)
    try:
        payload = json.loads(result.stdout)
        raw = payload.get("format", {}).get("duration")
        if raw is None:
            raise ValueError("duration is missing")
        duration = float(raw)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be positive and finite")
        return duration
    except (AttributeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise MediaError(f"Не удалось определить длительность файла: {input_path}") from exc


def inspect_media(input_path: Path) -> dict[str, Any]:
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
    result = run_command(command, timeout_seconds=30.0)
    return json.loads(result.stdout)


def _first_audio_stream(payload: dict[str, Any]) -> dict[str, Any] | None:
    for stream in payload.get("streams", []):
        if stream.get("codec_type") == "audio":
            return stream
    return None


def _parse_volume_detect(text: str) -> tuple[float | None, float | None]:
    mean_volume = None
    max_volume = None

    for line in text.splitlines():
        if "mean_volume:" in line:
            with suppress(ValueError):
                mean_volume = float(line.split("mean_volume:", 1)[1].split("dB", 1)[0].strip())
        if "max_volume:" in line:
            with suppress(ValueError):
                max_volume = float(line.split("max_volume:", 1)[1].split("dB", 1)[0].strip())

    return mean_volume, max_volume


def _detect_silence_seconds(input_path: Path) -> float | None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(input_path),
        "-af",
        "silencedetect=noise=-40dB:d=0.5",
        "-f",
        "null",
        "-",
    ]

    try:
        completed = run_command(command)
    except MediaError:
        return None

    text = completed.stderr + completed.stdout
    total = 0.0

    for match in re.finditer(r"silence_duration:\s*([0-9.]+)", text):
        with suppress(ValueError):
            total += float(match.group(1))

    return round(total, 3)


def _risk_from_values(
    *,
    mean_volume: float | None,
    max_volume: float | None,
    estimated_snr_db: float | None,
    silence_ratio: float | None,
    channels: int | None,
) -> tuple[str, list[str], bool, bool]:
    recommendations: list[str] = []
    risk_score = 0

    low_volume_risk = mean_volume is not None and mean_volume < -30
    clipping_risk = max_volume is not None and max_volume > -1

    if low_volume_risk:
        risk_score += 2
        recommendations.append("Низкая средняя громкость: включена/рекомендуется нормализация громкости.")

    if clipping_risk:
        risk_score += 3
        recommendations.append("Пик близко к 0 dB: возможны перегрузка или клиппинг.")

    if estimated_snr_db is not None and estimated_snr_db < 10:
        risk_score += 2
        recommendations.append("Оценочный динамический запас низкий: рекомендуется audio enhance и retry.")

    if silence_ratio is not None and silence_ratio > 0.65:
        risk_score += 1
        recommendations.append("В записи много тишины: проверьте VAD и качество исходника.")

    if channels is not None and channels > 1:
        recommendations.append("Аудио будет приведено к mono для стабильной работы ASR.")

    if not recommendations:
        recommendations.append("Критичных проблем аудио не обнаружено.")

    if risk_score >= 4:
        risk = "high"
    elif risk_score >= 2:
        risk = "medium"
    else:
        risk = "low"

    return risk, recommendations, clipping_risk, low_volume_risk


def analyze_audio_quality(input_path: Path, duration_seconds: float) -> AudioQualityReport:
    try:
        payload = inspect_media(input_path)
    except MediaError:
        payload = {}

    stream = _first_audio_stream(payload) or {}
    fmt = payload.get("format", {}) if payload else {}

    codec_name = stream.get("codec_name")
    sample_rate = None
    channels = None
    bit_rate = None

    try:
        if stream.get("sample_rate") is not None:
            sample_rate = int(stream["sample_rate"])
    except (TypeError, ValueError):
        sample_rate = None

    try:
        if stream.get("channels") is not None:
            channels = int(stream["channels"])
    except (TypeError, ValueError):
        channels = None

    try:
        raw_bit_rate = stream.get("bit_rate") or fmt.get("bit_rate")
        if raw_bit_rate is not None:
            bit_rate = int(raw_bit_rate)
    except (TypeError, ValueError):
        bit_rate = None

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
        mean_volume, max_volume = _parse_volume_detect(text)
    except MediaError:
        mean_volume = None
        max_volume = None

    estimated_snr_db = None
    if mean_volume is not None and max_volume is not None:
        estimated_snr_db = round(max(0.0, max_volume - mean_volume), 3)

    silence_seconds = _detect_silence_seconds(input_path)
    speech_seconds = None
    silence_ratio = None
    speech_ratio = None

    if silence_seconds is not None and duration_seconds > 0:
        silence_seconds = min(duration_seconds, max(0.0, silence_seconds))
        speech_seconds = max(0.0, duration_seconds - silence_seconds)
        silence_ratio = round(silence_seconds / duration_seconds, 4)
        speech_ratio = round(speech_seconds / duration_seconds, 4)

    risk, recommendations, clipping_risk, low_volume_risk = _risk_from_values(
        mean_volume=mean_volume,
        max_volume=max_volume,
        estimated_snr_db=estimated_snr_db,
        silence_ratio=silence_ratio,
        channels=channels,
    )

    return AudioQualityReport(
        duration_seconds=duration_seconds,
        speech_seconds=None if speech_seconds is None else round(speech_seconds, 3),
        silence_seconds=None if silence_seconds is None else round(silence_seconds, 3),
        mean_volume_db=mean_volume,
        peak_volume_db=max_volume,
        sample_rate=sample_rate,
        channels=channels,
        codec_name=codec_name,
        format_name=fmt.get("format_name"),
        bit_rate=bit_rate,
        estimated_snr_db=estimated_snr_db,
        speech_ratio=speech_ratio,
        silence_ratio=silence_ratio,
        clipping_risk=clipping_risk,
        low_volume_risk=low_volume_risk,
        risk_level=risk,
        recommendations=recommendations,
    )
