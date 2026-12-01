from __future__ import annotations

import wave
from collections.abc import Callable
from pathlib import Path

from app.audio.forensics import ForensicsDecisionEngine
from app.core.models import AudioPreparationReport, AudioQualityReport
from app.core.resource_contract import ResourceUnavailableError
from app.media.audio_source import Pcm16AudioSource
from app.media.decoder import remove_file_silent
from app.media.probe import run_command
from app.pipeline.errors import PipelineCancelledError, PipelineOwnershipLostError

PREVIEW_MP3_BITRATE = "128k"


def _filter_chain(*, audio_enhance: bool, normalize_audio: bool, remove_silence: bool) -> list[str]:
    """
    Builds a conservative FFmpeg filter chain.

    Important: by default we do not remove silence, because removing silence changes
    the timeline and breaks transcript/audio synchronization. The remove_silence flag
    is still supported explicitly, but should be used only when the user accepts that
    timestamps may no longer match the original media exactly.
    """
    filters: list[str] = []

    if audio_enhance:
        filters.extend([
            "highpass=f=80",
            "lowpass=f=7800",
        ])
    if normalize_audio:
        filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")

    if remove_silence:
        filters.append("silenceremove=start_periods=1:start_duration=0.4:start_threshold=-45dB")

    return filters



def is_canonical_pcm16_wav(path: Path, *, sample_rate: int) -> bool:
    """Header-only format check; malformed canonical WAV is never passed through."""
    try:
        with wave.open(str(path), "rb") as source:
            canonical = (
                source.getnchannels() == 1 and source.getsampwidth() == 2
                and source.getcomptype() == "NONE" and source.getframerate() == sample_rate
            )
    except (wave.Error, EOFError):
        return False
    if canonical:
        # Validate sample count/identity without allocating a waveform.
        Pcm16AudioSource(path, max_slice_samples=sample_rate)
    return canonical


def _run_ffmpeg_to_wav(
    input_path: Path,
    output_path: Path,
    *,
    sample_rate: int,
    filters: list[str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
    ]

    if filters:
        command.extend(["-af", ",".join(filters)])

    command.extend(["-c:a", "pcm_s16le", "-y", str(output_path)])

    run_command(command)


def _run_ffmpeg_to_mp3(input_path: Path, output_path: Path) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    remove_file_silent(output_path)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-codec:a",
        "libmp3lame",
        "-b:a",
        PREVIEW_MP3_BITRATE,
        "-y",
        str(output_path),
    ]

    try:
        run_command(command)
        return output_path.exists() and output_path.stat().st_size > 0
    except Exception:
        return False


def prepare_audio_for_transcription(
    input_path: Path,
    media_dir: Path,
    *,
    sample_rate: int,
    enabled: bool = True,
    audio_enhance: bool = False,
    normalize_audio: bool = True,
    remove_silence: bool = False,
    neural_audio_enhance: bool = False,
    audio_forensics_backend: str = "auto",
    create_browser_preview: bool = True,
    source_quality: AudioQualityReport | None = None,
    allocation_check: Callable[[str, int], None] | None = None,
    strict_resource_admission: bool = False,
) -> AudioPreparationReport:
    """
    Creates stable audio artifacts for ASR and the web editor.

    Output:
    - prepared_audio.wav: mono PCM WAV, stable sample rate, optional filters.
    - browser_preview.mp3: lightweight browser-friendly media for waveform/player.

    The transcription should use prepared_audio.wav. The editor should prefer
    browser_preview.mp3 and fall back to prepared_audio.wav.
    """
    media_dir.mkdir(parents=True, exist_ok=True)

    report = AudioPreparationReport(
        enabled=enabled,
        source_path=str(input_path),
        sample_rate=sample_rate,
        channels=1,
        source_duration_seconds=None if source_quality is None else source_quality.duration_seconds,
        source_risk_level=None if source_quality is None else source_quality.risk_level,
        source_speech_ratio=None if source_quality is None else source_quality.speech_ratio,
        source_silence_ratio=None if source_quality is None else source_quality.silence_ratio,
        source_estimated_snr_db=None if source_quality is None else source_quality.estimated_snr_db,
    )

    if not enabled:
        report.used_for_transcription = False
        report.browser_media_path = str(input_path)
        return report

    prepared_wav = media_dir / "prepared_audio.wav"
    browser_mp3 = media_dir / "browser_preview.mp3"

    filters = _filter_chain(
        audio_enhance=audio_enhance,
        normalize_audio=normalize_audio,
        remove_silence=remove_silence,
    )

    report.filters = filters

    try:
        forensics = ForensicsDecisionEngine(
            allocation_check=allocation_check, strict_resource_admission=strict_resource_admission,
        )
        forensics_result = forensics.run(
            input_path=input_path,
            output_path=prepared_wav,
            sample_rate=sample_rate,
            filters=filters,
            source_quality=source_quality,
            neural_audio_enhance=neural_audio_enhance,
            backend=audio_forensics_backend,
        )

        report.forensics_backend_used = forensics_result.backend_used
        report.forensics_decision_reason = forensics_result.decision_reason
        report.forensics_processing_seconds = round(forensics_result.processing_seconds, 4)
        report.pre_snr = forensics_result.pre_snr
        report.post_snr = forensics_result.post_snr
        report.forensics_fallback_used = forensics_result.fallback_used
        report.forensics_error = forensics_result.error

        if not forensics_result.success or forensics_result.output_path is None:
            raise RuntimeError(forensics_result.error or "Audio forensics did not produce an output file.")

        report.prepared_audio_path = str(forensics_result.output_path)
        report.filters = list(forensics_result.filters)
        report.used_for_transcription = True

        try:
            from app.media.probe import get_media_duration_seconds

            report.prepared_duration_seconds = round(get_media_duration_seconds(forensics_result.output_path), 3)
        except Exception:
            report.prepared_duration_seconds = None

        if create_browser_preview and _run_ffmpeg_to_mp3(forensics_result.output_path, browser_mp3):
            report.browser_media_path = str(browser_mp3)
            report.preview_format = "mp3"
        else:
            report.browser_media_path = str(forensics_result.output_path)
            report.preview_format = "wav"

    except (ResourceUnavailableError, PipelineCancelledError, PipelineOwnershipLostError):
        raise
    except Exception as exc:
        # Fail-safe: do not block transcription if ordinary preparation fails.
        report.error = str(exc)
        report.used_for_transcription = False
        report.prepared_audio_path = None
        report.browser_media_path = str(input_path)
        report.preview_format = input_path.suffix.lower().lstrip(".") or None

    return report
