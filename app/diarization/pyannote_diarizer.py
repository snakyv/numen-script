from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import warnings
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import OptionalFeatureError
from app.core.resource_manager import heavy_allocation_guard
from app.ml.residency import (
    PYANNOTE_DIARIZATION_ESTIMATED_MB,
    ModelResidencyManager,
    ModelSpec,
    get_global_model_residency,
)


@dataclass(slots=True)
class SpeakerTurn:
    """Speaker activity interval returned by a diarization backend."""

    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        """Turn duration in seconds."""

        return max(0.0, self.end - self.start)


class PyannoteDiarizer:
    """Robust adapter around pyannote.audio speaker diarization.

    The class is intentionally isolated from the main ASR pipeline because
    speaker diarization is an optional feature with heavy external dependencies.

    Design decisions:
        * Prefer the current open-source pyannote community pipeline.
        * Fall back to the legacy 3.1 pipeline when needed.
        * Avoid torchaudio/torchcodec audio decoding on Windows.
        * Feed pyannote with a preloaded waveform dictionary instead of a file path.
        * Support both old Annotation output and new DiarizeOutput output.
    """

    MODEL_IDS: tuple[str, ...] = (
        "pyannote/speaker-diarization-community-1",
        "pyannote/speaker-diarization-3.1",
    )
    TARGET_SAMPLE_RATE = 16000
    def __init__(
        self,
        hf_token: str | None = None,
        logger: logging.Logger | None = None,
        *,
        device: str = "cpu",
        residency_manager: ModelResidencyManager | None = None,
        estimated_vram_mb: int = PYANNOTE_DIARIZATION_ESTIMATED_MB,
        allocation_check: Callable[[], None] | None = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.device = "cuda" if str(device).startswith("cuda") else "cpu"
        self._residency = residency_manager or get_global_model_residency()
        self._estimated_vram_mb = max(0, int(estimated_vram_mb))
        self._allocation_check = allocation_check
        self._prepare_quiet_runtime()

        if not hf_token:
            raise OptionalFeatureError(
                "Для diarization нужен HF_TOKEN. Добавьте его в .env или передайте через --hf-token."
            )

        self.hf_token = hf_token.strip()

        if not self.hf_token:
            raise OptionalFeatureError(
                "HF_TOKEN пустой. Проверьте .env: строка должна быть вида HF_TOKEN=hf_xxxxxxxxx."
            )

        try:
            with warnings.catch_warnings():
                self._suppress_noisy_optional_warnings()
                from pyannote.audio import Pipeline
        except Exception as exc:
            raise OptionalFeatureError(
                "Не установлен pyannote.audio. Выполните: pip install pyannote.audio"
            ) from exc

        import hashlib

        self._token_key = hashlib.sha256(
            self.hf_token.encode("utf-8", errors="ignore")
        ).hexdigest()[:16]
        self._pipeline_class = Pipeline

    def _load_resident_pipeline(self) -> Any:
        with heavy_allocation_guard(self.logger, reason="load pyannote pipeline"):
            pipeline = self._load_pipeline(self._pipeline_class)
            if self.device == "cuda":
                try:
                    import torch  # type: ignore

                    pipeline.to(torch.device("cuda"))
                except Exception as exc:
                    raise OptionalFeatureError(
                        "Не удалось переместить pyannote pipeline на CUDA."
                    ) from exc
            return pipeline

    @classmethod
    def _prepare_quiet_runtime(cls) -> None:
        """Disable noisy optional warnings that do not break our fallback path."""

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        cls._suppress_noisy_optional_warnings()

    @staticmethod
    def _suppress_noisy_optional_warnings() -> None:
        """Suppress warnings that are expected on Windows with pyannote/torchcodec.

        We do not rely on torchcodec for decoding, so these warnings are not
        actionable for this project and only pollute CLI logs.
        """

        noisy_patterns = (
            r"[\s\S]*torchcodec is not installed correctly[\s\S]*",
            r"[\s\S]*Could not load libtorchcodec[\s\S]*",
            r"[\s\S]*cache-system uses symlinks[\s\S]*",
            r"[\s\S]*degrees of freedom is <= 0[\s\S]*",
        )

        for pattern in noisy_patterns:
            warnings.filterwarnings("ignore", message=pattern, category=UserWarning)

    def _load_pipeline(self, pipeline_class: Any) -> Any:
        """Load pyannote pipeline with compatibility across pyannote versions."""

        errors: list[str] = []

        for model_id in self.MODEL_IDS:
            try:
                self.logger.info("Loading diarization pipeline: %s", model_id)
                with warnings.catch_warnings():
                    self._suppress_noisy_optional_warnings()
                    return pipeline_class.from_pretrained(model_id, token=self.hf_token)
            except TypeError as exc:
                errors.append(f"{model_id} token= failed: {exc}")
            except Exception as exc:
                errors.append(f"{model_id} token= failed: {exc}")

            # Older pyannote.audio versions used use_auth_token instead of token.
            try:
                self.logger.info("Loading diarization pipeline with legacy token API: %s", model_id)
                with warnings.catch_warnings():
                    self._suppress_noisy_optional_warnings()
                    return pipeline_class.from_pretrained(model_id, use_auth_token=self.hf_token)
            except TypeError as exc:
                errors.append(f"{model_id} use_auth_token= failed: {exc}")
            except Exception as exc:
                errors.append(f"{model_id} use_auth_token= failed: {exc}")

        details = "\n".join(f"- {error}" for error in errors)

        raise OptionalFeatureError(
            "Не удалось загрузить pyannote pipeline.\n"
            "Проверьте:\n"
            "1) HF_TOKEN в .env;\n"
            "2) что приняты условия моделей pyannote/speaker-diarization-community-1, "
            "pyannote/speaker-diarization-3.1 и pyannote/segmentation-3.0;\n"
            "3) что установлен pyannote.audio.\n\n"
            f"Технические детали:\n{details}"
        )

    def diarize(
        self,
        audio_path: Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[SpeakerTurn]:
        """Run speaker diarization and return normalized speaker turns."""

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise OptionalFeatureError(f"Файл для diarization не найден: {audio_path}")

        kwargs: dict[str, Any] = {}

        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers

        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

        spec = ModelSpec(
            backend="pyannote-diarization",
            identity=(self._token_key, self.device, self.MODEL_IDS),
            device=self.device,
            estimated_mb=self._estimated_vram_mb,
            public_identity={
                "model": self.MODEL_IDS[0],
                "device": self.device,
            },
        )
        lease = self._residency.acquire(
            spec,
            loader=self._load_resident_pipeline,
        )
        try:
            if self._allocation_check is not None:
                self._allocation_check()
            diarization_output = self._run_pipeline(audio_path, kwargs, lease.value)
        finally:
            lease.release()
        turns = self._extract_turns(diarization_output)

        return self._merge_adjacent_turns(turns)

    def _run_pipeline(
        self,
        audio_path: Path,
        kwargs: dict[str, Any],
        pipeline: Any,
    ) -> Any:
        """Run pyannote pipeline using a preloaded waveform dictionary.

        This avoids torchaudio.load, torchcodec and pyannote's file decoder.
        """

        try:
            waveform, sample_rate = self._load_waveform_without_torchcodec(audio_path)

            with warnings.catch_warnings():
                self._suppress_noisy_optional_warnings()
                with heavy_allocation_guard(self.logger, reason="run pyannote diarization"):
                    return pipeline(
                        {
                            "waveform": waveform,
                            "sample_rate": sample_rate,
                        },
                        **kwargs,
                    )
        except OptionalFeatureError:
            raise
        except Exception as exc:
            raise OptionalFeatureError(
                "Diarization не удалось выполнить через preloaded waveform.\n"
                "Файл не передаётся напрямую в pyannote, поэтому ошибка не связана "
                "с обычной транскрибацией.\n\n"
                f"Техническая ошибка: {exc}"
            ) from exc

    def _extract_turns(self, diarization_output: Any) -> list[SpeakerTurn]:
        """Convert pyannote output into a list of SpeakerTurn objects.

        pyannote.audio 3.x usually returned Annotation directly. pyannote.audio
        4.x returns DiarizeOutput with `exclusive_speaker_diarization` and
        `speaker_diarization` Annotation fields. This method supports both.
        """

        annotation = self._extract_annotation(diarization_output)
        turns: list[SpeakerTurn] = []

        try:
            iterator = annotation.itertracks(yield_label=True)
        except AttributeError as exc:
            available = ", ".join(sorted(name for name in dir(annotation) if not name.startswith("_"))[:40])
            raise OptionalFeatureError(
                "Pyannote output не похож на Annotation: нет метода itertracks().\n"
                f"Тип объекта: {type(annotation).__name__}\n"
                f"Доступные поля/методы: {available}"
            ) from exc

        for item in iterator:
            segment: Any
            speaker: Any

            if isinstance(item, tuple) and len(item) == 3:
                segment, _track, speaker = item
            elif isinstance(item, tuple) and len(item) == 2:
                segment, speaker = item
            else:
                continue

            start = float(getattr(segment, "start", 0.0) or 0.0)
            end = float(getattr(segment, "end", 0.0) or 0.0)

            if end <= start:
                continue

            turns.append(SpeakerTurn(start=start, end=end, speaker=str(speaker)))

        return sorted(turns, key=lambda turn: (turn.start, turn.end, turn.speaker))

    def _extract_annotation(self, diarization_output: Any) -> Any:
        """Return pyannote.core.Annotation from old/new diarization outputs."""

        # pyannote.audio 4.x: DiarizeOutput(..., exclusive_speaker_diarization=Annotation(...)).
        for attr_name in (
            "exclusive_speaker_diarization",
            "speaker_diarization",
            "annotation",
        ):
            annotation = getattr(diarization_output, attr_name, None)
            if annotation is not None:
                return annotation

        if isinstance(diarization_output, dict):
            for key in (
                "exclusive_speaker_diarization",
                "speaker_diarization",
                "annotation",
                "diarization",
            ):
                annotation = diarization_output.get(key)
                if annotation is not None:
                    return annotation

        # pyannote.audio 3.x and older examples: output itself is Annotation.
        if hasattr(diarization_output, "itertracks"):
            return diarization_output

        available = ", ".join(sorted(name for name in dir(diarization_output) if not name.startswith("_"))[:60])
        raise OptionalFeatureError(
            "Не удалось извлечь speaker diarization annotation из результата pyannote.\n"
            f"Тип объекта: {type(diarization_output).__name__}\n"
            f"Доступные поля/методы: {available}"
        )

    def _load_waveform_without_torchcodec(self, audio_path: Path):
        """Load audio as torch tensor without torchaudio/torchcodec.

        If the file is not mono/16kHz PCM WAV, FFmpeg converts it to a temporary
        mono 16 kHz WAV first.
        """

        try:
            waveform, sample_rate = self._read_pcm_wav(audio_path)

            if sample_rate == self.TARGET_SAMPLE_RATE and waveform.shape[0] == 1:
                return waveform, sample_rate
        except Exception:
            # Any non-PCM/multi-rate file goes through a deterministic FFmpeg path.
            pass

        with tempfile.TemporaryDirectory(prefix="numen_diarize_") as temp_dir:
            converted = Path(temp_dir) / "diarization_input.wav"
            self._convert_to_mono_wav(audio_path, converted)
            return self._read_pcm_wav(converted)

    def _convert_to_mono_wav(self, input_path: Path, output_path: Path) -> None:
        """Convert any audio/video file to mono 16 kHz PCM WAV using FFmpeg."""

        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(self.TARGET_SAMPLE_RATE),
            "-acodec",
            "pcm_s16le",
            str(output_path),
        ]

        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise OptionalFeatureError(
                "FFmpeg не найден. Установите FFmpeg и добавьте его в PATH."
            ) from exc
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.strip() if exc.stderr else "unknown ffmpeg error"
            raise OptionalFeatureError(
                f"FFmpeg не смог подготовить WAV для diarization: {stderr}"
            ) from exc

    def _read_pcm_wav(self, wav_path: Path):
        """Read PCM WAV into torch tensor with shape (channels, samples)."""

        try:
            import torch
        except Exception as exc:
            raise OptionalFeatureError(
                "Для diarization нужен torch. Обычно он устанавливается вместе с pyannote.audio."
            ) from exc

        with wave.open(str(wav_path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            raw = wav_file.readframes(frame_count)

        if channels < 1:
            raise OptionalFeatureError(f"Некорректный WAV-файл без каналов: {wav_path}")

        samples = self._pcm_bytes_to_float32(raw, sample_width)

        if samples.size == 0:
            raise OptionalFeatureError(f"WAV-файл пустой или не содержит аудио: {wav_path}")

        if samples.size % channels != 0:
            raise OptionalFeatureError(
                f"Некорректный WAV-файл: число samples не делится на channels. Файл: {wav_path}"
            )

        samples = samples.reshape(-1, channels).T

        if channels > 1:
            samples = samples.mean(axis=0, keepdims=True)

        samples = np.ascontiguousarray(samples, dtype=np.float32)
        waveform = torch.from_numpy(samples)

        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)

        return waveform, sample_rate

    def _pcm_bytes_to_float32(self, raw: bytes, sample_width: int) -> np.ndarray:
        """Convert PCM bytes to float32 samples in range [-1, 1]."""

        if sample_width == 1:
            data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            return (data - 128.0) / 128.0

        if sample_width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32)
            return data / 32768.0

        if sample_width == 3:
            bytes_array = np.frombuffer(raw, dtype=np.uint8)

            if bytes_array.size % 3 != 0:
                raise OptionalFeatureError("Некорректный 24-bit PCM WAV.")

            triples = bytes_array.reshape(-1, 3)
            values = (
                triples[:, 0].astype(np.int32)
                | (triples[:, 1].astype(np.int32) << 8)
                | (triples[:, 2].astype(np.int32) << 16)
            )

            sign_bit = 1 << 23
            values = (values ^ sign_bit) - sign_bit

            return values.astype(np.float32) / float(1 << 23)

        if sample_width == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32)
            return data / 2147483648.0

        raise OptionalFeatureError(
            f"Неподдерживаемая глубина PCM WAV: {sample_width * 8} bit."
        )

    @staticmethod
    def _merge_adjacent_turns(turns: list[SpeakerTurn], *, gap_tolerance: float = 0.08) -> list[SpeakerTurn]:
        """Merge tiny adjacent intervals for cleaner speaker assignment."""

        if not turns:
            return []

        merged: list[SpeakerTurn] = []

        for turn in turns:
            if not merged:
                merged.append(turn)
                continue

            previous = merged[-1]

            if turn.speaker == previous.speaker and turn.start <= previous.end + gap_tolerance:
                merged[-1] = SpeakerTurn(
                    start=previous.start,
                    end=max(previous.end, turn.end),
                    speaker=previous.speaker,
                )
            else:
                merged.append(turn)

        return merged
