from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.core.exceptions import OptionalFeatureError


@dataclass(slots=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


class PyannoteDiarizer:
    def __init__(self, hf_token: str | None = None) -> None:
        if not hf_token:
            raise OptionalFeatureError(
                "Для diarization нужен HF_TOKEN. Добавьте его в .env или передайте через переменную окружения."
            )
        try:
            from pyannote.audio import Pipeline
        except Exception as exc:
            raise OptionalFeatureError("Не установлен pyannote.audio. Выполните: pip install pyannote.audio") from exc
        try:
            self.pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
        except Exception as exc:
            raise OptionalFeatureError(
                "Не удалось загрузить pyannote pipeline. Проверьте HF_TOKEN и доступ к модели pyannote/speaker-diarization-3.1."
            ) from exc

    def diarize(self, audio_path: Path, *, min_speakers: int | None = None, max_speakers: int | None = None) -> list[SpeakerTurn]:
        kwargs = {}
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers
        diarization = self.pipeline(str(audio_path), **kwargs)
        turns: list[SpeakerTurn] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            turns.append(SpeakerTurn(start=float(turn.start), end=float(turn.end), speaker=str(speaker)))
        return turns
