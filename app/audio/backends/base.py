from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.core.models import AudioQualityReport


@dataclass(slots=True)
class EnhancementRequest:
    """Immutable request passed to an audio enhancement backend."""

    input_path: Path
    output_path: Path
    sample_rate: int
    filters: list[str] = field(default_factory=list)
    source_quality: AudioQualityReport | None = None


@dataclass(slots=True)
class EnhancementResult:
    """Backend execution telemetry.

    `output_path` is the file that should be used by downstream ASR when
    `success` is true. If a backend fails, the decision engine owns fallback.
    """

    success: bool
    backend_name: str
    output_path: Path | None
    processing_seconds: float
    filters: list[str] = field(default_factory=list)
    pre_snr: float | None = None
    post_snr: float | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_path"] = None if self.output_path is None else str(self.output_path)
        return data


class AudioEnhancer(ABC):
    """Stable plugin interface for all audio enhancement backends."""

    name: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return true if the backend can run in this environment."""

    @abstractmethod
    def enhance(self, request: EnhancementRequest) -> EnhancementResult:
        """Create an ASR-ready mono WAV file or raise a controlled error."""
