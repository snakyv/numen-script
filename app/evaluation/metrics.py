from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any


_WORD_RE = re.compile(r"[\wА-Яа-яЁёІіЇїЄєҐґ]+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class ErrorRateMetrics:
    """Text-level evaluation metrics against a human reference transcript.

    WER and CER are optional because a benchmark case may be used only for
    performance profiling when no ground-truth text is available.
    """

    wer: float | None = None
    cer: float | None = None
    reference_word_count: int = 0
    hypothesis_word_count: int = 0
    reference_char_count: int = 0
    hypothesis_char_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Runtime metrics for one transcription run."""

    processing_seconds: float
    audio_duration_seconds: float
    rtf: float
    inference_seconds: float | None = None
    micro_rescue_attempted: int = 0
    micro_rescue_replaced: int = 0
    micro_rescue_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_for_error_rate(text: str) -> str:
    """Normalize text before WER/CER calculation.

    The normalization is intentionally conservative: punctuation is removed,
    whitespace is collapsed, and the text is lowercased. This keeps the metric
    focused on recognition quality rather than typography.
    """

    lowered = text.lower()
    tokens = _WORD_RE.findall(lowered)
    return " ".join(tokens)


def word_count(text: str) -> int:
    """Return a normalized word count."""

    normalized = normalize_for_error_rate(text)
    return 0 if not normalized else len(normalized.split())


def char_count(text: str) -> int:
    """Return a normalized character count without spaces."""

    normalized = normalize_for_error_rate(text)
    return len(normalized.replace(" ", ""))


def calculate_wer(reference: str, hypothesis: str) -> float:
    """Calculate Word Error Rate using jiwer.

    Raises:
        RuntimeError: if jiwer is not installed. This dependency is only needed
        for evaluation workflows, so production transcription remains isolated.
    """

    try:
        import jiwer
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("Benchmark evaluation requires jiwer. Install it with: pip install jiwer") from exc

    ref = normalize_for_error_rate(reference)
    hyp = normalize_for_error_rate(hypothesis)

    if not ref and not hyp:
        return 0.0

    if not ref:
        return 1.0

    return float(jiwer.wer(ref, hyp))


def calculate_cer(reference: str, hypothesis: str) -> float:
    """Calculate Character Error Rate using jiwer."""

    try:
        import jiwer
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("Benchmark evaluation requires jiwer. Install it with: pip install jiwer") from exc

    ref = normalize_for_error_rate(reference)
    hyp = normalize_for_error_rate(hypothesis)

    if not ref and not hyp:
        return 0.0

    if not ref:
        return 1.0

    return float(jiwer.cer(ref, hyp))


def calculate_rtf(processing_seconds: float, audio_duration_seconds: float) -> float:
    """Calculate Real Time Factor.

    RTF < 1.0 means the system processed audio faster than real time.
    """

    if audio_duration_seconds <= 0:
        return 0.0

    return float(processing_seconds / audio_duration_seconds)


def calculate_error_rates(reference: str | None, hypothesis: str) -> ErrorRateMetrics:
    """Calculate WER/CER and basic reference/hypothesis sizes.

    If reference is None or empty, the function returns only text-size metadata.
    """

    reference_text = reference or ""

    if not reference_text.strip():
        return ErrorRateMetrics(
            wer=None,
            cer=None,
            reference_word_count=0,
            hypothesis_word_count=word_count(hypothesis),
            reference_char_count=0,
            hypothesis_char_count=char_count(hypothesis),
        )

    return ErrorRateMetrics(
        wer=calculate_wer(reference_text, hypothesis),
        cer=calculate_cer(reference_text, hypothesis),
        reference_word_count=word_count(reference_text),
        hypothesis_word_count=word_count(hypothesis),
        reference_char_count=char_count(reference_text),
        hypothesis_char_count=char_count(hypothesis),
    )


def calculate_performance_metrics(
    *,
    processing_seconds: float,
    audio_duration_seconds: float,
    inference_seconds: float | None = None,
    micro_rescue_attempted: int = 0,
    micro_rescue_replaced: int = 0,
    micro_rescue_seconds: float = 0.0,
) -> PerformanceMetrics:
    """Build runtime metrics for a benchmark case."""

    return PerformanceMetrics(
        processing_seconds=round(float(processing_seconds), 4),
        audio_duration_seconds=round(float(audio_duration_seconds), 4),
        rtf=round(calculate_rtf(processing_seconds, audio_duration_seconds), 6),
        inference_seconds=None if inference_seconds is None else round(float(inference_seconds), 4),
        micro_rescue_attempted=max(0, int(micro_rescue_attempted)),
        micro_rescue_replaced=max(0, int(micro_rescue_replaced)),
        micro_rescue_seconds=round(float(micro_rescue_seconds), 4),
    )
