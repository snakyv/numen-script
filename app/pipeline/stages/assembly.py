from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.core.models import TranscriptSegment
from app.pipeline.context import PipelineContext
from app.pipeline.errors import StageValidationError
from app.pipeline.serialization import clone_segment, segments_from_payload, segments_to_payload
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages.artifacts import AssemblyArtifact
from app.pipeline.validation import validate_segments

# Function words and unfinished auxiliaries that very rarely form a complete
# utterance when ASR places terminal punctuation directly after them. This list
# is intentionally language-specific and conservative: it is used only for
# English transcript assembly, never for changing the spoken token sequence.
_INCOMPLETE_ENDINGS = {
    "a",
    "am",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "her",
    "his",
    "if",
    "in",
    "is",
    "its",
    "may",
    "might",
    "must",
    "my",
    "of",
    "on",
    "or",
    "our",
    "should",
    "so",
    "that",
    "the",
    "their",
    "then",
    "to",
    "was",
    "were",
    "when",
    "which",
    "who",
    "will",
    "with",
    "would",
    "your",
}
_TERMINAL_RE = re.compile(r"[.!?]+$")
_WORD_RE = re.compile(r"[\w']+", flags=re.UNICODE)


@dataclass(frozen=True, slots=True)
class AssemblyInput:
    segments: tuple[TranscriptSegment, ...]
    audio_duration_seconds: float
    max_merge_gap_seconds: float = 1.25
    max_incomplete_merge_gap_seconds: float = 2.8
    max_assembled_duration_seconds: float = 32.0


class TranscriptAssemblyStage(JsonPipelineStage[AssemblyInput, AssemblyArtifact]):
    stage_id = "assembly"
    stage_version = "3"
    stage_label = "Building readable transcript"
    dependencies = ("alignment", "diarization", "repair")

    def fingerprint_payload(self, context: PipelineContext, stage_input: AssemblyInput) -> Any:
        return {
            "segments": [segment.to_dict() for segment in stage_input.segments],
            "audio_duration_seconds": stage_input.audio_duration_seconds,
            "max_merge_gap_seconds": stage_input.max_merge_gap_seconds,
            "max_incomplete_merge_gap_seconds": (stage_input.max_incomplete_merge_gap_seconds),
            "max_assembled_duration_seconds": stage_input.max_assembled_duration_seconds,
        }

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None

    def execute(self, context: PipelineContext, stage_input: AssemblyInput) -> AssemblyArtifact:
        source = sorted(
            (clone_segment(segment) for segment in stage_input.segments if segment.text.strip()),
            key=lambda item: (item.start, item.end, item.id),
        )
        raw_snapshot = [clone_segment(segment) for segment in source]
        assembled: list[TranscriptSegment] = []
        warnings: list[str] = []
        merge_count = 0
        removed_boundary_punctuation = 0

        for current in source:
            current.text = _normalize_spacing(current.text)
            if not assembled:
                assembled.append(current)
                continue

            previous = assembled[-1]
            merge_reason = self._merge_reason(previous, current, stage_input)
            if merge_reason is not None:
                previous_duration = max(0.001, previous.duration)
                current_duration = max(0.001, current.duration)
                previous_text, punctuation_removed = _open_incomplete_boundary(previous.text)
                previous.text = _join_text(previous_text, current.text)
                previous.end = max(previous.end, current.end)
                previous.words.extend(current.words)
                previous.quality_flags = list(
                    dict.fromkeys(
                        [
                            *previous.quality_flags,
                            *current.quality_flags,
                            "assembled_boundary",
                            f"assembly_{merge_reason}",
                        ]
                    )
                )
                previous.avg_logprob = _weighted_optional(
                    previous.avg_logprob,
                    current.avg_logprob,
                    previous_duration,
                    current_duration,
                )
                previous.no_speech_prob = _weighted_optional(
                    previous.no_speech_prob,
                    current.no_speech_prob,
                    previous_duration,
                    current_duration,
                )
                previous.compression_ratio = _weighted_optional(
                    previous.compression_ratio,
                    current.compression_ratio,
                    previous_duration,
                    current_duration,
                )
                merge_count += 1
                removed_boundary_punctuation += int(punctuation_removed)
                continue

            warning = _unresolved_boundary_warning(previous, current, stage_input)
            if warning is not None:
                previous.quality_flags = list(
                    dict.fromkeys([*previous.quality_flags, "assembly_unresolved_boundary"])
                )
                warnings.append(warning)
            assembled.append(current)

        if assembled and _is_terminal_incomplete(assembled[-1].text):
            final_word = _last_word(assembled[-1].text)
            assembled[-1].quality_flags = list(
                dict.fromkeys([*assembled[-1].quality_flags, "assembly_unresolved_boundary"])
            )
            warnings.append(
                "Final assembled segment ends with an incomplete connector "
                f"'{final_word}'; no following segment was available."
            )

        for index, segment in enumerate(assembled, start=1):
            segment.id = index
            segment.text = _capitalize_first_letter(_normalize_spacing(segment.text))

        return AssemblyArtifact(
            raw_segments=raw_snapshot,
            assembled_segments=assembled,
            merge_count=merge_count,
            removed_boundary_punctuation=removed_boundary_punctuation,
            warnings=warnings,
        )

    def validate(self, value: AssemblyArtifact) -> None:
        # Hard validation is intentionally limited to data-integrity guarantees.
        # Linguistic boundary heuristics are advisory: natural speech, another
        # speaker, or a real long pause may legitimately leave a connector at a
        # segment boundary and must never abort an otherwise valid transcript.
        validate_segments(value.assembled_segments)
        source_tokens = _tokens(value.raw_segments)
        assembled_tokens = _tokens(value.assembled_segments)
        if source_tokens != assembled_tokens:
            raise StageValidationError("Assembly changed the spoken token sequence.")
        if value.merge_count < 0 or value.removed_boundary_punctuation < 0:
            raise StageValidationError("Assembly counters cannot be negative.")
        if value.removed_boundary_punctuation > value.merge_count:
            raise StageValidationError(
                "Assembly removed more boundary punctuation marks than it merged boundaries."
            )

    def encode(self, value: AssemblyArtifact) -> dict[str, Any]:
        return {
            "raw_segments": segments_to_payload(value.raw_segments),
            "assembled_segments": segments_to_payload(value.assembled_segments),
            "merge_count": value.merge_count,
            "removed_boundary_punctuation": value.removed_boundary_punctuation,
            "warnings": list(value.warnings),
        }

    def decode(self, payload: dict[str, Any]) -> AssemblyArtifact:
        return AssemblyArtifact(
            raw_segments=segments_from_payload(list(payload.get("raw_segments", []))),
            assembled_segments=segments_from_payload(list(payload.get("assembled_segments", []))),
            merge_count=int(payload.get("merge_count", 0) or 0),
            removed_boundary_punctuation=int(payload.get("removed_boundary_punctuation", 0) or 0),
            warnings=list(payload.get("warnings", [])),
        )

    @staticmethod
    def _merge_reason(
        previous: TranscriptSegment,
        current: TranscriptSegment,
        stage_input: AssemblyInput,
    ) -> str | None:
        if _speaker_boundary(previous, current):
            return None

        combined_duration = current.end - previous.start
        if combined_duration > stage_input.max_assembled_duration_seconds:
            return None

        gap = max(0.0, current.start - previous.end)
        if _is_terminal_incomplete(previous.text):
            if gap <= stage_input.max_incomplete_merge_gap_seconds:
                return "incomplete_ending"
            return None

        if gap > stage_input.max_merge_gap_seconds:
            return None

        if previous.text.rstrip().endswith((",", ";", ":", "—", "-")):
            return "open_punctuation"

        if not _has_terminal_punctuation(previous.text):
            first_character = _first_alpha(current.text)
            if first_character and first_character.islower():
                return "lowercase_continuation"
            if gap <= 0.35:
                return "unpunctuated_close_gap"

        return None


def _normalize_spacing(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    normalized = re.sub(r"\s+([,.;:!?])", r"\1", normalized)
    return normalized


def _last_word(text: str) -> str:
    words = _WORD_RE.findall(text.lower())
    return words[-1] if words else ""


def _first_alpha(text: str) -> str:
    return next((character for character in text.lstrip() if character.isalpha()), "")


def _has_terminal_punctuation(text: str) -> bool:
    return _TERMINAL_RE.search(text.rstrip()) is not None


def _is_terminal_incomplete(text: str) -> bool:
    return _has_terminal_punctuation(text) and _last_word(text) in _INCOMPLETE_ENDINGS


def _speaker_boundary(previous: TranscriptSegment, current: TranscriptSegment) -> bool:
    return previous.speaker != current.speaker and bool(previous.speaker or current.speaker)


def _open_incomplete_boundary(text: str) -> tuple[str, bool]:
    if not _is_terminal_incomplete(text):
        return text.rstrip(), False
    updated = _TERMINAL_RE.sub("", text.rstrip()).rstrip()
    return updated, updated != text.rstrip()


def _join_text(left: str, right: str) -> str:
    return _normalize_spacing(f"{left.rstrip()} {right.lstrip()}")


def _capitalize_first_letter(text: str) -> str:
    characters = list(text)
    for index, character in enumerate(characters):
        if character.isalpha():
            characters[index] = character.upper()
            break
    return "".join(characters)


def _tokens(segments: list[TranscriptSegment]) -> list[str]:
    return [token.lower() for segment in segments for token in _WORD_RE.findall(segment.text)]


def _unresolved_boundary_warning(
    previous: TranscriptSegment,
    current: TranscriptSegment,
    stage_input: AssemblyInput,
) -> str | None:
    if not _is_terminal_incomplete(previous.text):
        return None

    final_word = _last_word(previous.text)
    gap = max(0.0, current.start - previous.end)
    if _speaker_boundary(previous, current):
        reason = "speaker boundary"
    elif current.end - previous.start > stage_input.max_assembled_duration_seconds:
        reason = "maximum assembled duration"
    elif gap > stage_input.max_incomplete_merge_gap_seconds:
        reason = f"pause {gap:.3f}s exceeds " f"{stage_input.max_incomplete_merge_gap_seconds:.3f}s"
    else:
        reason = "safety policy"

    return (
        f"Incomplete boundary after '{final_word}' was preserved because of {reason}; "
        "transcript generation continued without changing spoken words."
    )


def _weighted_optional(
    first: float | None,
    second: float | None,
    first_weight: float,
    second_weight: float,
) -> float | None:
    values = [(first, first_weight), (second, second_weight)]
    available = [(value, weight) for value, weight in values if value is not None]
    if not available:
        return None
    denominator = sum(weight for _, weight in available)
    return sum(float(value) * weight for value, weight in available) / denominator
