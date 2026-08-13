from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.core.models import TranscriptSegment
from app.export.subtitle_cues import SubtitleCue, build_subtitle_track
from app.export.time_format import format_timestamp
from app.transcript.contracts import encode_payload, payload_from_result, payload_with_segments
from app.transcript.repository import (
    TranscriptDocument,
    TranscriptRevision,
    TranscriptSaveOutcome,
    TranscriptWorkspaceRepository,
)


@dataclass(frozen=True, slots=True)
class TranscriptExport:
    payload: bytes
    media_type: str
    extension: str


class TranscriptWorkspaceService:
    def __init__(self, repository: TranscriptWorkspaceRepository) -> None:
        self.repository = repository

    def ensure_document(
        self,
        job_id: str,
        source_result: Mapping[str, Any],
    ) -> TranscriptDocument:
        existing = self.repository.get(job_id)
        if existing is not None:
            return existing
        payload = payload_from_result(source_result)
        encoded = encode_payload(payload)
        return self.repository.get_or_create(
            job_id,
            encoded=encoded,
            source_result_sha256=_source_result_sha256(source_result),
        )

    def save_document(
        self,
        job_id: str,
        *,
        base_revision: int,
        base_sha256: str,
        mutation_id: str,
        segments: Sequence[Mapping[str, Any]],
    ) -> TranscriptSaveOutcome:
        current = self.repository.get(job_id)
        if current is None:
            raise LookupError(f"Transcript document does not exist: {job_id}")
        payload = payload_with_segments(current.payload, segments)
        return self.repository.save(
            job_id,
            base_revision=base_revision,
            base_sha256=base_sha256,
            mutation_id=mutation_id,
            encoded=encode_payload(payload),
        )

    def restore_revision(
        self,
        job_id: str,
        revision: int,
        *,
        base_revision: int,
        base_sha256: str,
        mutation_id: str,
    ) -> TranscriptSaveOutcome:
        return self.repository.restore(
            job_id,
            revision,
            base_revision=base_revision,
            base_sha256=base_sha256,
            mutation_id=mutation_id,
        )

    def list_revisions(self, job_id: str, *, limit: int = 100) -> list[TranscriptRevision]:
        return self.repository.list_revisions(job_id, limit=limit)

    def get_revision_document(self, job_id: str, revision: int) -> TranscriptDocument:
        return self.repository.get_revision_document(job_id, revision)

    def export(
        self,
        document: TranscriptDocument,
        format_name: str,
        *,
        include_timestamps: bool = True,
        include_speakers: bool = True,
    ) -> TranscriptExport:
        normalized_format = format_name.strip().lower()
        if normalized_format == "json":
            payload = (
                json.dumps(
                    document.to_dict(),
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            return TranscriptExport(
                payload=payload.encode("utf-8"),
                media_type="application/json",
                extension="json",
            )

        core_segments = [
            TranscriptSegment(
                id=index + 1,
                start=segment.start,
                end=segment.end,
                text=segment.text,
                speaker=segment.speaker if include_speakers else None,
                avg_logprob=segment.avg_logprob,
                no_speech_prob=segment.no_speech_prob,
                compression_ratio=segment.compression_ratio,
                quality_flags=list(segment.quality_flags),
            )
            for index, segment in enumerate(document.payload.segments)
            if segment.text.strip()
        ]
        track = build_subtitle_track(
            core_segments,
            audio_duration_seconds=document.payload.duration_seconds,
        )

        if normalized_format == "txt":
            text = _render_txt(
                track.cues,
                include_timestamps=include_timestamps,
                include_speakers=include_speakers,
            )
            return TranscriptExport(
                payload=text.encode("utf-8"),
                media_type="text/plain",
                extension="txt",
            )
        if normalized_format == "srt":
            return TranscriptExport(
                payload=_render_srt(track.cues, include_speakers=include_speakers).encode("utf-8"),
                media_type="application/x-subrip",
                extension="srt",
            )
        if normalized_format == "vtt":
            return TranscriptExport(
                payload=_render_vtt(track.cues, include_speakers=include_speakers).encode("utf-8"),
                media_type="text/vtt",
                extension="vtt",
            )
        raise ValueError(f"Unsupported transcript export format: {format_name}")


def _source_result_sha256(result: Mapping[str, Any]) -> str:
    raw = json.dumps(
        result,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _speaker_prefix(cue: SubtitleCue, *, include_speakers: bool) -> str:
    return f"{cue.speaker}: " if include_speakers and cue.speaker else ""


def _render_txt(
    cues: Sequence[SubtitleCue],
    *,
    include_timestamps: bool,
    include_speakers: bool,
) -> str:
    lines: list[str] = []
    for cue in cues:
        pieces: list[str] = []
        if include_timestamps:
            pieces.append(f"[{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}]")
        prefix = _speaker_prefix(cue, include_speakers=include_speakers)
        pieces.append(f"{prefix}{cue.text.replace(chr(10), ' ')}")
        lines.append(" ".join(pieces).strip())
    return "\n".join(lines) + ("\n" if lines else "")


def _render_srt(cues: Sequence[SubtitleCue], *, include_speakers: bool) -> str:
    blocks = [
        (
            f"{cue.index}\n"
            f"{format_timestamp(cue.start, decimal_marker=',')} --> "
            f"{format_timestamp(cue.end, decimal_marker=',')}\n"
            f"{_speaker_prefix(cue, include_speakers=include_speakers)}{cue.text}"
        )
        for cue in cues
    ]
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _render_vtt(cues: Sequence[SubtitleCue], *, include_speakers: bool) -> str:
    blocks = ["WEBVTT", ""]
    for cue in cues:
        blocks.append(f"{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}")
        blocks.append(f"{_speaker_prefix(cue, include_speakers=include_speakers)}{cue.text}")
        blocks.append("")
    return "\n".join(blocks)
