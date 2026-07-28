from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_HF_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MUTABLE_REVISIONS = frozenset({"default", "latest", "main", "master", "stable"})


@dataclass(frozen=True, slots=True)
class FasterWhisperModelSource:
    """Resolved source passed to ``faster_whisper.WhisperModel``."""

    identifier: str
    declared_revision: str | None
    loader_revision: str | None
    local_path: Path | None


def is_immutable_model_revision(revision: str | None, *, local_model: bool) -> bool:
    """Return whether a revision can support reproducible release evidence.

    Hub-backed Faster-Whisper models must use the exact 40-character commit
    returned by Hugging Face. A local converted model is content-addressed by
    ``NUMEN_MODEL_PATH``, so its non-mutable human revision label may be used in
    addition to the directory SHA-256 identity.
    """

    normalized = (revision or "").strip()
    if not normalized or normalized.lower() in _MUTABLE_REVISIONS:
        return False
    return local_model or bool(_HF_COMMIT_RE.fullmatch(normalized))


def is_model_content_digest(value: str | None) -> bool:
    """Return whether a local-model content identity is a canonical SHA-256."""

    return bool(value and _SHA256_RE.fullmatch(value))


def resolve_faster_whisper_model_source(
    requested_model: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> FasterWhisperModelSource:
    """Resolve a local model directory or a revision-pinned Hub model."""

    environment = os.environ if environ is None else environ
    revision = (
        environment.get("NUMEN_MODEL_REVISION", "").strip()
        or environment.get("HF_MODEL_REVISION", "").strip()
        or None
    )
    path_value = environment.get("NUMEN_MODEL_PATH", "").strip()
    if path_value:
        candidate = Path(path_value).expanduser()
        symlink = candidate.is_symlink()
        path = candidate.resolve()
        if symlink or not path.is_dir():
            raise ValueError(
                "NUMEN_MODEL_PATH must reference a regular local CTranslate2 model directory: "
                f"{path}."
            )
        return FasterWhisperModelSource(
            identifier=str(path),
            declared_revision=revision,
            loader_revision=None,
            local_path=path,
        )
    return FasterWhisperModelSource(
        identifier=requested_model,
        declared_revision=revision,
        loader_revision=revision,
        local_path=None,
    )


__all__ = [
    "FasterWhisperModelSource",
    "is_immutable_model_revision",
    "is_model_content_digest",
    "resolve_faster_whisper_model_source",
]
