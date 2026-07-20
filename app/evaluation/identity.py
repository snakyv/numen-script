from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize a semantic payload deterministically for identity hashing."""

    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def semantic_identity(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_relative_path(value: str | Path) -> str:
    """Return one platform-independent, traversal-safe relative path.

    Corpus identities must not change merely because a manifest moved between
    Windows and POSIX.  Backslashes are therefore treated as separators before
    validating the path.  Absolute paths, drive-qualified paths and traversal
    components are rejected instead of silently normalised.
    """

    raw = str(value).replace("\\", "/")
    if not raw or raw.startswith("/") or _WINDOWS_DRIVE_RE.match(raw):
        raise ValueError(f"Path must be relative and platform independent: {value!r}.")
    path = PurePosixPath(raw)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Path contains an unsafe component: {value!r}.")
    return path.as_posix()


def content_addressed_root(
    manifest_payload: Mapping[str, Any],
    file_records: Iterable[Mapping[str, Any]],
) -> str:
    """Build a Merkle-like root from canonical semantics and file identities."""

    records: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    for raw in file_records:
        path = normalize_relative_path(str(raw["path"]))
        record = {
            "path": path,
            "size_bytes": (None if raw.get("size_bytes") is None else int(raw["size_bytes"])),
            "sha256": str(raw["sha256"]).lower(),
            "kind": str(raw.get("kind", "artifact")),
        }
        previous = seen.get(path)
        if previous is not None:
            if previous != record:
                raise ValueError(f"Conflicting content-addressed path: {path!r}.")
            continue
        seen[path] = record
        records.append(record)
    records.sort(key=lambda item: (item["path"], item["kind"]))
    canonical_manifest_sha256 = semantic_identity(dict(manifest_payload))
    return semantic_identity(
        {
            "schema_version": 1,
            "canonical_manifest_sha256": canonical_manifest_sha256,
            "files": records,
        }
    )


@dataclass(frozen=True, slots=True)
class CorpusRevisionV2:
    """Portable identity record persisted into release evidence."""

    corpus_id: str
    revision: str
    manifest_sha256: str
    root_sha256: str
    normalization_digest: str | None
    annotation_guide_digest: str | None
    data_governance_digest: str | None
    frozen_at_utc: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def file_record(path: Path | str, *, relative_to: Path | str | None = None) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    root = None if relative_to is None else Path(relative_to).expanduser().resolve()
    name = source.name if root is None else source.relative_to(root).as_posix()
    stat = source.stat()
    return {
        "path": name,
        "size_bytes": int(stat.st_size),
        "sha256": sha256_file(source),
    }


def directory_identity(
    root: Path | str,
    *,
    exclude_parts: Iterable[str] = (),
    include_suffixes: Iterable[str] | None = None,
) -> str:
    """Hash file names and bytes without depending on mtimes or traversal order."""

    base = Path(root).expanduser().resolve()
    excluded = frozenset(exclude_parts)
    suffixes = None if include_suffixes is None else frozenset(include_suffixes)
    records: list[dict[str, Any]] = []
    for path in sorted(item for item in base.rglob("*") if item.is_file()):
        relative = path.relative_to(base)
        if excluded.intersection(relative.parts):
            continue
        if suffixes is not None and path.suffix.lower() not in suffixes:
            continue
        records.append(file_record(path, relative_to=base))
    return semantic_identity(records)


def identity_mapping(payload: Mapping[str, Any], keys: Iterable[str]) -> dict[str, str | None]:
    return {
        key: (str(payload[key]) if isinstance(payload.get(key), str) and payload[key] else None)
        for key in keys
    }
