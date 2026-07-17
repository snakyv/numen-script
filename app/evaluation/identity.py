from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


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
