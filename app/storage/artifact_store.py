from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

_JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_KIND_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_RESULT_SCHEMA_VERSION = 1
_MEDIA_ONLY_KINDS = frozenset({"prepared_audio", "browser_media"})


class ArtifactStoreError(RuntimeError):
    """Base error raised by the local artifact store."""


class ArtifactSecurityError(ArtifactStoreError):
    """Raised when an artifact path attempts to escape its job directory."""


class ArtifactNotFoundError(ArtifactStoreError):
    """Raised when a referenced artifact does not exist."""


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Lightweight metadata persisted in SQLite for a filesystem artifact."""

    kind: str
    relative_path: str
    size_bytes: int
    sha256: str
    media_type: str
    schema_version: int = _RESULT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PublishedTranscription:
    """Filesystem publication result with complete artifact metadata."""

    result: ArtifactRecord
    exports: dict[str, ArtifactRecord]
    segment_count: int

    def result_metadata(self) -> dict[str, Any]:
        metadata = self.result.to_dict()
        metadata["segment_count"] = self.segment_count
        return metadata

    def legacy_files(self) -> dict[str, str]:
        files = {"json": self.result.relative_path}
        files.update({kind: record.relative_path for kind, record in self.exports.items()})
        return files


class ArtifactStore:
    """Job-scoped filesystem store with atomic writes and strict path isolation.

    SQLite stores only :class:`ArtifactRecord` metadata and relative paths. Every
    resolved file must remain below ``<root>/<job_id>`` after symlink resolution.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_database_path(cls, db_path: Path | str) -> ArtifactStore:
        """Create the conventional store next to the SQLite database."""

        database_path = Path(db_path).expanduser()
        return cls(database_path.parent / "artifacts")

    def job_directory(self, job_id: str, *, create: bool = True) -> Path:
        """Return the isolated directory for ``job_id`` after validation."""

        safe_job_id = self._validate_job_id(job_id)
        directory = self.root / safe_job_id
        if create:
            directory.mkdir(parents=True, exist_ok=True)

        resolved = directory.resolve()
        self._ensure_within(resolved, self.root)
        return resolved

    def run_directory(self, job_id: str, run_id: str, *, create: bool = True) -> Path:
        """Return an isolated directory for one durable execution attempt."""

        safe_run_id = self._validate_job_id(run_id)
        directory = self.job_directory(job_id, create=create) / "runs" / safe_run_id
        if create:
            directory.mkdir(parents=True, exist_ok=True)
        resolved = directory.resolve(strict=False)
        self._ensure_within(resolved, self.job_directory(job_id, create=False))
        return resolved

    def save_json(
        self,
        job_id: str,
        *,
        kind: str,
        payload: Mapping[str, Any],
        filename: str,
        run_id: str | None = None,
        overwrite: bool = True,
    ) -> ArtifactRecord:
        """Atomically serialize a JSON artifact inside the job directory.

        Immutable control-plane artifacts such as execution plans pass
        ``overwrite=False``. Repeating the same write is idempotent, while a
        different payload for the same run is rejected before any bytes change.
        """

        target = self._target_path(job_id, kind=kind, filename=filename, run_id=run_id)
        encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        if target.exists() and not overwrite:
            try:
                existing = target.read_bytes()
            except OSError as exc:
                raise ArtifactStoreError(f"Could not verify immutable artifact: {target}") from exc
            if existing != encoded:
                raise ArtifactStoreError(
                    f"Immutable artifact already exists with different content: {target}"
                )
        else:
            self._atomic_write_bytes(target, encoded)
        return self._record(job_id, kind, target, media_type="application/json")

    def import_file(
        self,
        job_id: str,
        *,
        kind: str,
        source: Path | str,
        filename: str | None = None,
        run_id: str | None = None,
    ) -> ArtifactRecord:
        """Atomically copy an existing file into the job artifact directory."""

        safe_kind = self._validate_kind(kind)
        source_path = Path(source).expanduser().resolve(strict=True)
        if not source_path.is_file():
            raise ArtifactNotFoundError(f"Artifact source is not a file: {source_path}")

        suffix = source_path.suffix.lower()
        target_name = filename or f"{safe_kind}{suffix}"
        target = self._target_path(job_id, kind=safe_kind, filename=target_name, run_id=run_id)

        if source_path != target:
            self._atomic_copy(source_path, target)

        media_type, _ = mimetypes.guess_type(target.name)
        return self._record(
            job_id,
            safe_kind,
            target,
            media_type=media_type or "application/octet-stream",
        )

    def publish_transcription_records(
        self,
        job_id: str,
        *,
        result_payload: Mapping[str, Any],
        exported_files: Mapping[str, Path | str],
        run_id: str | None = None,
    ) -> PublishedTranscription:
        """Persist a transcript and return complete metadata for DB registration."""

        result_record = self.save_json(
            job_id,
            kind="result",
            payload=result_payload,
            filename="result.json",
            run_id=run_id,
        )
        exports: dict[str, ArtifactRecord] = {}
        for kind, source in exported_files.items():
            if kind == "json" or kind in _MEDIA_ONLY_KINDS:
                continue
            exports[kind] = self.import_file(job_id, kind=kind, source=source, run_id=run_id)

        return PublishedTranscription(
            result=result_record,
            exports=exports,
            segment_count=self._segment_count(result_payload),
        )

    def publish_transcription(
        self,
        job_id: str,
        *,
        result_payload: Mapping[str, Any],
        exported_files: Mapping[str, Path | str],
        run_id: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Compatibility wrapper returning the Stage 1 metadata shape."""

        published = self.publish_transcription_records(
            job_id,
            result_payload=result_payload,
            exported_files=exported_files,
            run_id=run_id,
        )
        return published.result_metadata(), published.legacy_files()

    def inspect_existing(
        self,
        job_id: str,
        *,
        kind: str,
        reference: Mapping[str, Any] | ArtifactRecord | str,
    ) -> ArtifactRecord:
        """Build verified metadata for an already stored job artifact."""

        path = self.resolve(job_id, reference)
        media_type, _ = mimetypes.guess_type(path.name)
        return self._record(
            job_id,
            kind,
            path,
            media_type=media_type or "application/octet-stream",
        )

    def load_json(self, job_id: str, reference: Mapping[str, Any] | ArtifactRecord | str) -> dict[str, Any]:
        """Load a JSON artifact referenced by lightweight SQLite metadata."""

        path = self.resolve(job_id, reference)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactStoreError(f"Could not read JSON artifact: {path}") from exc

        if not isinstance(payload, dict):
            raise ArtifactStoreError(f"JSON artifact must contain an object: {path}")
        return payload

    def resolve(
        self,
        job_id: str,
        reference: Mapping[str, Any] | ArtifactRecord | str,
        *,
        must_exist: bool = True,
    ) -> Path:
        """Resolve a stored reference while preventing traversal and symlink escape."""

        relative_path = self._relative_path_from_reference(reference)
        pure_path = PurePosixPath(relative_path)
        if pure_path.is_absolute() or not pure_path.parts or ".." in pure_path.parts:
            raise ArtifactSecurityError("Artifact reference must be a safe relative path.")

        safe_job_id = self._validate_job_id(job_id)
        if pure_path.parts[0] != safe_job_id:
            raise ArtifactSecurityError("Artifact reference belongs to another job.")

        job_directory = self.job_directory(safe_job_id, create=False)
        candidate = (self.root / Path(*pure_path.parts)).resolve(strict=False)
        self._ensure_within(candidate, job_directory)

        if must_exist and (not candidate.exists() or not candidate.is_file()):
            raise ArtifactNotFoundError(f"Artifact does not exist: {relative_path}")
        return candidate

    def delete_job(self, job_id: str) -> bool:
        """Delete one isolated artifact directory."""

        directory = self.job_directory(job_id, create=False)
        if not directory.exists():
            return False
        shutil.rmtree(directory)
        return True

    @staticmethod
    def is_reference(value: object) -> bool:
        """Return whether ``value`` looks like lightweight artifact metadata."""

        return isinstance(value, Mapping) and isinstance(value.get("relative_path"), str)

    @staticmethod
    def segment_count(reference_or_result: Mapping[str, Any] | None) -> int:
        """Read a segment count from new metadata or a legacy inline result."""

        if not reference_or_result:
            return 0

        explicit = reference_or_result.get("segment_count")
        if isinstance(explicit, int) and explicit >= 0:
            return explicit

        segments = reference_or_result.get("segments")
        return len(segments) if isinstance(segments, list) else 0

    def _target_path(
        self,
        job_id: str,
        *,
        kind: str,
        filename: str,
        run_id: str | None = None,
    ) -> Path:
        self._validate_kind(kind)
        safe_name = Path(filename).name
        if not safe_name or safe_name in {".", ".."}:
            raise ArtifactSecurityError("Artifact filename is invalid.")

        directory = self.run_directory(job_id, run_id) if run_id is not None else self.job_directory(job_id)
        target = (directory / safe_name).resolve(strict=False)
        self._ensure_within(target, directory)
        return target

    def _record(self, job_id: str, kind: str, path: Path, *, media_type: str) -> ArtifactRecord:
        self._ensure_within(path.resolve(strict=True), self.job_directory(job_id, create=False))
        relative = path.resolve(strict=True).relative_to(self.root).as_posix()
        return ArtifactRecord(
            kind=self._validate_kind(kind),
            relative_path=relative,
            size_bytes=path.stat().st_size,
            sha256=self._sha256(path),
            media_type=media_type,
        )

    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_path = Path(temporary.name)

            os.replace(temporary_path, target)
            self._fsync_directory(target.parent)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _atomic_copy(self, source: Path, target: Path) -> None:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                with source.open("rb") as source_file:
                    shutil.copyfileobj(source_file, temporary, length=1024 * 1024)
                temporary.flush()
                os.fsync(temporary.fileno())

            os.replace(temporary_path, target)
            self._fsync_directory(target.parent)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _fsync_directory(directory: Path) -> None:
        if os.name == "nt":
            return
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _segment_count(payload: Mapping[str, Any]) -> int:
        segments = payload.get("segments")
        return len(segments) if isinstance(segments, list) else 0

    @staticmethod
    def _relative_path_from_reference(
        reference: Mapping[str, Any] | ArtifactRecord | str,
    ) -> str:
        if isinstance(reference, str):
            return reference.strip()
        if isinstance(reference, ArtifactRecord):
            return reference.relative_path.strip()

        value = reference.get("relative_path")
        if not isinstance(value, str):
            raise ArtifactSecurityError("Artifact metadata has no relative_path.")
        return value.strip()

    @staticmethod
    def _ensure_within(path: Path, directory: Path) -> None:
        try:
            path.relative_to(directory.resolve())
        except ValueError as exc:
            raise ArtifactSecurityError("Artifact path escapes its allowed job directory.") from exc

    @staticmethod
    def _validate_job_id(job_id: str) -> str:
        value = str(job_id).strip()
        if not _JOB_ID_PATTERN.fullmatch(value):
            raise ArtifactSecurityError("Invalid job identifier.")
        return value

    @staticmethod
    def _validate_kind(kind: str) -> str:
        value = str(kind).strip()
        if not _KIND_PATTERN.fullmatch(value):
            raise ArtifactSecurityError("Invalid artifact kind.")
        return value
