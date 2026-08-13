from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.storage.models import TranscriptDocumentRow, TranscriptRevisionRow
from app.storage.repository import utc_datetime
from app.transcript.contracts import (
    EncodedTranscriptPayload,
    TranscriptPayload,
    decode_payload,
)


class TranscriptNotFoundError(LookupError):
    pass


class TranscriptRevisionNotFoundError(LookupError):
    pass


class TranscriptConflictError(RuntimeError):
    def __init__(self, current: TranscriptDocument) -> None:
        super().__init__("The transcript was changed by another editor.")
        self.current = current


class TranscriptMutationError(RuntimeError):
    def __init__(self, current: TranscriptDocument) -> None:
        super().__init__("The mutation id was already used for different transcript content.")
        self.current = current


@dataclass(frozen=True, slots=True)
class TranscriptDocument:
    job_id: str
    revision: int
    sha256: str
    source_result_sha256: str
    created_at: datetime
    updated_at: datetime
    payload: TranscriptPayload

    def to_dict(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "revision": self.revision,
            "sha256": self.sha256,
            "source_result_sha256": self.source_result_sha256,
            "created_at": _iso_utc(self.created_at),
            "updated_at": _iso_utc(self.updated_at),
            "schema_version": self.payload.schema_version,
            "duration_seconds": self.payload.duration_seconds,
            "detected_language": self.payload.detected_language,
            "speakers": list(self.payload.speakers),
            "segments": [segment.to_dict() for segment in self.payload.segments],
        }


@dataclass(frozen=True, slots=True)
class TranscriptRevision:
    job_id: str
    revision: int
    sha256: str
    parent_revision: int | None
    mutation_id: str | None
    reason: str
    restored_from_revision: int | None
    created_at: datetime

    def to_dict(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "revision": self.revision,
            "sha256": self.sha256,
            "parent_revision": self.parent_revision,
            "mutation_id": self.mutation_id,
            "reason": self.reason,
            "restored_from_revision": self.restored_from_revision,
            "created_at": _iso_utc(self.created_at),
        }


@dataclass(frozen=True, slots=True)
class TranscriptSaveOutcome:
    document: TranscriptDocument
    applied_revision: int
    idempotent_replay: bool


class TranscriptWorkspaceRepository:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        max_revisions_per_job: int | None = None,
    ) -> None:
        self._sessions = session_factory
        self._max_revisions = None if max_revisions_per_job is None else max(2, int(max_revisions_per_job))

    def get(self, job_id: str) -> TranscriptDocument | None:
        with self._sessions() as session:
            row = session.get(TranscriptDocumentRow, job_id)
            return None if row is None else self._document_from_row(row)

    def get_or_create(
        self,
        job_id: str,
        *,
        encoded: EncodedTranscriptPayload,
        source_result_sha256: str,
    ) -> TranscriptDocument:
        with self._write_transaction() as session:
            existing = session.get(TranscriptDocumentRow, job_id)
            if existing is not None:
                return self._document_from_row(existing)

            now = utc_datetime()
            document = TranscriptDocumentRow(
                job_id=job_id,
                revision=1,
                schema_version=encoded.payload.schema_version,
                payload_compressed=encoded.compressed,
                payload_size_bytes=encoded.size_bytes,
                sha256=encoded.sha256,
                source_result_sha256=source_result_sha256,
                created_at=now,
                updated_at=now,
            )
            revision = TranscriptRevisionRow(
                job_id=job_id,
                revision=1,
                schema_version=encoded.payload.schema_version,
                payload_compressed=encoded.compressed,
                payload_size_bytes=encoded.size_bytes,
                sha256=encoded.sha256,
                parent_revision=None,
                parent_sha256=None,
                mutation_id=None,
                reason="initial_import",
                restored_from_revision=None,
                created_at=now,
            )
            session.add_all([document, revision])
            session.flush()
            return self._document_from_row(document)

    def save(
        self,
        job_id: str,
        *,
        base_revision: int,
        base_sha256: str,
        mutation_id: str,
        encoded: EncodedTranscriptPayload,
    ) -> TranscriptSaveOutcome:
        with self._write_transaction() as session:
            row = session.get(TranscriptDocumentRow, job_id)
            if row is None:
                raise TranscriptNotFoundError(job_id)

            replay = session.scalar(
                select(TranscriptRevisionRow).where(
                    TranscriptRevisionRow.job_id == job_id,
                    TranscriptRevisionRow.mutation_id == mutation_id,
                )
            )
            if replay is not None:
                current = self._document_from_row(row)
                if (
                    replay.sha256 != encoded.sha256
                    or replay.parent_revision != base_revision
                    or replay.parent_sha256 != base_sha256
                ):
                    raise TranscriptMutationError(current)
                return TranscriptSaveOutcome(
                    document=current,
                    applied_revision=replay.revision,
                    idempotent_replay=True,
                )

            if row.revision != base_revision or row.sha256 != base_sha256:
                raise TranscriptConflictError(self._document_from_row(row))

            if row.sha256 == encoded.sha256:
                return TranscriptSaveOutcome(
                    document=self._document_from_row(row),
                    applied_revision=row.revision,
                    idempotent_replay=False,
                )

            next_revision = row.revision + 1
            now = utc_datetime()
            changed = session.execute(
                update(TranscriptDocumentRow)
                .where(
                    TranscriptDocumentRow.job_id == job_id,
                    TranscriptDocumentRow.revision == base_revision,
                    TranscriptDocumentRow.sha256 == base_sha256,
                )
                .values(
                    revision=next_revision,
                    schema_version=encoded.payload.schema_version,
                    payload_compressed=encoded.compressed,
                    payload_size_bytes=encoded.size_bytes,
                    sha256=encoded.sha256,
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            if changed.rowcount != 1:
                current_row = session.get(
                    TranscriptDocumentRow,
                    job_id,
                    populate_existing=True,
                )
                if current_row is None:
                    raise TranscriptNotFoundError(job_id)
                raise TranscriptConflictError(self._document_from_row(current_row))

            session.add(
                TranscriptRevisionRow(
                    job_id=job_id,
                    revision=next_revision,
                    schema_version=encoded.payload.schema_version,
                    payload_compressed=encoded.compressed,
                    payload_size_bytes=encoded.size_bytes,
                    sha256=encoded.sha256,
                    parent_revision=base_revision,
                    parent_sha256=base_sha256,
                    mutation_id=mutation_id,
                    reason="autosave",
                    restored_from_revision=None,
                    created_at=now,
                )
            )
            session.flush()
            self._prune_revisions(session, job_id)
            updated = session.get(
                TranscriptDocumentRow,
                job_id,
                populate_existing=True,
            )
            if updated is None:
                raise TranscriptNotFoundError(job_id)
            return TranscriptSaveOutcome(
                document=self._document_from_row(updated),
                applied_revision=next_revision,
                idempotent_replay=False,
            )

    def restore(
        self,
        job_id: str,
        revision: int,
        *,
        base_revision: int,
        base_sha256: str,
        mutation_id: str,
    ) -> TranscriptSaveOutcome:
        with self._write_transaction() as session:
            row = session.get(TranscriptDocumentRow, job_id)
            if row is None:
                raise TranscriptNotFoundError(job_id)

            replay = session.scalar(
                select(TranscriptRevisionRow).where(
                    TranscriptRevisionRow.job_id == job_id,
                    TranscriptRevisionRow.mutation_id == mutation_id,
                )
            )
            if replay is not None:
                current = self._document_from_row(row)
                if (
                    replay.reason != "restore"
                    or replay.restored_from_revision != revision
                    or replay.parent_revision != base_revision
                    or replay.parent_sha256 != base_sha256
                ):
                    raise TranscriptMutationError(current)
                return TranscriptSaveOutcome(
                    document=current,
                    applied_revision=replay.revision,
                    idempotent_replay=True,
                )

            if row.revision != base_revision or row.sha256 != base_sha256:
                raise TranscriptConflictError(self._document_from_row(row))

            source = session.get(TranscriptRevisionRow, (job_id, revision))
            if source is None:
                raise TranscriptRevisionNotFoundError(f"{job_id}:{revision}")

            next_revision = row.revision + 1
            now = utc_datetime()
            changed = session.execute(
                update(TranscriptDocumentRow)
                .where(
                    TranscriptDocumentRow.job_id == job_id,
                    TranscriptDocumentRow.revision == base_revision,
                    TranscriptDocumentRow.sha256 == base_sha256,
                )
                .values(
                    revision=next_revision,
                    schema_version=source.schema_version,
                    payload_compressed=source.payload_compressed,
                    payload_size_bytes=source.payload_size_bytes,
                    sha256=source.sha256,
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            if changed.rowcount != 1:
                current_row = session.get(
                    TranscriptDocumentRow,
                    job_id,
                    populate_existing=True,
                )
                if current_row is None:
                    raise TranscriptNotFoundError(job_id)
                raise TranscriptConflictError(self._document_from_row(current_row))

            session.add(
                TranscriptRevisionRow(
                    job_id=job_id,
                    revision=next_revision,
                    schema_version=source.schema_version,
                    payload_compressed=source.payload_compressed,
                    payload_size_bytes=source.payload_size_bytes,
                    sha256=source.sha256,
                    parent_revision=base_revision,
                    parent_sha256=base_sha256,
                    mutation_id=mutation_id,
                    reason="restore",
                    restored_from_revision=revision,
                    created_at=now,
                )
            )
            session.flush()
            self._prune_revisions(session, job_id)
            updated = session.get(
                TranscriptDocumentRow,
                job_id,
                populate_existing=True,
            )
            if updated is None:
                raise TranscriptNotFoundError(job_id)
            return TranscriptSaveOutcome(
                document=self._document_from_row(updated),
                applied_revision=next_revision,
                idempotent_replay=False,
            )

    def list_revisions(self, job_id: str, *, limit: int = 100) -> list[TranscriptRevision]:
        safe_limit = min(250, max(1, int(limit)))
        with self._sessions() as session:
            document = session.get(TranscriptDocumentRow, job_id)
            if document is None:
                raise TranscriptNotFoundError(job_id)
            rows = session.scalars(
                select(TranscriptRevisionRow)
                .where(TranscriptRevisionRow.job_id == job_id)
                .order_by(TranscriptRevisionRow.revision.desc())
                .limit(safe_limit)
            ).all()
            return [self._revision_from_row(row) for row in rows]

    def get_revision_document(self, job_id: str, revision: int) -> TranscriptDocument:
        with self._sessions() as session:
            document = session.get(TranscriptDocumentRow, job_id)
            if document is None:
                raise TranscriptNotFoundError(job_id)
            snapshot = session.get(TranscriptRevisionRow, (job_id, revision))
            if snapshot is None:
                raise TranscriptRevisionNotFoundError(f"{job_id}:{revision}")
            return TranscriptDocument(
                job_id=job_id,
                revision=snapshot.revision,
                sha256=snapshot.sha256,
                source_result_sha256=document.source_result_sha256,
                created_at=document.created_at,
                updated_at=snapshot.created_at,
                payload=decode_payload(
                    snapshot.payload_compressed,
                    expected_size=snapshot.payload_size_bytes,
                    expected_sha256=snapshot.sha256,
                ),
            )

    @contextmanager
    def _write_transaction(self) -> Iterator[Session]:
        session = self._sessions()
        try:
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            yield session
            session.commit()
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    def _prune_revisions(self, session: Session, job_id: str) -> None:
        if self._max_revisions is None:
            return
        revisions = list(
            session.scalars(
                select(TranscriptRevisionRow.revision)
                .where(TranscriptRevisionRow.job_id == job_id)
                .order_by(TranscriptRevisionRow.revision.desc())
            )
        )
        if len(revisions) <= self._max_revisions:
            return
        keep = set(revisions[: self._max_revisions - 1])
        keep.add(1)
        session.execute(
            delete(TranscriptRevisionRow).where(
                TranscriptRevisionRow.job_id == job_id,
                TranscriptRevisionRow.revision.not_in(keep),
            )
        )

    @staticmethod
    def _document_from_row(row: TranscriptDocumentRow) -> TranscriptDocument:
        return TranscriptDocument(
            job_id=row.job_id,
            revision=row.revision,
            sha256=row.sha256,
            source_result_sha256=row.source_result_sha256,
            created_at=row.created_at,
            updated_at=row.updated_at,
            payload=decode_payload(
                row.payload_compressed,
                expected_size=row.payload_size_bytes,
                expected_sha256=row.sha256,
            ),
        )

    @staticmethod
    def _revision_from_row(row: TranscriptRevisionRow) -> TranscriptRevision:
        return TranscriptRevision(
            job_id=row.job_id,
            revision=row.revision,
            sha256=row.sha256,
            parent_revision=row.parent_revision,
            mutation_id=row.mutation_id,
            reason=row.reason,
            restored_from_revision=row.restored_from_revision,
            created_at=row.created_at,
        )


def _iso_utc(value: datetime) -> str:
    aware = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat()
