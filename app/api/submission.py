from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import shutil
import unicodedata
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from fastapi import UploadFile

from app.api.errors import ApiContractError
from app.core.config import AppConfig
from app.core.exceptions import MediaDependencyError, MediaError
from app.media.file_utils import MEDIA_EXTENSIONS
from app.media.probe import get_media_duration_seconds
from app.storage.repository import JobRepository, WebJob, utc_now

DurationProbe = Callable[[Path], float]
JobIdFactory = Callable[[], str]
logger = logging.getLogger(__name__)

_UPLOAD_CHUNK_BYTES = 1024 * 1024
_MAX_FILENAME_CHARACTERS = 180
_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }
)
_WINDOWS_INVALID_CHARACTERS = re.compile(r'[<>:"|?*\x00-\x1f\x7f]')

WORKER_CONFIG_FIELDS: tuple[str, ...] = (
    "profile",
    "language",
    "device",
    "engine",
    "model_size",
    "compute_type",
    "beam_size",
    "batch_size",
    "temperature",
    "initial_prompt",
    "audio_enhance",
    "normalize_audio",
    "remove_silence",
    "explicit_overrides",
    "word_timestamps",
    "summary",
    "chapters",
    "action_items",
    "keywords",
    "diarize",
    "min_speakers",
    "max_speakers",
    "export_docx",
    "export_html",
    "export_json",
    "export_txt",
    "export_txt_timestamps",
    "export_srt",
    "export_vtt",
    "export_csv",
)


@dataclass(frozen=True, slots=True)
class SubmissionResult:
    """Accepted durable job plus immutable upload identity."""

    job: WebJob
    upload_size_bytes: int
    media_duration_seconds: float
    upload_sha256: str


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def worker_config_overrides(config: AppConfig) -> dict[str, Any]:
    """Persist only non-secret settings that a separate worker may reconstruct."""

    available = {field.name for field in fields(config)}
    return {
        name: _jsonable(getattr(config, name))
        for name in WORKER_CONFIG_FIELDS
        if name in available
    }


def normalize_upload_filename(filename: str | None) -> str:
    """Return a portable leaf filename or raise a safe request error."""

    raw = unicodedata.normalize("NFKC", str(filename or "")).replace("\\", "/")
    raw = "".join("_" if unicodedata.category(character).startswith("C") else character for character in raw)
    leaf = raw.rsplit("/", 1)[-1].strip().strip(". ")
    leaf = _WINDOWS_INVALID_CHARACTERS.sub("_", leaf)
    leaf = re.sub(r"\s+", " ", leaf).strip().strip(". ")

    if not leaf:
        raise ApiContractError.invalid_request(
            code="invalid_filename",
            message="The uploaded file must have a valid filename.",
            param="file",
        )

    utf16_units = len(leaf.encode("utf-16-le")) // 2
    if len(leaf) > _MAX_FILENAME_CHARACTERS or utf16_units > _MAX_FILENAME_CHARACTERS:
        raise ApiContractError.invalid_request(
            code="filename_too_long",
            message=f"The uploaded filename must not exceed {_MAX_FILENAME_CHARACTERS} characters.",
            param="file",
        )

    suffix = Path(leaf).suffix.lower()
    if suffix not in MEDIA_EXTENSIONS:
        raise ApiContractError.invalid_request(
            status_code=415,
            code="unsupported_media_type",
            message="The uploaded file extension is not supported.",
            param="file",
        )

    if leaf.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS:
        leaf = f"_{leaf}"

    return leaf


def _format_size_limit(size_bytes: int) -> str:
    gibibytes = size_bytes / (1024**3)
    if gibibytes >= 1:
        return f"{gibibytes:.2f} GB"
    return f"{size_bytes / (1024**2):.0f} MB"


def _build_queued_job(
    *,
    job_id: str,
    filename: str,
    destination: Path,
    config: AppConfig,
    upload_size: int,
    media_duration: float,
    upload_sha256: str,
) -> WebJob:
    now = utc_now()
    return WebJob(
        id=job_id,
        status="queued",
        original_filename=filename,
        uploaded_path=str(destination),
        created_at=now,
        updated_at=now,
        profile=config.profile,
        language=config.language,
        device=config.device or "auto",
        engine=config.engine or "profile",
        progress_message="Queued. Waiting for an available local worker.",
        settings={
            "upload_size_bytes": upload_size,
            "media_duration_seconds": media_duration,
            "upload_sha256": upload_sha256,
            "config_overrides": worker_config_overrides(config),
        },
    )


class SubmissionService:
    """Own the complete upload-to-durable-job transaction."""

    def __init__(
        self,
        *,
        upload_root: Path,
        repository: JobRepository,
        max_upload_bytes: int,
        max_media_duration_seconds: int,
        duration_probe: DurationProbe | None = None,
        job_id_factory: JobIdFactory | None = None,
    ) -> None:
        self.upload_root = Path(upload_root).expanduser().resolve()
        self.repository = repository
        self.max_upload_bytes = int(max_upload_bytes)
        self.max_media_duration_seconds = int(max_media_duration_seconds)
        self.duration_probe = duration_probe or get_media_duration_seconds
        self.job_id_factory = job_id_factory or (lambda: uuid.uuid4().hex)
        if self.max_upload_bytes < 1:
            raise ValueError("max_upload_bytes must be positive")
        if self.max_media_duration_seconds < 1:
            raise ValueError("max_media_duration_seconds must be positive")

    async def submit(self, upload: UploadFile | None, *, config: AppConfig) -> SubmissionResult:
        if upload is None:
            raise ApiContractError.invalid_request(
                code="file_required",
                message="A media file is required.",
                param="file",
            )

        job_directory: Path | None = None
        persisted = False

        try:
            try:
                config.validate()
            except ValueError as exc:
                raise ApiContractError.invalid_request(
                    code="invalid_transcription_options",
                    message=str(exc),
                ) from exc

            filename = normalize_upload_filename(upload.filename)
            job_id, job_directory = self._allocate_job_directory()
            destination = self._safe_destination(job_directory, filename)
            upload_size, upload_sha256 = await self._stream_upload(upload, destination)
            media_duration = await self._probe_duration(destination)

            job = _build_queued_job(
                job_id=job_id,
                filename=filename,
                destination=destination,
                config=config,
                upload_size=upload_size,
                media_duration=media_duration,
                upload_sha256=upload_sha256,
            )
            persist_task = asyncio.create_task(asyncio.to_thread(self.repository.create, job))
            try:
                stored_job = await asyncio.shield(persist_task)
            except asyncio.CancelledError:
                try:
                    await persist_task
                except Exception:
                    pass
                else:
                    persisted = True
                raise
            persisted = True
            return SubmissionResult(
                job=stored_job,
                upload_size_bytes=upload_size,
                media_duration_seconds=media_duration,
                upload_sha256=upload_sha256,
            )
        except ApiContractError:
            raise
        except MediaDependencyError as exc:
            raise ApiContractError.service_unavailable(
                code="media_dependency_unavailable",
                message="FFprobe is unavailable. Install FFmpeg and ensure ffprobe is on PATH.",
            ) from exc
        except MediaError as exc:
            raise ApiContractError.invalid_request(
                status_code=422,
                code="invalid_media",
                message="The uploaded file is not valid readable audio or video.",
                param="file",
            ) from exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise ApiContractError.internal() from exc
        finally:
            with suppress(Exception):
                await upload.close()
            if not persisted and job_directory is not None:
                self._cleanup_job_directory(job_directory)

    def _allocate_job_directory(self) -> tuple[str, Path]:
        self.upload_root.mkdir(parents=True, exist_ok=True)
        for _attempt in range(3):
            job_id = str(self.job_id_factory()).strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", job_id):
                raise RuntimeError("Job identifier factory returned an invalid identifier")
            candidate = (self.upload_root / job_id).resolve(strict=False)
            self._ensure_within(candidate, self.upload_root)
            try:
                candidate.mkdir(parents=False, exist_ok=False)
            except FileExistsError:
                continue
            return job_id, candidate
        raise RuntimeError("Could not allocate a unique upload directory")

    @staticmethod
    def _ensure_within(path: Path, parent: Path) -> None:
        try:
            path.relative_to(parent)
        except ValueError as exc:
            raise RuntimeError("Upload path escaped its isolated job directory") from exc

    def _safe_destination(self, job_directory: Path, filename: str) -> Path:
        destination = (job_directory / filename).resolve(strict=False)
        self._ensure_within(destination, job_directory)
        return destination

    async def _stream_upload(self, upload: UploadFile, destination: Path) -> tuple[int, str]:
        bytes_written = 0
        digest = hashlib.sha256()

        try:
            with destination.open("xb") as target:
                while True:
                    chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break

                    bytes_written += len(chunk)
                    if bytes_written > self.max_upload_bytes:
                        raise ApiContractError.invalid_request(
                            status_code=413,
                            code="payload_too_large",
                            message=(
                                "The uploaded file is too large. "
                                f"Maximum size: {_format_size_limit(self.max_upload_bytes)}."
                            ),
                            param="file",
                        )

                    digest.update(chunk)
                    target.write(chunk)
        finally:
            await upload.close()

        if bytes_written <= 0:
            raise ApiContractError.invalid_request(
                status_code=422,
                code="empty_file",
                message="The uploaded file is empty.",
                param="file",
            )

        return bytes_written, digest.hexdigest()

    async def _probe_duration(self, destination: Path) -> float:
        probe_task = asyncio.create_task(asyncio.to_thread(self.duration_probe, destination))
        try:
            duration = float(await asyncio.shield(probe_task))
        except asyncio.CancelledError:
            with suppress(Exception):
                await probe_task
            raise

        if not math.isfinite(duration) or duration <= 0:
            raise ApiContractError.invalid_request(
                status_code=422,
                code="invalid_media_duration",
                message="The uploaded file has no measurable media duration.",
                param="file",
            )
        if duration > self.max_media_duration_seconds:
            raise ApiContractError.invalid_request(
                status_code=422,
                code="media_too_long",
                message=(
                    "The uploaded media exceeds the maximum duration of "
                    f"{self.max_media_duration_seconds} seconds."
                ),
                param="file",
            )
        return duration

    @staticmethod
    def _cleanup_job_directory(job_directory: Path) -> None:
        try:
            shutil.rmtree(job_directory)
        except FileNotFoundError:
            return
        except OSError:
            # Cleanup must never replace the original safe API error. The regular
            # retention process can remove an exceptional leftover later.
            logger.warning(
                "Could not remove failed upload directory: job_id=%s",
                job_directory.name,
                exc_info=True,
            )
