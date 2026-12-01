from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass
from enum import StrEnum
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import psutil

from app.asr.failures import ASRRuntimeFailure, classify_asr_failure, failure_code, public_failure_message
from app.asr.model_lifecycle import ASRRuntimeService, RuntimePreparationError
from app.asr.model_manager import clear_all_model_residency, model_manager_snapshot
from app.core.config import AppConfig
from app.core.models import RuntimeSettings
from app.core.pipeline import LocalTranscriber
from app.core.resource_manager import release_torch_memory
from app.pipeline.recovery import RecoverySource
from app.planning import execution_plan_to_dict
from app.storage.manifest import read_json, write_json
from app.ui.logger import setup_logger
from app.worker.stage_deadline import StageDeadlineMonitor

_RESULT_SCHEMA_VERSION = 1
_RESULT_FILENAME = "worker-process-result.json"
_MAX_REMOTE_TRACEBACK_CHARS = 32_768


def process_result_path(config: AppConfig) -> Path:
    """Return the fixed control file inside the current run directory."""

    return config.output_dir.parent / _RESULT_FILENAME


class ExecutionAbortReason(StrEnum):
    """Why the control plane stopped an isolated pipeline execution."""

    USER_CANCELLED = "user_cancelled"
    OWNERSHIP_LOST = "ownership_lost"
    WORKER_SHUTDOWN = "worker_shutdown"


@dataclass(frozen=True, slots=True)
class ProcessExecutionRequest:
    """Serializable command sent to the warm ML process."""

    config: AppConfig
    input_path: Path
    job_id: str
    run_id: str
    recovery_source: RecoverySource | None
    result_path: Path


@dataclass(frozen=True, slots=True)
class TranscriptionExecutionOutput:
    """Validated pipeline output returned to the durable control plane."""

    result_payload: dict[str, Any]
    exported_files: dict[str, Path]
    profile_name: str
    detected_language: str
    device: str
    settings: dict[str, Any]
    execution_time: float | None
    chunks_processed: int | None
    runtime: RuntimeSettings | None
    model_manager: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ProcessPreloadResult:
    """Validated model warmup result produced by the warm ML child."""

    owner_pid: int
    runtime: dict[str, Any]
    resource_admission: dict[str, Any]
    model_manager: dict[str, Any]
    elapsed_seconds: float


class ProcessPreloadError(RuntimeError):
    """Sanitized warmup failure returned by the isolated ML process."""

    def __init__(self, message: str, *, error_code: str) -> None:
        super().__init__(message)
        self.error_code = error_code


class ProcessExecutionAborted(RuntimeError):
    """Raised only after the isolated process has stopped writing run files."""

    def __init__(self, reason: ExecutionAbortReason) -> None:
        self.reason = reason
        super().__init__(f"Isolated transcription stopped: {reason.value}")


class ProcessTerminationError(RuntimeError):
    """Raised when the OS has not confirmed that the ML process exited."""

    def __init__(self, process_id: int | None) -> None:
        self.process_id = process_id
        super().__init__(
            "The isolated transcription process could not be stopped; "
            "the durable run was left owned until its lease expires."
        )


class RemotePipelineError(ASRRuntimeFailure):
    """Sanitized exception transported from the isolated ML process."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        resource_fallback_eligible: bool = False,
        resource_code: str | None = None,
        runtime: RuntimeSettings | None = None,
        remote_exception_type: str | None = None,
        remote_traceback: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = str(error_code)
        self.resource_fallback_eligible = bool(resource_fallback_eligible)
        self.resource_code = resource_code
        self.runtime = runtime
        self.remote_exception_type = remote_exception_type
        self.remote_traceback = remote_traceback


EventCallback = Callable[[str, str], None]
PlanCallback = Callable[[dict[str, Any]], None]
RecoveryCallback = Callable[[dict[str, Any]], None]
AbortCheck = Callable[[], ExecutionAbortReason | None]
ProcessTarget = Callable[[Connection, Any], None]


class ProcessTranscriptionExecutor:
    """Runs blocking native ML code behind a killable ``spawn`` boundary.

    The child stays alive after successful jobs so process-local model caches
    remain warm. Any pipeline failure or forced abort retires the child and the
    next job starts with a clean CUDA/native runtime.
    """

    def __init__(
        self,
        *,
        poll_interval_seconds: float,
        cancellation_grace_seconds: float,
        terminate_timeout_seconds: float,
        logger: logging.Logger,
        process_target: ProcessTarget | None = None,
    ) -> None:
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self.cancellation_grace_seconds = max(0.0, float(cancellation_grace_seconds))
        self.terminate_timeout_seconds = max(0.1, float(terminate_timeout_seconds))
        self.logger = logger
        self._context = multiprocessing.get_context("spawn")
        self._process_target = process_target or _pipeline_process_main
        self._lock = threading.RLock()
        self._process: BaseProcess | None = None
        self._os_process: psutil.Process | None = None
        self._descendants: dict[tuple[int, float], psutil.Process] = {}
        self._connection: Connection | None = None
        self._cancel_event: Any | None = None
        self._active = False
        self._forced_reason: ExecutionAbortReason | None = None

    @property
    def process_id(self) -> int | None:
        with self._lock:
            return None if self._process is None else self._process.pid

    @property
    def process_alive(self) -> bool:
        with self._lock:
            process = self._process
            if process is None:
                return False
            try:
                return process.is_alive()
            except ValueError:
                return False

    def preload(self, config: AppConfig) -> ProcessPreloadResult:
        """Warm the exact child that will execute subsequent transcription jobs."""

        request_id = uuid.uuid4().hex
        with self._lock:
            if self._active:
                raise RuntimeError("The isolated ML process is already executing a command.")
            self._ensure_process_locked()
            process = self._process
            connection = self._connection
            if process is None or connection is None:
                raise RuntimeError("The isolated ML process did not initialize.")
            self._active = True
            try:
                connection.send(
                    {
                        "type": "preload",
                        "request_id": request_id,
                        "config": config,
                    }
                )
            except Exception:
                self._active = False
                self._retire_process_locked(force=True)
                raise

        deadline = time.monotonic() + config.asr_model_preload_timeout_seconds
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProcessPreloadError(
                        "Model preload exceeded the configured timeout.",
                        error_code="model_preload_timeout",
                    )
                message = self._receive_message(
                    connection,
                    timeout_seconds=min(self.poll_interval_seconds, remaining),
                )
                if message is not None:
                    if message.get("request_id") != request_id:
                        raise RuntimeError(
                            "The isolated ML process returned a preload response for another request."
                        )
                    message_type = message.get("type")
                    if message_type == "preload_result":
                        return _preload_result_from_message(message, process_id=process.pid)
                    if message_type == "preload_error":
                        raise ProcessPreloadError(
                            str(message.get("message") or "Model preload failed."),
                            error_code=str(
                                message.get("error_code") or "model_preparation_failed"
                            ),
                        )
                    raise RuntimeError(
                        f"Unknown isolated-process preload message: {message_type!r}"
                    )

                try:
                    process_alive = process.is_alive()
                except ValueError:
                    process_alive = False
                if not process_alive:
                    raise ProcessPreloadError(
                        "The isolated ML process exited during model preload.",
                        error_code="worker_process_crashed",
                    )
        except BaseException:
            self._retire_process(force=True)
            raise
        finally:
            with self._lock:
                self._active = False

    def execute(
        self,
        request: ProcessExecutionRequest,
        *,
        event_callback: EventCallback,
        plan_callback: PlanCallback,
        recovery_callback: RecoveryCallback,
        abort_check: AbortCheck,
    ) -> TranscriptionExecutionOutput:
        """Execute one request while the caller continues enforcing DB fences."""

        started = time.perf_counter()
        with self._lock:
            if self._active:
                raise RuntimeError("The isolated ML process is already executing a job.")
            self._ensure_process_locked()
            process = self._process
            connection = self._connection
            cancel_event = self._cancel_event
            if process is None or connection is None or cancel_event is None:
                raise RuntimeError("The isolated ML process did not initialize.")
            self._active = True
            self._forced_reason = None
            cancel_event.clear()
            try:
                connection.send({"type": "run", "request": request})
            except Exception:
                self._active = False
                self._retire_process_locked(force=True)
                raise

        abort_reason: ExecutionAbortReason | None = None
        abort_started: float | None = None
        deadline = StageDeadlineMonitor(
            request.config.execution_stage_deadline_seconds,
            enforced=request.config.execution_resource_mode == "enforce",
        )

        def check_deadline() -> None:
            if deadline.expired and abort_reason is None:
                cancel_event.set()
                self._retire_process(force=True)
                raise RemotePipelineError(
                    f"Execution stage deadline exceeded: {deadline.stage_id}.",
                    error_code="stage_deadline_exceeded",
                    resource_fallback_eligible=False,
                )

        def observe_boundary(message: dict[str, Any]) -> None:
            if message.get("type") == "stage_boundary":
                deadline.observe(message.get("stage_id"), message.get("state"))

        try:
            while True:
                with self._lock:
                    if not self._capture_descendants_locked():
                        raise ProcessTerminationError(process.pid)
                forced_reason = self._current_forced_reason()
                observed_reason = forced_reason or abort_check()
                if observed_reason is not None and abort_reason is None:
                    abort_reason = observed_reason
                    abort_started = time.monotonic()
                    cancel_event.set()
                    self.logger.info(
                        "Stopping isolated pipeline: job_id=%s run_id=%s reason=%s",
                        request.job_id,
                        request.run_id,
                        abort_reason.value,
                    )

                check_deadline()
                message = self._receive_message(connection)
                if message is not None:
                    check_deadline()
                    terminal = self._handle_message(
                        message,
                        connection=connection,
                        request=request,
                        event_callback=event_callback,
                        plan_callback=plan_callback,
                        recovery_callback=recovery_callback,
                    )
                    observe_boundary(message)
                    if terminal is not None:
                        if abort_reason is not None:
                            self._retire_process(force=True)
                            raise ProcessExecutionAborted(abort_reason)
                        if isinstance(terminal, RemotePipelineError):
                            self._retire_process(force=True)
                            raise terminal
                        output = _load_execution_output(
                            request,
                            runtime_payload=terminal.get("runtime"),
                            model_manager_payload=terminal.get("model_manager"),
                            fallback_execution_time=round(time.perf_counter() - started, 4),
                        )
                        request.result_path.unlink(missing_ok=True)
                        return output

                if (
                    abort_reason is not None
                    and abort_started is not None
                    and time.monotonic() - abort_started >= self.cancellation_grace_seconds
                ):
                    self._retire_process(force=True)
                    raise ProcessExecutionAborted(abort_reason)

                try:
                    process_alive = process.is_alive()
                except ValueError:
                    process_alive = False
                if not process_alive:
                    # Final pipe messages can become readable just after the
                    # process exits. Drain them before declaring an unreported
                    # native crash.
                    message = self._receive_message(connection, timeout_seconds=0.0)
                    while message is not None:
                        check_deadline()
                        terminal = self._handle_message(
                            message,
                            connection=connection,
                            request=request,
                            event_callback=event_callback,
                            plan_callback=plan_callback,
                            recovery_callback=recovery_callback,
                        )
                        observe_boundary(message)
                        if abort_reason is not None:
                            self._retire_process(force=True)
                            raise ProcessExecutionAborted(abort_reason)
                        if isinstance(terminal, RemotePipelineError):
                            self._retire_process(force=True)
                            raise terminal
                        if terminal is not None:
                            output = _load_execution_output(
                                request,
                                runtime_payload=terminal.get("runtime"),
                                model_manager_payload=terminal.get("model_manager"),
                                fallback_execution_time=round(time.perf_counter() - started, 4),
                            )
                            request.result_path.unlink(missing_ok=True)
                            return output
                        message = self._receive_message(connection, timeout_seconds=0.0)
                    forced_reason = self._current_forced_reason()
                    if abort_reason is None and forced_reason is not None:
                        abort_reason = forced_reason
                    if abort_reason is not None:
                        self._retire_process(force=True)
                        raise ProcessExecutionAborted(abort_reason)
                    exit_code = process.exitcode
                    self._retire_process(force=True)
                    raise RemotePipelineError(
                        "The isolated transcription process exited unexpectedly.",
                        error_code="worker_process_crashed",
                        remote_exception_type="ProcessExit",
                        remote_traceback=f"child exit code: {exit_code}",
                    )
        except BaseException as exc:
            if request.result_path.exists():
                request.result_path.unlink(missing_ok=True)
            if not isinstance(exc, ProcessTerminationError):
                self._retire_process(force=True)
            raise
        finally:
            with self._lock:
                self._active = False
                self._forced_reason = None

    def force_stop(
        self,
        reason: ExecutionAbortReason = ExecutionAbortReason.WORKER_SHUTDOWN,
    ) -> None:
        """Immediately retire the active child from another control thread."""

        with self._lock:
            self._forced_reason = reason
            if self._cancel_event is not None:
                self._cancel_event.set()
            stopped = self._retire_process_locked(force=True)
            process_id = None if self._process is None else self._process.pid
        if not stopped:
            raise ProcessTerminationError(process_id)

    def close(self) -> None:
        """Gracefully stop an idle warm child, with a bounded hard-stop fallback."""

        with self._lock:
            if self._active:
                self._forced_reason = ExecutionAbortReason.WORKER_SHUTDOWN
                if self._cancel_event is not None:
                    self._cancel_event.set()
                stopped = self._retire_process_locked(force=True)
            else:
                stopped = self._retire_process_locked(force=False)
            process_id = None if self._process is None else self._process.pid
        if not stopped:
            raise ProcessTerminationError(process_id)

    def _ensure_process_locked(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        if not self._retire_process_locked(force=True):
            raise ProcessTerminationError(None if self._process is None else self._process.pid)
        parent_connection, child_connection = self._context.Pipe(duplex=True)
        cancel_event = self._context.Event()
        process = self._context.Process(
            target=self._process_target,
            args=(child_connection, cancel_event),
            name="numen-ml-executor",
            daemon=False,
        )
        try:
            process.start()
        except Exception:
            parent_connection.close()
            child_connection.close()
            raise
        child_connection.close()
        self._process = process
        self._os_process = None
        with suppress(psutil.NoSuchProcess):
            self._os_process = psutil.Process(process.pid)
        self._descendants.clear()
        self._connection = parent_connection
        self._cancel_event = cancel_event

    def _retire_process(self, *, force: bool) -> None:
        with self._lock:
            stopped = self._retire_process_locked(force=force)
            process_id = None if self._process is None else self._process.pid
        if not stopped:
            raise ProcessTerminationError(process_id)

    def _retire_process_locked(self, *, force: bool) -> bool:
        process = self._process
        connection = self._connection
        if not self._capture_descendants_locked():
            return False
        if process is not None:
            if process.is_alive() and not force and connection is not None:
                with suppress(BrokenPipeError, EOFError, OSError):
                    connection.send({"type": "shutdown"})
                process.join(timeout=self.terminate_timeout_seconds)
            if process.is_alive():
                with suppress(OSError):
                    process.terminate()
                process.join(timeout=self.terminate_timeout_seconds)
            if process.is_alive() and hasattr(process, "kill"):
                with suppress(OSError):
                    process.kill()
                process.join(timeout=self.terminate_timeout_seconds)
            if process.is_alive():
                return False
        # Native tools may outlive the ML parent. Do not reuse a warm slot or
        # acknowledge cancellation until all observed descendants stopped writing.
        descendants = list(self._descendants.values())
        for child in descendants:
            with suppress(psutil.NoSuchProcess):
                try:
                    child.terminate()
                except psutil.AccessDenied:
                    return False
        _, alive = psutil.wait_procs(descendants, timeout=self.terminate_timeout_seconds)
        for child in alive:
            with suppress(psutil.NoSuchProcess):
                try:
                    child.kill()
                except psutil.AccessDenied:
                    return False
        _, alive = psutil.wait_procs(alive, timeout=self.terminate_timeout_seconds)
        for child in alive:
            with suppress(psutil.NoSuchProcess):
                if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                    return False
        if process is not None and not self._active:
            with suppress(ValueError):
                process.close()
        if connection is not None:
            with suppress(OSError):
                connection.close()
        self._process = None
        self._os_process = None
        self._descendants.clear()
        self._connection = None
        self._cancel_event = None
        return True

    def _capture_descendants_locked(self) -> bool:
        root = self._os_process
        if root is None:
            return True
        try:
            for identity, child in tuple(self._descendants.items()):
                if not child.is_running():
                    self._descendants.pop(identity, None)
            if root.is_running():
                for child in root.children(recursive=True):
                    with suppress(psutil.NoSuchProcess):
                        self._descendants[(child.pid, child.create_time())] = child
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            return False
        return True

    def _current_forced_reason(self) -> ExecutionAbortReason | None:
        with self._lock:
            return self._forced_reason

    def _receive_message(
        self,
        connection: Connection,
        *,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        timeout = self.poll_interval_seconds if timeout_seconds is None else timeout_seconds
        try:
            if not connection.poll(timeout):
                return None
            message = connection.recv()
        except (BrokenPipeError, EOFError, OSError):
            return None
        if not isinstance(message, dict):
            raise RuntimeError("The isolated ML process returned an invalid protocol message.")
        return message

    def _handle_message(
        self,
        message: dict[str, Any],
        *,
        connection: Connection,
        request: ProcessExecutionRequest,
        event_callback: EventCallback,
        plan_callback: PlanCallback,
        recovery_callback: RecoveryCallback,
    ) -> dict[str, Any] | RemotePipelineError | None:
        if message.get("job_id") != request.job_id or message.get("run_id") != request.run_id:
            raise RuntimeError("The isolated ML process returned a message for another run.")
        message_type = message.get("type")
        if message_type == "stage_boundary":
            return None
        if message_type == "event":
            event_callback(str(message.get("stage", "processing")), str(message.get("message", "")))
            return None
        if message_type in {"plan", "recovery"}:
            request_id = str(message.get("request_id", ""))
            try:
                payload = message.get("payload")
                if not isinstance(payload, dict):
                    raise RuntimeError(f"Invalid {message_type} callback payload.")
                if message_type == "plan":
                    plan_callback(payload)
                else:
                    recovery_callback(payload)
            except BaseException as exc:
                try:
                    connection.send(
                        {
                            "type": "ack",
                            "request_id": request_id,
                            "ok": False,
                            "error": type(exc).__name__,
                        }
                    )
                finally:
                    self._retire_process(force=True)
                raise
            connection.send({"type": "ack", "request_id": request_id, "ok": True})
            return None
        if message_type == "result":
            return message
        if message_type == "error":
            runtime = _runtime_from_payload(message.get("runtime"))
            return RemotePipelineError(
                str(message.get("message") or "The isolated transcription pipeline failed."),
                error_code=str(message.get("error_code") or "worker_process_failure"),
                resource_fallback_eligible=bool(message.get("resource_fallback_eligible", False)),
                resource_code=(
                    None if message.get("resource_code") is None else str(message["resource_code"])
                ),
                runtime=runtime,
                remote_exception_type=(
                    None
                    if message.get("exception_type") is None
                    else str(message["exception_type"])
                ),
                remote_traceback=(
                    None if message.get("traceback") is None else str(message["traceback"])
                ),
            )
        raise RuntimeError(f"Unknown isolated-process message type: {message_type!r}")


def _pipeline_process_main(connection: Connection, cancel_event: Any) -> None:
    """Long-lived child entry point. Must stay module-level for Windows spawn."""

    _ignore_parent_console_interrupts()
    logger = logging.getLogger("numen.worker.process")
    try:
        while True:
            try:
                command = connection.recv()
            except (EOFError, OSError):
                break
            if not isinstance(command, dict):
                break
            command_type = command.get("type")
            if command_type == "shutdown":
                break
            if command_type == "preload":
                config = command.get("config")
                request_id = command.get("request_id")
                if not isinstance(config, AppConfig) or not isinstance(request_id, str):
                    break
                logger = _setup_isolated_logger(
                    config.log_dir,
                    privacy_mode=config.privacy_mode,
                )
                _run_preload_request(connection, config, request_id, logger)
                continue
            if command_type != "run" or not isinstance(
                command.get("request"), ProcessExecutionRequest
            ):
                break
            request = command["request"]
            logger = _setup_isolated_logger(
                request.config.log_dir,
                privacy_mode=request.config.privacy_mode,
            )
            if not _run_pipeline_request(connection, cancel_event, request, logger):
                break
    finally:
        try:
            clear_all_model_residency(logger)
            release_torch_memory(logger, reason="isolated_worker_exit")
        except Exception:
            logger.debug("Could not release isolated ML runtime cleanly", exc_info=True)
        with suppress(OSError):
            connection.close()


def _run_preload_request(
    connection: Connection,
    config: AppConfig,
    request_id: str,
    logger: logging.Logger,
) -> None:
    try:
        result = ASRRuntimeService(config, logger=logger).prepare()
        payload = result.to_dict()
        connection.send(
            {
                "type": "preload_result",
                "request_id": request_id,
                "owner_pid": os.getpid(),
                "runtime": payload["runtime"],
                "resource_admission": payload["resource_admission"],
                "model_manager": payload["model_manager"],
                "elapsed_seconds": payload["elapsed_seconds"],
            }
        )
    except RuntimePreparationError as exc:
        connection.send(
            {
                "type": "preload_error",
                "request_id": request_id,
                "error_code": exc.code,
                "message": str(exc),
            }
        )
    except BaseException as exc:
        connection.send(
            {
                "type": "preload_error",
                "request_id": request_id,
                "error_code": failure_code(exc),
                "message": public_failure_message(exc),
            }
        )


def _ignore_parent_console_interrupts() -> None:
    """Keep the parent process as the sole owner of console shutdown signals.

    On Windows, ``Ctrl+C`` is delivered to every process attached to the
    console, including children created with ``multiprocessing.spawn``.  The
    parent converts that signal into the worker's bounded shutdown protocol;
    the ML child must therefore ignore the raw console event and stop only via
    its cancellation event or control pipe.  Otherwise ``KeyboardInterrupt``
    races the parent and a recoverable shutdown is persisted as a failed job.
    """

    interrupt_signals = [signal.SIGINT]
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is not None:
        interrupt_signals.append(sigbreak)

    for interrupt_signal in interrupt_signals:
        try:
            signal.signal(interrupt_signal, signal.SIG_IGN)
        except (OSError, ValueError):
            # Some embedded runtimes restrict signal installation. The parent
            # still retains the bounded terminate/kill fallback in that case.
            continue


def _setup_isolated_logger(log_dir: Path, *, privacy_mode: bool) -> logging.Logger:
    """Move child logging to the current run without leaking file handles."""

    for logger_name in ("transcriber_pro", "transcriber_pro_privacy"):
        existing = logging.getLogger(logger_name)
        for handler in tuple(existing.handlers):
            existing.removeHandler(handler)
            with suppress(Exception):
                handler.close()
    return setup_logger(log_dir, privacy_mode=privacy_mode)


def _run_pipeline_request(
    connection: Connection,
    cancel_event: Any,
    request: ProcessExecutionRequest,
    logger: logging.Logger,
) -> bool:
    request.result_path.unlink(missing_ok=True)
    transcriber: LocalTranscriber | None = None
    try:
        transcriber = LocalTranscriber(
            request.config,
            logger,
            event_callback=lambda stage, message: _send_run_message(
                connection,
                request,
                {"type": "event", "stage": stage, "message": message},
            ),
            stage_callback=lambda stage_id, state: _send_run_message(
                connection,
                request,
                {"type": "stage_boundary", "stage_id": stage_id, "state": state},
            ),
            plan_callback=lambda plan: _send_critical_message(
                connection,
                request,
                "plan",
                execution_plan_to_dict(plan),
            ),
            execution_id=request.run_id,
            job_id=request.job_id,
            cancellation_check=cancel_event.is_set,
            recovery_source=request.recovery_source,
            recovery_callback=lambda report: _send_critical_message(
                connection,
                request,
                "recovery",
                asdict(report),
            ),
        )
        result, saved = transcriber.transcribe_file(request.input_path)
        payload = {
            "schema_version": _RESULT_SCHEMA_VERSION,
            "job_id": request.job_id,
            "run_id": request.run_id,
            "result": result.to_dict(),
            "exported_files": {str(kind): str(Path(path).resolve()) for kind, path in saved.items()},
        }
        write_json(request.result_path, payload)
        _send_run_message(
            connection,
            request,
            {
                "type": "result",
                "runtime": None if transcriber.runtime is None else transcriber.runtime.to_dict(),
                "model_manager": model_manager_snapshot().to_dict(),
            },
        )
        return True
    except BaseException as exc:
        classified = classify_asr_failure(exc)
        runtime = None if transcriber is None else transcriber.runtime
        formatted_traceback = traceback.format_exc()
        _send_run_message(
            connection,
            request,
            {
                "type": "error",
                "error_code": failure_code(exc),
                "message": public_failure_message(exc),
                "exception_type": type(exc).__name__,
                "resource_fallback_eligible": bool(
                    classified is not None and classified.resource_fallback_eligible
                ),
                "resource_code": (
                    None if classified is None else getattr(classified, "resource_code", None)
                ),
                "runtime": None if runtime is None else runtime.to_dict(),
                "traceback": formatted_traceback[-_MAX_REMOTE_TRACEBACK_CHARS:],
            },
        )
        return False
    finally:
        if transcriber is not None:
            transcriber.close()


def _send_run_message(
    connection: Connection,
    request: ProcessExecutionRequest,
    payload: dict[str, Any],
) -> None:
    connection.send(payload | {"job_id": request.job_id, "run_id": request.run_id})


def _send_critical_message(
    connection: Connection,
    request: ProcessExecutionRequest,
    message_type: str,
    payload: dict[str, Any],
) -> None:
    request_id = uuid.uuid4().hex
    _send_run_message(
        connection,
        request,
        {
            "type": message_type,
            "request_id": request_id,
            "payload": payload,
        },
    )
    acknowledgement = connection.recv()
    if (
        not isinstance(acknowledgement, dict)
        or acknowledgement.get("type") != "ack"
        or acknowledgement.get("request_id") != request_id
        or acknowledgement.get("ok") is not True
    ):
        raise RuntimeError(f"The control plane rejected the {message_type} callback.")


def _load_execution_output(
    request: ProcessExecutionRequest,
    *,
    runtime_payload: object,
    model_manager_payload: object,
    fallback_execution_time: float,
) -> TranscriptionExecutionOutput:
    if not request.result_path.is_file():
        raise RuntimeError("The isolated ML process did not publish its result descriptor.")
    payload = read_json(request.result_path)
    if payload.get("schema_version") != _RESULT_SCHEMA_VERSION:
        raise RuntimeError("Unsupported isolated-process result schema.")
    if payload.get("job_id") != request.job_id or payload.get("run_id") != request.run_id:
        raise RuntimeError("The isolated-process result belongs to another run.")

    result = payload.get("result")
    if not isinstance(result, dict):
        raise RuntimeError("The isolated-process result payload must be an object.")
    if not isinstance(result.get("segments"), list):
        raise RuntimeError("The isolated-process result has no segment list.")
    settings = result.get("settings")
    if not isinstance(settings, dict):
        raise RuntimeError("The isolated-process result has no settings object.")

    run_directory = request.result_path.parent.resolve(strict=True)
    exported_payload = payload.get("exported_files")
    if not isinstance(exported_payload, dict):
        raise RuntimeError("The isolated-process export map must be an object.")
    exported_files: dict[str, Path] = {}
    for raw_kind, raw_path in exported_payload.items():
        if not isinstance(raw_kind, str) or not isinstance(raw_path, str):
            raise RuntimeError("The isolated-process export map is invalid.")
        path = Path(raw_path).resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(run_directory):
            raise RuntimeError("The isolated process attempted to publish a file outside its run.")
        exported_files[raw_kind] = path

    telemetry = result.get("pipeline_telemetry")
    execution_time: float | None = fallback_execution_time
    chunks_processed: int | None = None
    if isinstance(telemetry, Mapping):
        processing_seconds = telemetry.get("processing_seconds")
        chunk_count = telemetry.get("chunk_count")
        if isinstance(processing_seconds, int | float):
            execution_time = float(processing_seconds)
        if isinstance(chunk_count, int) and not isinstance(chunk_count, bool):
            chunks_processed = chunk_count

    return TranscriptionExecutionOutput(
        result_payload=dict(result),
        exported_files=exported_files,
        profile_name=str(result.get("profile_name") or request.config.profile),
        detected_language=str(result.get("detected_language") or request.config.language),
        device=str(result.get("device") or request.config.device or "auto"),
        settings=dict(settings),
        execution_time=execution_time,
        chunks_processed=chunks_processed,
        runtime=_runtime_from_payload(runtime_payload),
        model_manager=(
            dict(model_manager_payload)
            if isinstance(model_manager_payload, Mapping)
            else None
        ),
    )


def _preload_result_from_message(
    message: Mapping[str, Any],
    *,
    process_id: int | None,
) -> ProcessPreloadResult:
    owner_pid = message.get("owner_pid")
    runtime = message.get("runtime")
    resource_admission = message.get("resource_admission")
    model_manager = message.get("model_manager")
    elapsed_seconds = message.get("elapsed_seconds")
    if (
        not isinstance(owner_pid, int)
        or isinstance(owner_pid, bool)
        or process_id is None
        or owner_pid != process_id
        or not isinstance(runtime, Mapping)
        or not isinstance(resource_admission, Mapping)
        or not isinstance(model_manager, Mapping)
        or not isinstance(elapsed_seconds, int | float)
        or isinstance(elapsed_seconds, bool)
    ):
        raise RuntimeError("The isolated ML process returned an invalid preload payload.")
    manager_owner_pid = model_manager.get("owner_pid")
    if manager_owner_pid is not None and manager_owner_pid != owner_pid:
        raise RuntimeError("The preloaded model is owned by an unexpected process.")
    return ProcessPreloadResult(
        owner_pid=owner_pid,
        runtime=dict(runtime),
        resource_admission=dict(resource_admission),
        model_manager=dict(model_manager),
        elapsed_seconds=max(0.0, float(elapsed_seconds)),
    )


def _runtime_from_payload(payload: object) -> RuntimeSettings | None:
    if not isinstance(payload, Mapping):
        return None
    allowed = RuntimeSettings.__dataclass_fields__
    normalized = {str(key): value for key, value in payload.items() if key in allowed}
    try:
        return RuntimeSettings(**normalized)
    except (TypeError, ValueError):
        return None


__all__ = [
    "ExecutionAbortReason",
    "ProcessExecutionAborted",
    "ProcessExecutionRequest",
    "ProcessPreloadError",
    "ProcessPreloadResult",
    "ProcessTerminationError",
    "ProcessTranscriptionExecutor",
    "RemotePipelineError",
    "TranscriptionExecutionOutput",
    "process_result_path",
]
