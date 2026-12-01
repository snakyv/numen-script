from __future__ import annotations

import atexit
import gc
import hashlib
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

WHISPERX_ALIGNMENT_ESTIMATED_MB = 1_536
PYANNOTE_DIARIZATION_ESTIMATED_MB = 2_304

_T = TypeVar("_T")
_MemoryProbe = Callable[[str], int | None]
_Disposer = Callable[[Any], None]


class ModelAdmissionError(RuntimeError):
    """A model cannot be admitted without violating the residency budget."""


class GpuSlotUnavailableError(ModelAdmissionError):
    """Another ML process owns the selected physical GPU slot."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Safe identity and conservative memory estimate for one resident model."""

    backend: str
    identity: Hashable
    device: str
    estimated_mb: int
    public_identity: Mapping[str, str | int | bool | None]

    @property
    def key(self) -> tuple[str, Hashable, str]:
        return self.backend, self.identity, _normalize_device(self.device)

    @property
    def uses_cuda(self) -> bool:
        return _normalize_device(self.device).startswith("cuda")


@dataclass(slots=True)
class _ResidentEntry:
    spec: ModelSpec
    value: Any
    disposer: _Disposer
    observed_mb: int
    users: int = 0
    last_used: float = 0.0


@dataclass(frozen=True, slots=True)
class ResidentModelSnapshot:
    backend: str
    device: str
    estimated_mb: int
    users: int
    public_identity: dict[str, str | int | bool | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "device": self.device,
            "estimated_mb": self.estimated_mb,
            "users": self.users,
            "identity": dict(self.public_identity),
        }


@dataclass(frozen=True, slots=True)
class ResidencySnapshot:
    owner_pid: int | None
    resident_models: tuple[ResidentModelSnapshot, ...]
    resident_estimated_mb: int
    cuda_resident_estimated_mb: int
    free_vram_mb: int | None
    cache_hits: int
    cache_misses: int
    successful_loads: int
    failed_loads: int
    evictions: int
    admission_failures: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner_pid": self.owner_pid,
            "resident_models": [item.to_dict() for item in self.resident_models],
            "resident_estimated_mb": self.resident_estimated_mb,
            "cuda_resident_estimated_mb": self.cuda_resident_estimated_mb,
            "free_vram_mb": self.free_vram_mb,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "successful_loads": self.successful_loads,
            "failed_loads": self.failed_loads,
            "evictions": self.evictions,
            "admission_failures": self.admission_failures,
        }


class CudaProcessGuard:
    """Cross-process exclusive lock held for the lifetime of CUDA residency.

    The lock file is never deleted while workers may be running: deleting an
    advisory-lock inode would let two processes acquire different inodes for the
    same GPU. Only a small PID marker is stored and no host or model details are
    exposed.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        timeout_seconds: float = 600.0,
        poll_interval_seconds: float = 0.1,
        lock_directory: Path | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.timeout_seconds = max(0.1, float(timeout_seconds))
        self.poll_interval_seconds = max(0.01, float(poll_interval_seconds))
        self.lock_directory = lock_directory or (Path(tempfile.gettempdir()) / "numen-script-gpu-locks")
        self._lock = threading.RLock()
        self._handle: Any | None = None
        self._device: str | None = None
        atexit.register(self.release)

    @property
    def owner_pid(self) -> int | None:
        with self._lock:
            return os.getpid() if self._handle is not None else None

    def configure(self, *, enabled: bool, timeout_seconds: float) -> None:
        with self._lock:
            if self._handle is not None and not enabled:
                raise RuntimeError("Cannot disable the GPU slot lock while CUDA models are resident.")
            self.enabled = bool(enabled)
            self.timeout_seconds = max(0.1, float(timeout_seconds))

    def acquire(self, device: str) -> None:
        normalized = _normalize_device(device)
        if not normalized.startswith("cuda") or not self.enabled:
            return

        with self._lock:
            if self._handle is not None:
                if self._device != normalized:
                    raise ModelAdmissionError(
                        "One ML process cannot own multiple CUDA slots through one runtime."
                    )
                return

            self.lock_directory.mkdir(parents=True, exist_ok=True)
            path = self.lock_directory / f"gpu-{_gpu_lock_identity(normalized)}.lock"
            handle = path.open("a+b")
            deadline = time.monotonic() + self.timeout_seconds
            try:
                while True:
                    try:
                        _try_lock_file(handle)
                        break
                    except (BlockingIOError, OSError) as exc:
                        if not _is_lock_contention(exc):
                            raise
                        if time.monotonic() >= deadline:
                            raise GpuSlotUnavailableError(
                                "The configured GPU is already owned by another ML worker process."
                            ) from exc
                        time.sleep(self.poll_interval_seconds)

                # Keep byte zero intact because msvcrt locks that exact byte on
                # Windows. Diagnostic metadata starts after the locked region.
                handle.seek(0)
                if not handle.read(1):
                    handle.seek(0)
                    handle.write(b"0")
                handle.seek(1)
                handle.write(str(os.getpid()).encode("ascii"))
                handle.truncate()
                handle.flush()
                self._handle = handle
                self._device = normalized
            except BaseException:
                handle.close()
                raise

    def release(self) -> None:
        with self._lock:
            handle = self._handle
            self._handle = None
            self._device = None
        if handle is None:
            return
        with suppress(Exception):
            _unlock_file(handle)
        with suppress(Exception):
            handle.close()


class ModelLease(Generic[_T]):
    """A bounded reference proving that a model is in active use."""

    __slots__ = (
        "_manager",
        "_key",
        "_value",
        "_released",
        "cache_hit",
        "load_seconds",
    )

    def __init__(
        self,
        manager: ModelResidencyManager,
        key: tuple[str, Hashable, str],
        value: _T,
        *,
        cache_hit: bool,
        load_seconds: float | None,
    ) -> None:
        self._manager = manager
        self._key = key
        self._value: _T | None = value
        self._released = False
        self.cache_hit = cache_hit
        self.load_seconds = load_seconds

    @property
    def value(self) -> _T:
        if self._released or self._value is None:
            raise RuntimeError("The model lease has already been released.")
        return self._value

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._value = None
        self._manager._release(self._key)

    def __enter__(self) -> _T:
        return self.value

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.release()

    def __del__(self) -> None:
        with suppress(Exception):
            self.release()


class ModelResidencyManager:
    """The only owner of heavyweight models inside one ML process.

    Model construction is serialized. An idle LRU entry is disposed *before*
    another CUDA allocation, and active entries are protected by leases. The
    independent snapshot lock keeps health probes non-blocking while a loader is
    downloading or constructing native weights.
    """

    def __init__(
        self,
        *,
        max_cpu_items: int = 2,
        max_cuda_items: int = 1,
        reserve_mb: int = 512,
        memory_probe: _MemoryProbe | None = None,
        cpu_reserve_mb: int | None = None,
        host_memory_probe: Callable[[], int | None] | None = None,
        cuda_guard: CudaProcessGuard | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.max_cpu_items = max(1, int(max_cpu_items))
        self.max_cuda_items = max(1, int(max_cuda_items))
        self.reserve_mb = max(0, int(reserve_mb))
        self.cpu_reserve_mb = cpu_reserve_mb
        self.logger = logger or logging.getLogger(__name__)
        self._memory_probe = memory_probe or _free_cuda_memory_mb
        self._host_memory_probe = host_memory_probe or _free_host_memory_mb
        self._cuda_guard = cuda_guard
        self._lock = threading.RLock()
        self._snapshot_lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, Hashable, str], _ResidentEntry] = OrderedDict()
        self._snapshot = ResidencySnapshot(
            owner_pid=None,
            resident_models=(),
            resident_estimated_mb=0,
            cuda_resident_estimated_mb=0,
            free_vram_mb=None,
            cache_hits=0,
            cache_misses=0,
            successful_loads=0,
            failed_loads=0,
            evictions=0,
            admission_failures=0,
        )

    def configure(
        self,
        *,
        max_cpu_items: int,
        max_cuda_items: int = 1,
        reserve_mb: int,
        cpu_reserve_mb: int | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        with self._lock:
            self.max_cpu_items = max(1, int(max_cpu_items))
            self.max_cuda_items = max(1, int(max_cuda_items))
            self.reserve_mb = max(0, int(reserve_mb))
            self.cpu_reserve_mb = cpu_reserve_mb
            if logger is not None:
                self.logger = logger
            self._enforce_capacity_locked()
            self._publish_snapshot_locked()

    def acquire(
        self,
        spec: ModelSpec,
        *,
        loader: Callable[[], _T],
        disposer: Callable[[_T], None] | None = None,
        on_load_start: Callable[[], None] | None = None,
    ) -> ModelLease[_T]:
        key = spec.key
        dispose: _Disposer = disposer or _discard_model

        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.users += 1
                entry.last_used = time.monotonic()
                self._entries.move_to_end(key)
                self._bump_snapshot_locked(cache_hits=1)
                return ModelLease(
                    self,
                    key,
                    entry.value,
                    cache_hit=True,
                    load_seconds=None,
                )

            self._bump_snapshot_locked(cache_misses=1)
            if on_load_start is not None:
                on_load_start()

            try:
                self._admit_locked(spec)
            except BaseException:
                self._bump_snapshot_locked(admission_failures=1)
                raise

            free_before = self._probe_free_mb(spec.device) if spec.uses_cuda else None
            started = time.perf_counter()
            try:
                value = loader()
            except BaseException:
                self._bump_snapshot_locked(failed_loads=1)
                _cleanup_native_memory(self.logger, reason=f"failed {spec.backend} load")
                self._release_cuda_guard_if_idle_locked()
                raise

            load_seconds = max(0.0, time.perf_counter() - started)
            free_after = self._probe_free_mb(spec.device) if spec.uses_cuda else None
            observed_mb = max(0, int(spec.estimated_mb))
            if free_before is not None and free_after is not None:
                observed_mb = max(observed_mb, free_before - free_after)

            entry = _ResidentEntry(
                spec=spec,
                value=value,
                disposer=dispose,
                observed_mb=observed_mb,
                users=1,
                last_used=time.monotonic(),
            )
            self._entries[key] = entry
            self._entries.move_to_end(key)
            self._bump_snapshot_locked(successful_loads=1, free_vram_mb=free_after)
            return ModelLease(
                self,
                key,
                value,
                cache_hit=False,
                load_seconds=load_seconds,
            )

    def preload(
        self,
        spec: ModelSpec,
        *,
        loader: Callable[[], _T],
        disposer: Callable[[_T], None] | None = None,
        on_load_start: Callable[[], None] | None = None,
    ) -> ModelLease[_T]:
        """Load and return a lease; callers release it after observing success."""

        return self.acquire(
            spec,
            loader=loader,
            disposer=disposer,
            on_load_start=on_load_start,
        )

    def contains(self, spec: ModelSpec) -> bool:
        with self._snapshot_lock:
            return any(
                item.backend == spec.backend
                and item.device == _normalize_device(spec.device)
                and item.public_identity == dict(spec.public_identity)
                for item in self._snapshot.resident_models
            )

    def specs(self, *, backend: str | None = None) -> tuple[ModelSpec, ...]:
        with self._lock:
            return tuple(
                entry.spec
                for entry in self._entries.values()
                if backend is None or entry.spec.backend == backend
            )

    def clear(
        self,
        *,
        backend: str | None = None,
        cuda_only: bool = False,
    ) -> int:
        with self._lock:
            keys = [
                key
                for key, entry in self._entries.items()
                if (backend is None or entry.spec.backend == backend)
                and (not cuda_only or entry.spec.uses_cuda)
                and entry.users == 0
            ]
            for key in keys:
                self._evict_locked(key, reason="model_residency_clear")
            self._release_cuda_guard_if_idle_locked()
            self._publish_snapshot_locked()
            return len(keys)

    def snapshot(self) -> ResidencySnapshot:
        with self._snapshot_lock:
            current = self._snapshot
            return ResidencySnapshot(
                owner_pid=current.owner_pid,
                resident_models=tuple(
                    ResidentModelSnapshot(
                        backend=item.backend,
                        device=item.device,
                        estimated_mb=item.estimated_mb,
                        users=item.users,
                        public_identity=dict(item.public_identity),
                    )
                    for item in current.resident_models
                ),
                resident_estimated_mb=current.resident_estimated_mb,
                cuda_resident_estimated_mb=current.cuda_resident_estimated_mb,
                free_vram_mb=current.free_vram_mb,
                cache_hits=current.cache_hits,
                cache_misses=current.cache_misses,
                successful_loads=current.successful_loads,
                failed_loads=current.failed_loads,
                evictions=current.evictions,
                admission_failures=current.admission_failures,
            )

    def _release(self, key: tuple[str, Hashable, str]) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            if entry.users <= 0:
                raise RuntimeError("Model residency reference count became negative.")
            entry.users -= 1
            entry.last_used = time.monotonic()
            self._entries.move_to_end(key)
            self._publish_snapshot_locked()

    def _admit_locked(self, spec: ModelSpec) -> None:
        if not spec.uses_cuda:
            while self._resident_count_locked(cuda=False) >= self.max_cpu_items:
                if not self._evict_oldest_idle_locked(cuda=False, reason="cpu_cache_capacity"):
                    raise ModelAdmissionError(
                        "All CPU model slots are active; another model cannot be loaded safely."
                    )
            if self.cpu_reserve_mb is not None:
                if spec.estimated_mb <= 0:
                    raise ModelAdmissionError("CPU model memory estimate is unknown.")
                required_mb = spec.estimated_mb + max(0, self.cpu_reserve_mb)
                while True:
                    try:
                        free_mb = self._host_memory_probe()
                    except Exception:
                        free_mb = None
                    if (
                        isinstance(free_mb, bool)
                        or not isinstance(free_mb, int)
                        or free_mb < 0
                    ):
                        raise ModelAdmissionError("Available host RAM could not be measured.")
                    if free_mb >= required_mb:
                        break
                    if not self._evict_oldest_idle_locked(cuda=False, reason="cpu_ram_budget"):
                        raise ModelAdmissionError(
                            f"Cannot load CPU model: required={required_mb} MB, "
                            f"available={free_mb} MB. Choose an explicitly smaller runtime."
                        )
            return

        if self._cuda_guard is not None:
            self._cuda_guard.acquire(spec.device)

        while self._resident_count_locked(cuda=True) >= self.max_cuda_items:
            if not self._evict_oldest_idle_locked(cuda=True, reason="cuda_cache_capacity"):
                raise ModelAdmissionError(
                    "All CUDA model slots are active; release the current stage lease first."
                )

        required_mb = max(0, int(spec.estimated_mb)) + self.reserve_mb
        free_mb = self._probe_free_mb(spec.device)
        while free_mb is not None and free_mb < required_mb:
            if not self._evict_oldest_idle_locked(cuda=True, reason="cuda_vram_budget"):
                self._release_cuda_guard_if_idle_locked()
                raise ModelAdmissionError(
                    f"Cannot reserve {spec.estimated_mb} MB with {self.reserve_mb} MB headroom."
                )
            free_mb = self._probe_free_mb(spec.device)

    def _enforce_capacity_locked(self) -> None:
        while self._resident_count_locked(cuda=True) > self.max_cuda_items:
            if not self._evict_oldest_idle_locked(cuda=True, reason="cuda_cache_reconfigured"):
                break
        while self._resident_count_locked(cuda=False) > self.max_cpu_items:
            if not self._evict_oldest_idle_locked(cuda=False, reason="cpu_cache_reconfigured"):
                break
        self._release_cuda_guard_if_idle_locked()

    def _resident_count_locked(self, *, cuda: bool) -> int:
        return sum(entry.spec.uses_cuda is cuda for entry in self._entries.values())

    def _evict_oldest_idle_locked(self, *, cuda: bool, reason: str) -> bool:
        for key, entry in tuple(self._entries.items()):
            if entry.spec.uses_cuda is cuda and entry.users == 0:
                self._evict_locked(key, reason=reason)
                return True
        return False

    def _evict_locked(self, key: tuple[str, Hashable, str], *, reason: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        if entry.users > 0:
            self._entries[key] = entry
            raise ModelAdmissionError("An active model lease cannot be evicted.")

        value = entry.value
        entry.value = None
        self.logger.info(
            "Evicting resident ML model: backend=%s device=%s reason=%s",
            entry.spec.backend,
            entry.spec.device,
            reason,
        )
        try:
            entry.disposer(value)
        finally:
            del value
            _cleanup_native_memory(
                self.logger,
                reason=f"evict {entry.spec.backend}: {reason}",
            )
            free_after = (
                self._probe_free_mb(entry.spec.device)
                if entry.spec.uses_cuda
                else None
            )
            self._bump_snapshot_locked(
                evictions=1,
                free_vram_mb=free_after,
            )

    def _probe_free_mb(self, device: str) -> int | None:
        try:
            value = self._memory_probe(device)
        except Exception:
            self.logger.debug("CUDA free-memory probe failed", exc_info=True)
            return None
        return None if value is None else max(0, int(value))

    def _release_cuda_guard_if_idle_locked(self) -> None:
        if self._cuda_guard is None:
            return
        if any(entry.spec.uses_cuda for entry in self._entries.values()):
            return
        self._cuda_guard.release()

    def _bump_snapshot_locked(
        self,
        *,
        cache_hits: int = 0,
        cache_misses: int = 0,
        successful_loads: int = 0,
        failed_loads: int = 0,
        evictions: int = 0,
        admission_failures: int = 0,
        free_vram_mb: int | None = None,
    ) -> None:
        with self._snapshot_lock:
            current = self._snapshot
            self._snapshot = ResidencySnapshot(
                owner_pid=current.owner_pid,
                resident_models=current.resident_models,
                resident_estimated_mb=current.resident_estimated_mb,
                cuda_resident_estimated_mb=current.cuda_resident_estimated_mb,
                free_vram_mb=(current.free_vram_mb if free_vram_mb is None else free_vram_mb),
                cache_hits=current.cache_hits + cache_hits,
                cache_misses=current.cache_misses + cache_misses,
                successful_loads=current.successful_loads + successful_loads,
                failed_loads=current.failed_loads + failed_loads,
                evictions=current.evictions + evictions,
                admission_failures=current.admission_failures + admission_failures,
            )
        self._publish_snapshot_locked()

    def _publish_snapshot_locked(self) -> None:
        models = tuple(
            ResidentModelSnapshot(
                backend=entry.spec.backend,
                device=_normalize_device(entry.spec.device),
                estimated_mb=entry.observed_mb,
                users=entry.users,
                public_identity=dict(entry.spec.public_identity),
            )
            for entry in self._entries.values()
        )
        resident_mb = sum(item.estimated_mb for item in models)
        cuda_mb = sum(item.estimated_mb for item in models if item.device.startswith("cuda"))
        with self._snapshot_lock:
            current = self._snapshot
            self._snapshot = ResidencySnapshot(
                owner_pid=os.getpid() if models else None,
                resident_models=models,
                resident_estimated_mb=resident_mb,
                cuda_resident_estimated_mb=cuda_mb,
                free_vram_mb=current.free_vram_mb,
                cache_hits=current.cache_hits,
                cache_misses=current.cache_misses,
                successful_loads=current.successful_loads,
                failed_loads=current.failed_loads,
                evictions=current.evictions,
                admission_failures=current.admission_failures,
            )


def configure_global_model_residency(
    *,
    max_cpu_items: int,
    reserve_mb: int,
    gpu_lock_enabled: bool,
    gpu_lock_timeout_seconds: float,
    cpu_reserve_mb: int | None = None,
    logger: logging.Logger | None = None,
) -> ModelResidencyManager:
    _GLOBAL_CUDA_GUARD.configure(
        enabled=gpu_lock_enabled,
        timeout_seconds=gpu_lock_timeout_seconds,
    )
    _GLOBAL_RESIDENCY.configure(
        max_cpu_items=max_cpu_items,
        max_cuda_items=1,
        reserve_mb=reserve_mb,
        cpu_reserve_mb=cpu_reserve_mb,
        logger=logger,
    )
    return _GLOBAL_RESIDENCY


def _free_host_memory_mb() -> int | None:
    from app.core.memory_capacity import probe_memory_capacity

    available = probe_memory_capacity().available_bytes
    return None if available is None else available // (1024 * 1024)


def get_global_model_residency() -> ModelResidencyManager:
    return _GLOBAL_RESIDENCY


def _normalize_device(device: str) -> str:
    normalized = str(device or "cpu").strip().lower()
    return "cuda:0" if normalized == "cuda" else normalized


def _gpu_lock_identity(device: str) -> str:
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    ordinal_text = device.split(":", 1)[1] if ":" in device else "0"
    try:
        ordinal = max(0, int(ordinal_text))
    except ValueError:
        ordinal = 0
    visible_devices = [item.strip() for item in visible.split(",") if item.strip()]
    physical_device = visible_devices[ordinal] if ordinal < len(visible_devices) else f"default:{ordinal}"
    material = physical_device.encode("utf-8", errors="ignore")
    return hashlib.sha256(material).hexdigest()[:16]


def _try_lock_file(handle: Any) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        if not handle.read(1):
            handle.seek(0)
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(handle: Any) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _is_lock_contention(exc: OSError) -> bool:
    if isinstance(exc, BlockingIOError):
        return True
    return exc.errno in {11, 13, 33, 35, 36}


def _free_cuda_memory_mb(device: str) -> int | None:
    try:
        import torch  # type: ignore
    except Exception:
        return None
    if not torch.cuda.is_available():
        return None
    normalized = _normalize_device(device)
    index = int(normalized.split(":", 1)[1]) if ":" in normalized else 0
    with torch.cuda.device(index):
        torch.cuda.synchronize()
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
    return int(free_bytes // (1024 * 1024))


def _discard_model(_value: Any) -> None:
    return


def _cleanup_native_memory(logger: logging.Logger | None, *, reason: str) -> None:
    with suppress(Exception):
        gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            with suppress(Exception):
                torch.cuda.ipc_collect()
    except Exception as exc:
        if logger is not None:
            logger.debug("Native memory cleanup skipped (%s): %s", reason, exc)


_GLOBAL_CUDA_GUARD = CudaProcessGuard()
_GLOBAL_RESIDENCY = ModelResidencyManager(cuda_guard=_GLOBAL_CUDA_GUARD)
