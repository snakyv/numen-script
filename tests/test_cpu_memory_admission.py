from __future__ import annotations

import pytest

from app.asr.failures import classify_asr_failure, failure_code
from app.core.resource_contract import ResourceUnavailableError
from app.ml.residency import ModelAdmissionError, ModelResidencyManager, ModelSpec


def spec(identity: str, estimate: int = 1000) -> ModelSpec:
    return ModelSpec(
        backend="test", identity=identity, device="cpu", estimated_mb=estimate,
        public_identity={"model": identity},
    )


@pytest.mark.parametrize("available", [None, 1499])
def test_cpu_denial_never_calls_loader(available: int | None) -> None:
    manager = ModelResidencyManager(
        cpu_reserve_mb=500, host_memory_probe=lambda: available,
    )
    loaded: list[bool] = []
    with pytest.raises(ModelAdmissionError):
        manager.acquire(spec("a"), loader=lambda: loaded.append(True))
    assert not loaded
    assert manager.snapshot().admission_failures == 1


def test_cpu_unknown_estimate_fails_closed() -> None:
    manager = ModelResidencyManager(cpu_reserve_mb=0, host_memory_probe=lambda: 10000)
    with pytest.raises(ModelAdmissionError, match="estimate"):
        manager.acquire(spec("unknown", 0), loader=object)


def test_idle_cpu_eviction_reprobes_available_ram() -> None:
    available = [2000]
    disposed: list[object] = []
    manager = ModelResidencyManager(
        max_cpu_items=3, cpu_reserve_mb=500,
        host_memory_probe=lambda: available[0],
    )

    def dispose(value: object) -> None:
        disposed.append(value)
        available[0] += 1000

    first = manager.acquire(spec("a"), loader=object, disposer=dispose)
    first.release()
    available[0] = 500
    second = manager.acquire(spec("b"), loader=object)
    assert len(disposed) == 1
    assert available[0] == 1500
    assert manager.snapshot().evictions == 1
    second.release()


def test_active_cpu_lease_is_not_evicted_for_ram() -> None:
    available = [2000]
    manager = ModelResidencyManager(
        max_cpu_items=3, cpu_reserve_mb=500, host_memory_probe=lambda: available[0],
    )
    first = manager.acquire(spec("a"), loader=object)
    available[0] = 100
    with pytest.raises(ModelAdmissionError):
        manager.acquire(spec("b"), loader=object)
    assert manager.snapshot().evictions == 0
    first.release()


def test_warm_model_does_not_require_a_second_cold_load_budget() -> None:
    available = [2000]
    manager = ModelResidencyManager(
        cpu_reserve_mb=500, host_memory_probe=lambda: available[0],
    )
    first = manager.acquire(spec("a"), loader=object)
    first.release()
    available[0] = 50
    second = manager.acquire(spec("a"), loader=object)
    assert second.cache_hit
    assert manager.snapshot().successful_loads == 1
    second.release()


def test_resource_contract_denial_overrides_wrapped_cuda_fallback() -> None:
    inner = RuntimeError("CUDA out of memory")
    denied = ResourceUnavailableError("Insufficient RAM")
    denied.__cause__ = inner
    wrapper = RuntimeError("stage failed")
    wrapper.__cause__ = denied
    classified = classify_asr_failure(wrapper)
    assert classified is not None
    assert not classified.resource_fallback_eligible
    assert failure_code(wrapper) == "resource_unavailable"