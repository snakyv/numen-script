from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from app.api.schemas.jobs import StrictResponseModel


class RuntimeCheckResponse(StrictResponseModel):
    """One public, filesystem-safe production runtime capability check."""

    name: str
    status: Literal["passed", "warning", "failed", "deferred", "disabled"]
    code: str
    message: str
    kind: Literal["dependency", "configuration", "capability"]
    details: dict[str, Any] = Field(default_factory=dict)


class ModelManagerResponse(StrictResponseModel):
    """Process-local model cache telemetry without private source paths."""

    state: Literal["empty", "loading", "ready", "degraded", "failed"]
    active_model: dict[str, str | int | bool | None] | None = None
    cached_models: list[dict[str, str | int | bool | None]] = Field(default_factory=list)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    successful_loads: int = Field(default=0, ge=0)
    failed_loads: int = Field(default=0, ge=0)
    last_source_resolution_seconds: float | None = Field(default=None, ge=0.0)
    last_load_seconds: float | None = Field(default=None, ge=0.0)
    last_ready_at: str | None = None
    last_error_code: str | None = None
    last_error_message: str | None = None
    owner_pid: int | None = Field(default=None, ge=1)
    resident_estimated_mb: int = Field(default=0, ge=0)
    free_vram_mb: int | None = Field(default=None, ge=0)
    evictions: int = Field(default=0, ge=0)
    admission_failures: int = Field(default=0, ge=0)


class ModelPreloadResponse(StrictResponseModel):
    """Observable state of the optional background server warmup."""

    configured: bool
    active: bool
    completed: bool
    timeout_seconds: float = Field(default=600.0, ge=1.0, le=7200.0)
    elapsed_seconds: float | None = Field(default=None, ge=0.0)
    timed_out: bool = False
    last_error_code: str | None = None
    last_error_message: str | None = None


class RuntimeHealthResponse(StrictResponseModel):
    """Stable public contract returned by ``GET /api/runtime``."""

    status: Literal[
        "checking",
        "available",
        "unavailable",
        "disabled",
        "preparing",
        "stopping",
    ]
    ready: bool
    enabled: bool
    strict: bool
    checked_at: str | None = None
    exit_code: int = Field(ge=0, le=3)
    checks: list[RuntimeCheckResponse] = Field(default_factory=list)
    hardware: dict[str, Any] = Field(default_factory=dict)
    effective_runtime: dict[str, Any] | None = None
    model_source: dict[str, Any] | None = None
    model: ModelManagerResponse
    preload: ModelPreloadResponse


__all__ = [
    "ModelManagerResponse",
    "ModelPreloadResponse",
    "RuntimeCheckResponse",
    "RuntimeHealthResponse",
]
