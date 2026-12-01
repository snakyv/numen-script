from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from app.core.config import AppConfig
from app.core.models import AudioQualityReport, HardwareResources
from app.planning import ExecutionPlanner, execution_plan_from_dict, execution_plan_to_dict
from app.planning.hashing import hash_mapping
from app.planning.serialization import ExecutionPlanIntegrityError


def resolve_plan(tmp_path: Path, *, mode: str = "shadow"):
    source = tmp_path / "source.wav"
    source.write_bytes(b"planning-source")
    config = replace(
        AppConfig.from_env(),
        profile="draft",
        device="cpu",
        execution_resource_mode=mode,
    )
    return ExecutionPlanner().resolve(
        input_path=source,
        config=config,
        audio_quality=AudioQualityReport(duration_seconds=10.0),
        hardware_resources=HardwareResources(
            cuda_available=False,
            cuda_device_count=0,
            cpu_count=4,
            available_ram_bytes=8 * 1024**3,
            supported_compute_types={"cpu": ["int8"]},
        ),
        initial_prompt=None,
    ).plan


def test_plan_contains_versioned_contract_and_roundtrips(tmp_path: Path) -> None:
    plan = resolve_plan(tmp_path)
    assert plan.plan_version == "7"
    assert plan.resource_contract is not None
    assert plan.resource_contract.mode == "shadow"
    assert execution_plan_from_dict(execution_plan_to_dict(plan)) == plan


def test_contract_policy_changes_plan_identity(tmp_path: Path) -> None:
    shadow = resolve_plan(tmp_path, mode="shadow")
    enforced = resolve_plan(tmp_path, mode="enforce")
    assert shadow.plan_hash != enforced.plan_hash
    assert shadow.model == enforced.model
    assert shadow.segmentation == enforced.segmentation


def test_resource_contract_tampering_is_rejected(tmp_path: Path) -> None:
    payload = execution_plan_to_dict(resolve_plan(tmp_path))
    payload["resource_contract"]["reserve_ram_bytes"] += 1
    with pytest.raises(ExecutionPlanIntegrityError):
        execution_plan_from_dict(payload)


def test_unknown_contract_version_is_rejected(tmp_path: Path) -> None:
    payload = execution_plan_to_dict(resolve_plan(tmp_path))
    payload["resource_contract"]["version"] = "future-unknown"
    with pytest.raises(ExecutionPlanIntegrityError):
        execution_plan_from_dict(payload)


def test_new_plan_cannot_omit_resource_contract(tmp_path: Path) -> None:
    payload = execution_plan_to_dict(resolve_plan(tmp_path))
    payload.pop("resource_contract")
    with pytest.raises(ExecutionPlanIntegrityError):
        execution_plan_from_dict(payload, verify_hash=False)


def test_legacy_v6_hash_projection_is_preserved(tmp_path: Path) -> None:
    legacy = replace(
        resolve_plan(tmp_path),
        plan_version="6",
        planner_version="execution-planner-v6",
        resource_contract=None,
        plan_hash="",
    )
    legacy = legacy.with_hash(hash_mapping(legacy.without_hash()))
    payload = execution_plan_to_dict(legacy)
    assert "resource_contract" not in payload
    assert execution_plan_from_dict(payload) == legacy
    assert execution_plan_to_dict(execution_plan_from_dict(payload)) == payload


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("execution_resource_mode", "optimistic"),
        ("execution_ram_reserve_mb", -1),
        ("execution_disk_reserve_mb", True),
        ("execution_audio_max_slice_seconds", float("nan")),
        ("execution_stage_deadline_seconds", float("inf")),
        ("execution_stage_deadline_seconds", True),
    ],
)
def test_invalid_resource_config_fails_early(name: str, value: object) -> None:
    config = replace(AppConfig.from_env(), **{name: value})
    with pytest.raises(ValueError):
        config.validate()


def test_environment_reads_resource_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXECUTION_RESOURCE_MODE", "enforce")
    monkeypatch.setenv("EXECUTION_RAM_RESERVE_MB", "1024")
    config = AppConfig.from_env()
    assert config.execution_resource_mode == "enforce"
    assert config.execution_ram_reserve_mb == 1024