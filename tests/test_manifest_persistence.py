from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import AppConfig
from app.evaluation.benchmark_runner import BenchmarkCase, BenchmarkRunner
from app.storage import manifest as manifest_module
from app.storage.manifest import read_json, write_json
from app.ui.cli import _benchmark_exit_code


def _staging_files(path: Path) -> list[Path]:
    return list(path.parent.glob(".atomic-json-*.tmp"))


def test_atomic_json_write_retries_transient_replace_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "manifest.json"
    write_json(path, {"generation": 1})
    real_replace = os.replace
    attempts = 0
    observed_published_payloads: list[dict[str, int]] = []

    def temporarily_locked(source: Path, destination: Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            observed_published_payloads.append(read_json(path))
            raise PermissionError(13, "simulated Windows sharing violation", str(destination))
        real_replace(source, destination)

    monkeypatch.setattr(manifest_module.os, "replace", temporarily_locked)
    monkeypatch.setattr(manifest_module.time, "sleep", lambda _seconds: None)

    write_json(path, {"generation": 2})

    assert attempts == 4
    assert observed_published_payloads == [{"generation": 1}] * 3
    assert read_json(path) == {"generation": 2}
    assert _staging_files(path) == []


def test_atomic_json_write_preserves_target_after_persistent_replace_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "manifest.json"
    write_json(path, {"status": "stable"})
    attempts = 0

    def persistently_locked(_source: Path, destination: Path) -> None:
        nonlocal attempts
        attempts += 1
        raise PermissionError(13, "simulated persistent lock", str(destination))

    monkeypatch.setattr(manifest_module.os, "replace", persistently_locked)
    monkeypatch.setattr(manifest_module.time, "sleep", lambda _seconds: None)

    with pytest.raises(PermissionError, match="persistent lock"):
        write_json(path, {"status": "must-not-publish"})

    assert attempts == len(manifest_module._REPLACE_RETRY_DELAYS_SECONDS) + 1
    assert read_json(path) == {"status": "stable"}
    assert _staging_files(path) == []


def test_atomic_json_write_serializes_same_path_threads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "manifest.json"
    real_replace = os.replace
    real_sleep = time.sleep
    counter_lock = threading.Lock()
    active = 0
    max_active = 0

    def observed_replace(source: Path, destination: Path) -> None:
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            real_sleep(0.002)
            real_replace(source, destination)
        finally:
            with counter_lock:
                active -= 1

    monkeypatch.setattr(manifest_module.os, "replace", observed_replace)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda generation: write_json(path, {"generation": generation}), range(24)))

    assert max_active == 1
    assert read_json(path)["generation"] in range(24)
    assert _staging_files(path) == []


def test_benchmark_cases_use_isolated_output_and_temp_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configs: list[AppConfig] = []

    class FakeTranscriber:
        def __init__(self, config: AppConfig, _logger: logging.Logger) -> None:
            self.config = config
            configs.append(config)

        def transcribe_file(self, _input_path: Path):
            artifact = self.config.output_dir / "transcript.txt"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text(str(self.config.cpu_adaptive_fast_path), encoding="utf-8")
            result = SimpleNamespace(
                full_text=lambda **_kwargs: "hello",
                settings={
                    "pipeline_metrics": {"asr_inference_seconds_total": 1.0},
                    "quality_summary": {"score": 100, "hallucination_ratio": 0.0},
                    "retry_report": {},
                },
                total_duration=2.0,
                profile_name="balanced",
                model_size="medium",
                device="cpu",
                compute_type="int8",
                segments=[],
            )
            return result, {"txt": artifact}

    monkeypatch.setattr("app.evaluation.benchmark_runner.LocalTranscriber", FakeTranscriber)
    base = replace(
        AppConfig.from_env(),
        output_dir=tmp_path / "output",
        temp_dir=tmp_path / "temp",
    )
    cases = [
        BenchmarkCase(
            name=f"balanced__cpu_fast_{int(enabled)}",
            profile="balanced",
            smart_audio_prep=True,
            confidence_retry=True,
            cpu_adaptive_fast_path=enabled,
            model_size="medium",
        )
        for enabled in (False, True)
    ]

    report = BenchmarkRunner(base, logging.getLogger("test.benchmark-isolation")).run_cases(
        tmp_path / "input.wav",
        cases,
    )

    assert len(configs) == 2
    assert configs[0].output_dir != configs[1].output_dir
    assert configs[0].temp_dir != configs[1].temp_dir
    assert all(config.output_dir.is_relative_to(base.output_dir / "benchmarks") for config in configs)
    assert all(config.temp_dir.is_relative_to(base.temp_dir / "benchmarks") for config in configs)
    output_paths = [Path(case.output_files["txt"]) for case in report.cases]
    assert output_paths[0] != output_paths[1]
    assert all(path.is_file() for path in output_paths)


@pytest.mark.parametrize(
    ("case_error", "gate", "require_gate", "expected"),
    [
        ("decoder failed", {}, False, 1),
        (None, {}, False, 0),
        (None, {"ready": False, "passed": False}, True, 2),
        (None, {"ready": True, "passed": False}, True, 3),
        (None, {"ready": True, "passed": True}, True, 0),
    ],
)
def test_benchmark_exit_code_reflects_execution_and_gate_status(
    case_error: str | None,
    gate: dict[str, bool],
    require_gate: bool,
    expected: int,
) -> None:
    report = SimpleNamespace(
        cases=[SimpleNamespace(details={} if case_error is None else {"error": case_error})],
        cpu_fast_path_gate=gate,
    )

    assert _benchmark_exit_code(report, require_cpu_fast_path_gate=require_gate) == expected
