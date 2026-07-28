from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import scripts.run_product_challenge_v1 as protocol


def test_product_challenge_runner_orchestrates_cold_warm_and_verification(
    tmp_path: Path,
    monkeypatch,
) -> None:
    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps({"corpus_id": "pcq-fixture", "corpus_version": "1.0.0"}),
        encoding="utf-8",
    )
    output_root = tmp_path / "runs"
    invocations: list[list[str]] = []

    def fake_invoke(arguments, *, environment, check=True):
        del environment, check
        command = list(arguments)
        invocations.append(command)
        if command[:2] == ["evaluate", "run"]:
            run_id = command[command.index("--run-id") + 1]
            repeat = int(command[command.index("--repeat") + 1])
            mode = command[command.index("--performance-mode") + 1]
            run_ids = [run_id] if repeat == 1 else [f"{run_id}-r{index:02d}" for index in range(1, repeat + 1)]
            for index, effective_run_id in enumerate(run_ids, start=1):
                run_directory = output_root / effective_run_id
                run_directory.mkdir(parents=True)
                (run_directory / "run.json").write_text(
                    json.dumps(
                        {
                            "run_id": effective_run_id,
                            "corpus_identity": "c" * 64,
                            "evaluation_policy_identity": "p" * 64,
                            "model_identity": "m" * 64,
                            "performance_mode": mode,
                            "aggregate": {"rtf": 0.4 + index / 100},
                        }
                    ),
                    encoding="utf-8",
                )
        elif command[:2] == ["evaluate", "stability"]:
            report = Path(command[command.index("--output") + 1])
            report.write_text(
                json.dumps({"complete": True, "performance_claim_eligible": True}),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(protocol, "_invoke", fake_invoke)
    args = argparse.Namespace(
        corpus=str(corpus),
        hardware_label="test-hardware",
        model_revision="0123456789abcdef0123456789abcdef01234567",
        model_path=None,
        output_root=str(output_root),
        profile="max_quality",
        device="cpu",
        split="test",
        seed=20_260_720,
        warm_runs=3,
        run_prefix="pcq-test",
        baseline_run=None,
        baseline_stability=None,
        preflight_only=False,
    )

    assert protocol.run_protocol(args) == 0

    run_commands = [item for item in invocations if item[:2] == ["evaluate", "run"]]
    verify_commands = [item for item in invocations if item[:2] == ["evaluate", "verify"]]
    assert len(run_commands) == 2
    assert len(verify_commands) == 4
    assert run_commands[0][run_commands[0].index("--performance-mode") + 1] == "cold"
    assert run_commands[0][run_commands[0].index("--repeat") + 1] == "1"
    assert run_commands[1][run_commands[1].index("--performance-mode") + 1] == "warm"
    assert run_commands[1][run_commands[1].index("--repeat") + 1] == "3"
    for command in run_commands:
        assert command[command.index("--policy") + 1] == "product_challenge_v1"
        assert "--release" in command
        assert "--diarize" in command
        assert "--align-words" in command
        assert command[command.index("--seed") + 1] == "20260720"
        assert command[command.index("--hardware-label") + 1] == "test-hardware"

    summary_path = output_root / "pcq-test-evidence" / "product_challenge_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["regression_verdict"] == "NOT_EVALUATED_NO_BASELINE"
    assert summary["performance_claim_eligible"] is False
    assert len(summary["cold_run_ids"]) == 1
    assert len(summary["warm_run_ids"]) == 3
