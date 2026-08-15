from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import scripts.run_product_challenge_v2 as protocol
from app.evaluation.pcq_contract import PCQ_V2_LOCK_SHA256, verify_pcq_contract
from app.evaluation.qualification import load_qualification_policy


def test_pcq_v2_policy_rules_and_lock_are_trusted() -> None:
    root = Path(__file__).resolve().parents[1]

    contract = verify_pcq_contract(root, version="v2")
    policy = load_qualification_policy("product_challenge_v2")

    assert contract["valid"], contract["failures"]
    assert contract["lock_sha256"] == PCQ_V2_LOCK_SHA256
    assert policy.schema_version == 2
    assert policy.release
    assert policy.metadata["threshold_status"] == "provisional"
    assert "threshold_approval_sha256" not in policy.metadata
    rules = json.loads(
        (root / "benchmarks" / "product_challenge_regression_v2.json").read_text(
            encoding="utf-8"
        )
    )
    assert rules["metadata"]["threshold_status"] == "provisional"
    assert "threshold_approval_sha256" not in rules["metadata"]
    assert all(
        requirement.minimum_value is not None or requirement.maximum_value is not None
        for requirement in policy.required_metrics.values()
        if requirement.required
    )
    assert {record["kind"] for record in contract["files"]} >= {
        "qualification_policy",
        "regression_rules",
        "governance",
    }
    for relative in (
        "benchmarks/PCQ_V2_LOCK.json",
        "benchmarks/policies/product_challenge_v2.json",
        "benchmarks/product_challenge_regression_v2.json",
    ):
        assert b"\r\n" not in (root / relative).read_bytes()


def test_pcq_v2_missing_baseline_fails_before_execution(capsys) -> None:
    exit_code = protocol.main(
        [
            "--corpus",
            "benchmarks/corpus_v2.json",
            "--hardware-label",
            "test-hardware",
            "--model-revision",
            "0" * 40,
        ]
    )

    assert exit_code == 2
    assert "requires --baseline-run" in capsys.readouterr().err


def test_pcq_v2_orchestrates_mandatory_gates_and_closure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps({"corpus_id": "fixture", "corpus_version": "2.0.0"}),
        encoding="utf-8",
    )
    output_root = tmp_path / "runs"
    baseline_root = tmp_path / "baseline"
    baseline_root.mkdir()
    baseline_run = baseline_root / "run.json"
    baseline_run.write_text(json.dumps({"run_id": "baseline"}), encoding="utf-8")
    baseline_stability = tmp_path / "baseline-stability.json"
    baseline_stability.write_text(json.dumps({"complete": True}), encoding="utf-8")
    rules = tmp_path / "rules.json"
    rules.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(protocol, "DEFAULT_RULES", rules)
    invocations: list[list[str]] = []

    def fake_invoke(arguments, *, environment, check=True):
        del environment, check
        command = list(arguments)
        invocations.append(command)
        if command[:2] == ["evaluate", "doctor"]:
            Path(command[command.index("--output") + 1]).write_text("{}\n", encoding="utf-8")
        elif command[:2] == ["evaluate", "run"]:
            run_id = command[command.index("--run-id") + 1]
            repeat = int(command[command.index("--repeat") + 1])
            run_ids = [run_id] if repeat == 1 else [f"{run_id}-r{index:02d}" for index in range(1, repeat + 1)]
            for index, effective in enumerate(run_ids, start=1):
                root = output_root / effective
                root.mkdir(parents=True)
                (root / "run.json").write_text(
                    json.dumps(
                        {
                            "run_id": effective,
                            "aggregate": {"rtf": 0.4 + index / 100},
                            "qualification": {"absolute_quality_eligible": True},
                        }
                    ),
                    encoding="utf-8",
                )
                (root / "evaluation_policy.json").write_text("{}\n", encoding="utf-8")
                (root / "artifact_manifest.json").write_text("{}\n", encoding="utf-8")
        elif command[:2] == ["evaluate", "stability"]:
            Path(command[command.index("--output") + 1]).write_text(
                json.dumps({"complete": True, "performance_claim_eligible": True}),
                encoding="utf-8",
            )
        elif command[:2] == ["evaluate", "gate"]:
            Path(command[command.index("--output") + 1]).write_text(
                json.dumps({"passed": True, "violations": [], "comparison": {}}),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(command, 0)

    def fake_decision(**kwargs):
        Path(kwargs["output_path"]).write_text("{}\n", encoding="utf-8")
        return {
            "baseline_run_id": "baseline",
            "decision_id": "d" * 64,
            "release_eligible": True,
            "issues": [],
        }

    def fake_bundle(*args, **kwargs):
        del args, kwargs
        return SimpleNamespace(path=str(tmp_path / "evidence.zip"), sha256="e" * 64)

    monkeypatch.setattr(protocol, "_invoke", fake_invoke)
    monkeypatch.setattr(protocol, "create_release_decision", fake_decision)
    monkeypatch.setattr(protocol, "build_evidence_bundle", fake_bundle)
    args = argparse.Namespace(
        corpus=str(corpus),
        hardware_label="test-hardware",
        model_revision="0" * 40,
        baseline_run=str(baseline_root),
        baseline_stability=str(baseline_stability),
        model_path=None,
        output_root=str(output_root),
        profile="max_quality",
        device="cpu",
        split="test",
        seed=20_260_720,
        warm_runs=3,
        run_prefix="pcq-v2-test",
        preflight_only=False,
    )

    assert protocol.run_protocol(args) == 0
    run_commands = [item for item in invocations if item[:2] == ["evaluate", "run"]]
    gate_commands = [item for item in invocations if item[:2] == ["evaluate", "gate"]]
    assert len(run_commands) == 2
    assert len(gate_commands) == 1
    assert all(command[command.index("--policy") + 1] == "product_challenge_v2" for command in run_commands)
    assert "--baseline-repeat-evidence" in gate_commands[0]
    assert "--candidate-repeat-evidence" in gate_commands[0]
    summary = json.loads(
        (output_root / "pcq-v2-test-evidence" / "product-challenge-v2-summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["release_eligible"] is True
