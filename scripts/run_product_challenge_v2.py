from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.evidence import build_evidence_bundle  # noqa: E402
from app.evaluation.identity import semantic_identity, sha256_file  # noqa: E402
from app.evaluation.release_decision import create_release_decision  # noqa: E402

DEFAULT_POLICY = "product_challenge_v2"
DEFAULT_RULES = PROJECT_ROOT / "benchmarks" / "product_challenge_regression_v2.json"
_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path.name}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _slug(value: Any) -> str:
    normalized = _SLUG_RE.sub("-", str(value).strip().lower()).strip("-._")
    return normalized[:48] or "corpus"


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def _run_json(path: Path | str) -> Path:
    resolved = _project_path(path)
    return resolved / "run.json" if resolved.is_dir() else resolved


def _invoke(
    arguments: Sequence[str],
    *,
    environment: dict[str, str],
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(PROJECT_ROOT / "main.py"), *arguments]
    print("+", subprocess.list2cmdline(command), flush=True)
    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        check=check,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _select_median_warm_run(output_root: Path, run_ids: list[str]) -> str:
    values: list[tuple[str, float]] = []
    for run_id in run_ids:
        value = _read_json(output_root / run_id / "run.json").get("aggregate", {}).get("rtf")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"Warm run {run_id!r} has no numeric aggregate RTF.")
        values.append((run_id, float(value)))
    ordered = sorted(value for _, value in values)
    midpoint = len(ordered) // 2
    target = (
        ordered[midpoint]
        if len(ordered) % 2
        else (ordered[midpoint - 1] + ordered[midpoint]) / 2.0
    )
    return min(values, key=lambda item: (abs(item[1] - target), item[0]))[0]


def _run_identity_projection(path: Path) -> dict[str, Any]:
    run = _read_json(path)
    qualification = run.get("qualification", {})
    return {
        "schema_version": 1,
        "run_id": run.get("run_id"),
        "source_run_sha256": sha256_file(path),
        "corpus_identity": run.get("corpus_identity"),
        "evaluation_policy_identity": run.get("evaluation_policy_identity"),
        "source_identity": run.get("source_identity"),
        "dependency_identity": run.get("dependency_identity"),
        "model_identity": run.get("model_identity"),
        "artifact_manifest_sha256": run.get("artifact_manifest_sha256"),
        "qualification_identity": semantic_identity(qualification),
        "absolute_quality_eligible": (
            qualification.get("absolute_quality_eligible")
            if isinstance(qualification, dict)
            else False
        ),
    }


def _artifact_integrity_projection(path: Path) -> dict[str, Any]:
    manifest = _read_json(path)
    records = manifest.get("artifacts", [])
    return {
        "schema_version": 1,
        "source_artifact_manifest_sha256": sha256_file(path),
        "artifact_count": len(records) if isinstance(records, list) else 0,
        "artifacts": [
            {
                "path_token": semantic_identity({"path": str(record.get("path", ""))}),
                "sha256": record.get("sha256"),
                "size_bytes": record.get("size_bytes"),
                "kind": record.get("kind"),
            }
            for record in records
            if isinstance(record, dict)
        ],
    }


def _regression_projection(path: Path) -> dict[str, Any]:
    result = _read_json(path)
    comparison = result.get("comparison", {})
    violations = result.get("violations", [])
    return {
        "schema_version": 1,
        "source_regression_result_sha256": sha256_file(path),
        "passed": result.get("passed") is True,
        "violation_count": len(violations) if isinstance(violations, list) else None,
        "violation_identity": semantic_identity(violations),
        "comparison_identity": semantic_identity(comparison),
        "aggregate_deltas": (
            comparison.get("aggregate_deltas", {}) if isinstance(comparison, dict) else {}
        ),
        "performance": comparison.get("performance", {}) if isinstance(comparison, dict) else {},
    }


def _absolute_quality_projection(path: Path) -> dict[str, Any]:
    result = _read_json(path)
    issues = result.get("issues", [])
    return {
        "schema_version": 1,
        "source_absolute_quality_sha256": sha256_file(path),
        "corpus_qualified": result.get("corpus_qualified") is True,
        "required_metrics_measured": result.get("required_metrics_measured") is True,
        "absolute_quality_gates_passed": result.get("absolute_quality_gates_passed") is True,
        "absolute_quality_eligible": result.get("absolute_quality_eligible") is True,
        "runtime_prerequisites_satisfied": result.get("runtime_prerequisites_satisfied") is True,
        "issue_count": len(issues) if isinstance(issues, list) else None,
        "issue_identity": semantic_identity(issues),
    }


def run_protocol(args: argparse.Namespace) -> int:
    corpus = _project_path(args.corpus)
    output_root = _project_path(args.output_root)
    manifest = _read_json(corpus)
    corpus_id = str(manifest.get("corpus_id", "corpus"))
    corpus_version = str(manifest.get("corpus_version", "unknown"))
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base_run_id = (
        f"pcq-v2-{_slug(corpus_id)}-{_slug(corpus_version)}-{timestamp}"
        if args.run_prefix is None
        else _slug(args.run_prefix)
    )
    evidence_root = output_root / f"{base_run_id}-evidence"
    evidence_root.mkdir(parents=True, exist_ok=False)

    environment = dict(os.environ)
    environment["NUMEN_MODEL_REVISION"] = args.model_revision
    if args.model_path:
        environment["NUMEN_MODEL_PATH"] = str(_project_path(args.model_path))

    doctor_path = evidence_root / "doctor.json"
    _invoke(
        [
            "evaluate",
            "doctor",
            "--corpus",
            str(corpus),
            "--policy",
            DEFAULT_POLICY,
            "--hardware-label",
            args.hardware_label,
            "--output",
            str(doctor_path),
        ],
        environment=environment,
    )
    if args.preflight_only:
        print(f"PCQ-v2 preflight passed: {doctor_path}")
        return 0

    if not args.baseline_run or not args.baseline_stability:
        raise ValueError("PCQ-v2 requires --baseline-run and --baseline-stability.")
    baseline_input = _project_path(args.baseline_run)
    baseline_run_path = _run_json(baseline_input)
    if not baseline_input.is_dir() or not baseline_run_path.is_file():
        raise ValueError("PCQ-v2 requires a baseline quality-run or promoted baseline directory.")
    baseline_stability_path = _project_path(args.baseline_stability)
    for required in (baseline_run_path, baseline_stability_path, DEFAULT_RULES):
        if not required.is_file() or required.is_symlink():
            raise ValueError(f"Required PCQ-v2 evidence is missing or unsafe: {required.name!r}.")

    common = [
        "evaluate",
        "run",
        "--corpus",
        str(corpus),
        "--output-root",
        str(output_root),
        "--policy",
        DEFAULT_POLICY,
        "--release",
        "--split",
        args.split,
        "--profile",
        args.profile,
        "--device",
        args.device,
        "--diarize",
        "--align-words",
        "--seed",
        str(args.seed),
        "--hardware-label",
        args.hardware_label,
        "--fail-fast",
    ]
    cold_run_id = f"{base_run_id}-cold"
    _invoke(
        [*common, "--run-id", cold_run_id, "--repeat", "1", "--performance-mode", "cold"],
        environment=environment,
    )
    warm_base = f"{base_run_id}-warm"
    _invoke(
        [
            *common,
            "--run-id",
            warm_base,
            "--repeat",
            str(args.warm_runs),
            "--performance-mode",
            "warm",
        ],
        environment=environment,
    )
    warm_run_ids = [f"{warm_base}-r{index:02d}" for index in range(1, args.warm_runs + 1)]
    all_run_ids = [cold_run_id, *warm_run_ids]
    for run_id in all_run_ids:
        _invoke(["evaluate", "verify", str(output_root / run_id)], environment=environment)

    candidate_stability_path = evidence_root / "candidate-stability.json"
    _invoke(
        [
            "evaluate",
            "stability",
            *[str(output_root / run_id) for run_id in all_run_ids],
            "--expected-runs",
            str(len(all_run_ids)),
            "--output",
            str(candidate_stability_path),
        ],
        environment=environment,
    )
    candidate_run_id = _select_median_warm_run(output_root, warm_run_ids)
    candidate_root = output_root / candidate_run_id
    candidate_run_path = candidate_root / "run.json"
    regression_path = evidence_root / "regression-result.json"
    gate = _invoke(
        [
            "evaluate",
            "gate",
            str(baseline_input),
            str(candidate_run_path),
            "--rules",
            str(DEFAULT_RULES),
            "--baseline-repeat-evidence",
            str(baseline_stability_path),
            "--candidate-repeat-evidence",
            str(candidate_stability_path),
            "--output",
            str(regression_path),
        ],
        environment=environment,
        check=False,
    )
    if not regression_path.is_file():
        raise RuntimeError("Regression gate did not write its required result artifact.")

    candidate = _read_json(candidate_run_path)
    absolute_quality_path = evidence_root / "absolute-quality-result.json"
    _write_json(absolute_quality_path, dict(candidate.get("qualification", {})))
    absolute_quality_projection = evidence_root / "absolute-quality-projection.json"
    candidate_projection = evidence_root / "candidate-run-identity.json"
    baseline_projection = evidence_root / "baseline-run-identity.json"
    artifact_projection = evidence_root / "artifact-integrity.json"
    regression_projection = evidence_root / "regression-result-projection.json"
    _write_json(candidate_projection, _run_identity_projection(candidate_run_path))
    _write_json(baseline_projection, _run_identity_projection(baseline_run_path))
    _write_json(
        artifact_projection,
        _artifact_integrity_projection(candidate_root / "artifact_manifest.json"),
    )
    _write_json(regression_projection, _regression_projection(regression_path))
    _write_json(
        absolute_quality_projection,
        _absolute_quality_projection(absolute_quality_path),
    )
    decision_path = evidence_root / "release-decision.json"
    decision = create_release_decision(
        candidate_run_path=candidate_run_path,
        baseline_run_path=baseline_input,
        candidate_stability_path=candidate_stability_path,
        baseline_stability_path=baseline_stability_path,
        regression_rules_path=DEFAULT_RULES,
        regression_result_path=regression_path,
        absolute_quality_result_path=absolute_quality_path,
        evidence_overrides={
            "artifact_manifest": artifact_projection,
            "absolute_quality_result": absolute_quality_projection,
            "baseline_run": baseline_projection,
            "candidate_run": candidate_projection,
            "regression_result": regression_projection,
        },
        output_path=decision_path,
    )
    release_inputs = {
        "absolute_quality_result": absolute_quality_projection,
        "artifact_manifest": artifact_projection,
        "baseline_run": baseline_projection,
        "baseline_stability": baseline_stability_path,
        "candidate_run": candidate_projection,
        "candidate_stability": candidate_stability_path,
        "policy": candidate_root / "evaluation_policy.json",
        "regression_result": regression_projection,
        "regression_rules": DEFAULT_RULES,
    }
    bundle_path = evidence_root / "release-evidence-v2.zip"
    bundle = build_evidence_bundle(
        candidate_root,
        bundle_path,
        privacy_mode="redacted",
        release_decision=decision,
        release_inputs=release_inputs,
    )
    summary = {
        "schema_version": 2,
        "protocol": DEFAULT_POLICY,
        "candidate_run_id": candidate_run_id,
        "baseline_run_id": decision.get("baseline_run_id"),
        "decision_id": decision.get("decision_id"),
        "release_eligible": decision.get("release_eligible"),
        "issues": decision.get("issues", []),
        "evidence_bundle_sha256": bundle.sha256,
        "regression_exit_code": int(gate.returncode),
    }
    _write_json(evidence_root / "product-challenge-v2-summary.json", summary)
    print(f"PCQ-v2 release decision: {decision_path}")
    print(f"PCQ-v2 evidence bundle: {bundle.path}")
    return 0 if decision.get("release_eligible") is True and gate.returncode == 0 else 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fail-closed Product Challenge v2 runner.")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--hardware-label", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--baseline-run")
    parser.add_argument("--baseline-stability")
    parser.add_argument("--model-path")
    parser.add_argument("--output-root", default="benchmarks/runs")
    parser.add_argument("--profile", default="max_quality")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split", choices=("calibration", "validation", "test"), default="test")
    parser.add_argument("--seed", type=int, default=20_260_720)
    parser.add_argument("--warm-runs", type=int, default=3)
    parser.add_argument("--run-prefix")
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.warm_runs < 3:
        raise ValueError("Product Challenge v2 requires at least three warm runs.")
    if not args.hardware_label.strip():
        raise ValueError("--hardware-label cannot be empty.")
    if not args.model_revision.strip():
        raise ValueError("--model-revision cannot be empty.")
    if not args.preflight_only and (not args.baseline_run or not args.baseline_stability):
        print(
            "Product Challenge v2 requires --baseline-run and --baseline-stability.",
            file=sys.stderr,
        )
        return 2
    try:
        return run_protocol(args)
    except subprocess.CalledProcessError as exc:
        print(
            f"Product Challenge v2 stopped because a required command returned {exc.returncode}.",
            file=sys.stderr,
        )
        return int(exc.returncode or 1)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Product Challenge v2 failed closed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
