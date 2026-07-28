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
DEFAULT_POLICY = "product_challenge_v1"
DEFAULT_RULES = "benchmarks/product_challenge_regression_v1.json"
_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _slug(value: Any) -> str:
    normalized = _SLUG_RE.sub("-", str(value).strip().lower()).strip("-._")
    return normalized[:48] or "corpus"


def _project_path(value: str | Path, *, resolve: bool = True) -> Path:
    path = Path(value).expanduser()
    rooted = path if path.is_absolute() else PROJECT_ROOT / path
    return rooted.resolve() if resolve else rooted.absolute()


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


def _run_json(output_root: Path, run_id: str) -> Path:
    return output_root / run_id / "run.json"


def _select_median_warm_run(output_root: Path, run_ids: list[str]) -> str:
    values: list[tuple[str, float]] = []
    for run_id in run_ids:
        payload = _read_json(_run_json(output_root, run_id))
        value = payload.get("aggregate", {}).get("rtf")
        if not isinstance(value, int | float):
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


def _summary_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Product Challenge v1 execution summary",
        "",
        f"- Protocol: `{payload['protocol']}`",
        f"- Corpus: `{payload['corpus_id']}@{payload['corpus_version']}`",
        f"- Corpus identity: `{payload['corpus_identity']}`",
        f"- Model revision: `{payload['model_revision']}`",
        f"- Hardware: `{payload['hardware_label']}`",
        f"- Seed: `{payload['random_seed']}`",
        f"- Cold runs: `{len(payload['cold_run_ids'])}`",
        f"- Warm runs: `{len(payload['warm_run_ids'])}`",
        f"- Representative warm run: `{payload['candidate_run_id']}`",
        f"- Stability complete: `{payload['stability_complete']}`",
        f"- Performance claim eligible: `{payload['performance_claim_eligible']}`",
        f"- Regression verdict: `{payload['regression_verdict']}`",
        "",
        "The cold label means a fresh evaluator process and cleared application model cache; "
        "it does not claim that the operating-system page cache was flushed.",
        "",
        "A release-qualified verdict still requires a frozen, independently human-reviewed "
        "RU/UK/EN/ES/PL corpus. Automation cannot replace that review.",
        "",
    ]
    return "\n".join(lines)


def run_protocol(args: argparse.Namespace) -> int:
    corpus = _project_path(args.corpus)
    output_root = _project_path(args.output_root)
    manifest = _read_json(corpus)
    corpus_id = str(manifest.get("corpus_id", "corpus"))
    corpus_version = str(manifest.get("corpus_version", "unknown"))
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base_run_id = (
        f"pcq-v1-{_slug(corpus_id)}-{_slug(corpus_version)}-{timestamp}"
        if args.run_prefix is None
        else _slug(args.run_prefix)
    )
    evidence_root = output_root / f"{base_run_id}-evidence"
    evidence_root.mkdir(parents=True, exist_ok=False)

    environment = dict(os.environ)
    environment["NUMEN_MODEL_REVISION"] = args.model_revision
    if args.model_path:
        environment["NUMEN_MODEL_PATH"] = str(_project_path(args.model_path, resolve=False))

    doctor_path = evidence_root / "doctor.json"
    doctor_arguments = [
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
    ]
    _invoke(doctor_arguments, environment=environment)
    if args.preflight_only:
        print(f"PCQ preflight passed: {doctor_path}")
        return 0

    common_run_arguments = [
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
        [
            *common_run_arguments,
            "--run-id",
            cold_run_id,
            "--repeat",
            "1",
            "--performance-mode",
            "cold",
        ],
        environment=environment,
    )
    warm_base = f"{base_run_id}-warm"
    _invoke(
        [
            *common_run_arguments,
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
        _invoke(
            ["evaluate", "verify", str(output_root / run_id)],
            environment=environment,
        )

    stability_path = evidence_root / "candidate-stability.json"
    _invoke(
        [
            "evaluate",
            "stability",
            *[str(output_root / run_id) for run_id in all_run_ids],
            "--expected-runs",
            str(len(all_run_ids)),
            "--output",
            str(stability_path),
        ],
        environment=environment,
    )
    stability = _read_json(stability_path)
    candidate_run_id = _select_median_warm_run(output_root, warm_run_ids)

    gate_path: Path | None = None
    regression_verdict = "NOT_EVALUATED_NO_BASELINE"
    gate_exit = 0
    baseline_run = args.baseline_run
    baseline_stability = args.baseline_stability
    if bool(baseline_run) != bool(baseline_stability):
        raise ValueError("--baseline-run and --baseline-stability must be provided together.")
    if baseline_run and baseline_stability:
        gate_path = evidence_root / "regression-gate.json"
        gate = _invoke(
            [
                "evaluate",
                "gate",
                str(_project_path(baseline_run)),
                str(output_root / candidate_run_id),
                "--rules",
                str((PROJECT_ROOT / DEFAULT_RULES).resolve()),
                "--baseline-repeat-evidence",
                str(_project_path(baseline_stability)),
                "--candidate-repeat-evidence",
                str(stability_path),
                "--output",
                str(gate_path),
            ],
            environment=environment,
            check=False,
        )
        gate_exit = int(gate.returncode)
        gate_payload = _read_json(gate_path)
        regression_verdict = "PASSED" if gate_payload.get("passed") else "FAILED"

    candidate = _read_json(_run_json(output_root, candidate_run_id))
    summary = {
        "schema_version": 1,
        "protocol": "product_challenge_v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "corpus_id": corpus_id,
        "corpus_version": corpus_version,
        "corpus_identity": candidate.get("corpus_identity"),
        "evaluation_policy_identity": candidate.get("evaluation_policy_identity"),
        "model_identity": candidate.get("model_identity"),
        "model_revision": args.model_revision,
        "hardware_label": args.hardware_label,
        "random_seed": args.seed,
        "cold_run_ids": [cold_run_id],
        "warm_run_ids": warm_run_ids,
        "candidate_run_id": candidate_run_id,
        "doctor_report": str(doctor_path),
        "stability_report": str(stability_path),
        "regression_gate": None if gate_path is None else str(gate_path),
        "stability_complete": bool(stability.get("complete")),
        "performance_claim_eligible": bool(stability.get("performance_claim_eligible"))
        and regression_verdict == "PASSED",
        "regression_verdict": regression_verdict,
        "limitations": [
            "cold means a fresh process/application model cache, not a flushed OS page cache",
            "release qualification requires an independently human-reviewed frozen RU/UK/EN/ES/PL corpus",
        ],
    }
    summary_path = evidence_root / "product_challenge_summary.json"
    markdown_path = evidence_root / "product_challenge_summary.md"
    _write_json(summary_path, summary)
    markdown_path.write_text(_summary_markdown(summary), encoding="utf-8")
    print(f"PCQ summary: {summary_path}")
    return gate_exit


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproducible Product Challenge v1 runner.")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--hardware-label", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--output-root", default="benchmarks/runs")
    parser.add_argument("--profile", default="max_quality")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split", choices=("calibration", "validation", "test"), default="test")
    parser.add_argument("--seed", type=int, default=20_260_720)
    parser.add_argument("--warm-runs", type=int, default=3)
    parser.add_argument("--run-prefix")
    parser.add_argument("--baseline-run")
    parser.add_argument("--baseline-stability")
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.warm_runs < 3:
        raise ValueError("Product Challenge v1 requires at least three warm runs.")
    if not args.hardware_label.strip():
        raise ValueError("--hardware-label cannot be empty.")
    if not args.model_revision.strip():
        raise ValueError("--model-revision cannot be empty.")
    try:
        return run_protocol(args)
    except subprocess.CalledProcessError as exc:
        print(
            f"Product Challenge v1 stopped because a required command returned {exc.returncode}.",
            file=sys.stderr,
        )
        return int(exc.returncode or 1)


if __name__ == "__main__":
    raise SystemExit(main())
