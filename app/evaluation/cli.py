from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import AppConfig
from app.evaluation.ablation import ABLATIONS
from app.evaluation.artifacts import verify_quality_run_integrity
from app.evaluation.baseline import create_baseline, verify_baseline
from app.evaluation.calibration import calibrate_from_file, save_calibration
from app.evaluation.comparison import compare_runs, save_comparison
from app.evaluation.corpus_builder import build_corpus_manifest
from app.evaluation.doctor import run_pcq_doctor
from app.evaluation.evidence import build_evidence_bundle, verify_evidence_bundle
from app.evaluation.manifest import CorpusSplit, load_corpus_manifest
from app.evaluation.migration import migrate_corpus_to_v2
from app.evaluation.pareto import calculate_pareto_frontier, save_pareto
from app.evaluation.qualification import (
    QualificationPolicyError,
    load_builtin_qualification_policies,
    load_qualification_policy,
    qualify_corpus,
)
from app.evaluation.regression import evaluate_regression_gate, load_regression_rules, save_gate_result
from app.evaluation.reporting import render_comparison_markdown, render_run_markdown, write_markdown
from app.evaluation.runner import QualityLabRunner, QualityRunOptions
from app.evaluation.stability import analyze_run_stability, save_stability_report
from app.evaluation.validation import validate_corpus_manifest
from app.storage.manifest import read_json, write_json
from app.ui.logger import setup_logger


def add_evaluate_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser], add_common_options
) -> None:
    evaluate = subparsers.add_parser("evaluate", help="Evidence-driven quality laboratory")
    commands = evaluate.add_subparsers(dest="evaluate_command", required=True)

    index = commands.add_parser("index", help="Scaffold a draft corpus v2 manifest")
    index.add_argument("--samples", default="benchmarks/samples")
    index.add_argument("--references", default="benchmarks/references")
    index.add_argument("--output", default="benchmarks/corpus_v2_draft.json")
    index.add_argument("--corpus-id", required=True)
    index.add_argument("--corpus-version", required=True)
    index.add_argument("--split", choices=[item.value for item in CorpusSplit], required=True)
    index.add_argument("--language", default="auto")
    index.add_argument("--no-recursive", action="store_true")
    index.add_argument("--annotation-policy-version", default="numen-annotation-v1")
    index.add_argument("--normalization-policy-version", default="numen-text-v1")

    migrate = commands.add_parser("migrate", help="Copy a legacy corpus into a v2 draft")
    migrate.add_argument("source")
    migrate.add_argument("destination")
    migrate.add_argument("--annotation-policy-version", default="numen-annotation-v1")
    migrate.add_argument("--normalization-policy-version", default="numen-text-v1")
    migrate.add_argument("--overwrite", action="store_true")

    validate = commands.add_parser("validate", help="Validate a benchmark corpus manifest")
    validate.add_argument("manifest")
    validate.add_argument("--policy")
    validate.add_argument("--output")

    corpus_validate = commands.add_parser(
        "corpus-validate",
        help="Strictly validate and optionally qualify a PCQ corpus",
    )
    corpus_validate.add_argument("--corpus", required=True)
    corpus_validate.add_argument("--policy")
    corpus_validate.add_argument("--output")

    commands.add_parser("policies", help="List bundled qualification policies")

    doctor = commands.add_parser("doctor", help="Run fail-closed PCQ-v1 preflight checks")
    doctor.add_argument("--corpus", required=True)
    doctor.add_argument("--policy", default="product_challenge_v1")
    doctor.add_argument("--hardware-label")
    doctor.add_argument("--development", action="store_true")
    doctor.add_argument("--output")

    qualify = commands.add_parser("qualify", help="Evaluate corpus coverage against a policy")
    qualify.add_argument("manifest")
    qualify.add_argument("--policy", required=True)
    qualify.add_argument("--output", required=True)

    run = commands.add_parser("run", help="Run the production pipeline against a corpus")
    run.add_argument("manifest", nargs="?")
    run.add_argument("--corpus", dest="corpus_manifest")
    run.add_argument("--run-id")
    run.add_argument("--output-root", default="benchmarks/runs")
    run.add_argument("--split", choices=[item.value for item in CorpusSplit])
    run.add_argument("--ablation", choices=sorted(ABLATIONS), default="full")
    run.add_argument("--fail-fast", action="store_true")
    run.add_argument(
        "--policy",
        help=(
            "Qualification policy JSON path or bundled name such as 'core_text'. "
            "If omitted, the non-release exploratory policy is used."
        ),
    )
    run.add_argument("--release", action="store_true")
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument("--seed", type=int, default=20_260_720)
    run.add_argument(
        "--performance-mode",
        choices=("unspecified", "cold", "warm"),
        default="unspecified",
    )
    run.add_argument("--hardware-label")
    run.add_argument("--stop-after-samples", type=int, help=argparse.SUPPRESS)
    add_common_options(run)

    baseline = commands.add_parser("baseline", help="Promote a completed run to an immutable baseline")
    baseline.add_argument("run_directory")
    baseline.add_argument("destination")
    baseline.add_argument("--release-decision")

    promote = commands.add_parser("promote", help="Strictly promote a release-qualified baseline")
    promote.add_argument("run_directory")
    promote.add_argument("destination")
    promote.add_argument("--release-decision")
    promote.add_argument(
        "--require-frozen-v2",
        action="store_true",
        help="Compatibility flag; frozen corpus schema v2 is always enforced.",
    )
    promote.add_argument(
        "--require-policy",
        default="full_release",
        choices=("full_release",),
        help="Minimum policy strength; full_release is always enforced.",
    )

    verify = commands.add_parser("verify-baseline", help="Verify immutable baseline contents")
    verify.add_argument("directory")

    verify_any = commands.add_parser("verify", help="Verify a run, baseline, or evidence ZIP")
    verify_any.add_argument("path")

    bundle = commands.add_parser("bundle", help="Build a deterministic evidence ZIP")
    bundle.add_argument("run_directory")
    bundle.add_argument("output")
    bundle.add_argument(
        "--full",
        action="store_true",
        help="Include non-media run artifacts instead of the default privacy-redacted projection.",
    )
    bundle.add_argument(
        "--release-decision",
        help="Release Decision v2 JSON; requires one --release-input NAME=PATH per linked artifact.",
    )
    bundle.add_argument(
        "--release-input",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Cryptographically linked Release Decision input (repeatable).",
    )

    compare = commands.add_parser("compare", help="Compare candidate and baseline runs")
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    compare.add_argument("--output", required=True)
    compare.add_argument("--markdown")
    compare.add_argument("--allow-source-change", action="store_true")
    compare.add_argument("--paired-bootstrap", type=int, default=0)
    compare.add_argument("--bootstrap-seed", type=int, default=20_260_720)
    compare.add_argument("--bootstrap-block-size", type=int, default=1)
    compare.add_argument("--confidence-level", type=float, default=0.95)
    compare.add_argument("--noninferiority-margin", type=float, default=0.0)

    gate = commands.add_parser("gate", help="Apply explicit regression rules")
    gate.add_argument("baseline")
    gate.add_argument("candidate")
    gate.add_argument("--rules", required=True)
    gate.add_argument("--output", required=True)
    gate.add_argument(
        "--repeat-evidence",
        help="Deprecated alias for --candidate-repeat-evidence.",
    )
    gate.add_argument(
        "--baseline-repeat-evidence",
        help="Baseline stability-report JSON with cold/warm repeat evidence.",
    )
    gate.add_argument(
        "--candidate-repeat-evidence",
        help="Candidate stability-report JSON with cold/warm repeat evidence.",
    )

    calibrate = commands.add_parser("calibrate", help="Select allowlisted parameters from offline trials")
    calibrate.add_argument("input")
    calibrate.add_argument("--output", required=True)

    pareto = commands.add_parser("pareto", help="Build a quality-versus-RTF Pareto frontier")
    pareto.add_argument("runs", nargs="+")
    pareto.add_argument("--output", required=True)

    stability = commands.add_parser("stability", help="Measure repeated-run variance")
    stability.add_argument("runs", nargs="+")
    stability.add_argument("--output", required=True)
    stability.add_argument("--expected-runs", type=int)


def _run_json(path_value: str) -> Path:
    path = Path(path_value).expanduser().resolve()
    return path / "run.json" if path.is_dir() else path


def run_evaluate_command(args: argparse.Namespace) -> int:
    command = args.evaluate_command
    if command == "index":
        manifest = build_corpus_manifest(
            samples_dir=args.samples,
            references_dir=args.references,
            output_path=args.output,
            corpus_id=args.corpus_id,
            corpus_version=args.corpus_version,
            split=CorpusSplit(args.split),
            language=args.language,
            recursive=not args.no_recursive,
            annotation_policy_version=args.annotation_policy_version,
            normalization_policy_version=args.normalization_policy_version,
        )
        print(f"Corpus manifest created: {Path(args.output).expanduser().resolve()}")
        print(f"Samples indexed: {len(manifest.samples)}")
        return 0

    if command == "migrate":
        manifest = migrate_corpus_to_v2(
            args.source,
            args.destination,
            annotation_policy_version=args.annotation_policy_version,
            normalization_policy_version=args.normalization_policy_version,
            overwrite=args.overwrite,
        )
        print(f"Draft corpus v2 created: {Path(args.destination).expanduser().resolve()}")
        print(f"Samples migrated: {len(manifest.samples)}")
        print("Annotation state: draft (human review still required)")
        return 0

    if command in {"validate", "corpus-validate"}:
        manifest_value = args.manifest if command == "validate" else args.corpus
        manifest_path = Path(manifest_value).expanduser().resolve()
        manifest = load_corpus_manifest(manifest_path)
        validation_report = validate_corpus_manifest(manifest, manifest_path)
        payload = {
            **validation_report.to_dict(),
            "corpus_identity": manifest.identity,
            "declared_corpus_identity": manifest.declared_identity,
        }
        if args.policy:
            policy = load_qualification_policy(args.policy)
            payload["qualification"] = qualify_corpus(manifest, manifest_path, policy).to_dict()
        if args.output:
            write_json(Path(args.output).expanduser().resolve(), payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        qualified = payload.get("qualification", {}).get("release_eligible", True)
        return 0 if validation_report.valid and qualified else 2

    if command == "policies":
        policies = load_builtin_qualification_policies()
        if not policies:
            raise QualificationPolicyError(
                "No bundled qualification policies were found in benchmarks/policies."
            )
        for name, policy in policies.items():
            mode = "release" if policy.release else "non-release"
            if (
                policy.release
                and policy.schema_version >= 2
                and policy.metadata.get("threshold_status") != "approved"
            ):
                mode = "release-provisional (fail-closed)"
            required = sorted(
                metric_name
                for metric_name, requirement in policy.required_metrics.items()
                if requirement.required
            )
            metrics = ", ".join(required) if required else "none"
            print(f"{name}: {mode}; required metrics: {metrics}")
        return 0

    if command == "doctor":
        report = run_pcq_doctor(
            args.corpus,
            policy_path=args.policy,
            hardware_label=args.hardware_label,
            release_mode=not args.development,
        )
        payload = report.to_dict()
        if args.output:
            write_json(Path(args.output).expanduser().resolve(), payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if report.passed else 4

    if command == "qualify":
        manifest_path = Path(args.manifest).expanduser().resolve()
        manifest = load_corpus_manifest(manifest_path)
        policy = load_qualification_policy(args.policy)
        report = qualify_corpus(manifest, manifest_path, policy)
        payload = report.to_dict()
        write_json(Path(args.output).expanduser().resolve(), payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if report.release_eligible else 3

    if command == "run":
        manifest_path = args.corpus_manifest or args.manifest
        if not manifest_path:
            raise ValueError("Provide a corpus manifest as a positional argument or via --corpus.")
        if args.corpus_manifest and args.manifest:
            raise ValueError("Provide the corpus manifest only once.")
        config = AppConfig.from_env().merged_with_namespace(args)
        config.validate()
        logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)
        repeat_count = int(args.repeat)
        if repeat_count < 1:
            raise ValueError("--repeat must be at least one.")
        if repeat_count > 1 and args.resume:
            raise ValueError("--resume cannot be combined with --repeat > 1.")
        base_run_id = args.run_id or datetime.now(UTC).strftime("quality_%Y%m%dT%H%M%SZ")
        runner = QualityLabRunner(config, logger)
        reports = []
        run_ids: list[str] = []
        for repeat_index in range(1, repeat_count + 1):
            run_id = base_run_id if repeat_count == 1 else f"{base_run_id}-r{repeat_index:02d}"
            options = QualityRunOptions(
                run_id=run_id,
                output_dir=Path(args.output_root),
                split=None if args.split is None else CorpusSplit(args.split),
                profile=args.profile,
                ablation=args.ablation,
                fail_fast=args.fail_fast,
                policy_path=None if args.policy is None else Path(args.policy),
                resume=bool(args.resume),
                release=args.release,
                stop_after_samples=args.stop_after_samples,
                random_seed=args.seed,
                repeat_index=repeat_index,
                repeat_count=repeat_count,
                performance_mode=args.performance_mode,
                hardware_label=args.hardware_label,
            )
            quality_report = runner.run_manifest(manifest_path, options)
            run_dir = options.output_dir.expanduser().resolve() / run_id
            write_markdown(run_dir / "report.md", render_run_markdown(quality_report.to_dict()))
            reports.append(quality_report)
            run_ids.append(run_id)
            print(f"Quality run completed: {run_dir}")
            print(f"Samples: {quality_report.aggregate.get('sample_count')}")
            print(f"WER: {quality_report.aggregate.get('wer')}")
            print(f"RTF: {quality_report.aggregate.get('rtf')}")
        if repeat_count > 1:
            output_root = Path(args.output_root).expanduser().resolve()
            run_set_path = output_root / f"{base_run_id}-run-set.json"
            run_set = {
                "schema_version": 1,
                "run_set_id": base_run_id,
                "run_ids": run_ids,
                "run_paths": [str(output_root / run_id / "run.json") for run_id in run_ids],
                "random_seed": args.seed,
                "performance_mode": args.performance_mode,
                "hardware_label": args.hardware_label,
                "observed_warm_runs": repeat_count if args.performance_mode == "warm" else 0,
                "observed_cold_runs": repeat_count if args.performance_mode == "cold" else 0,
            }
            write_json(run_set_path, run_set)
            print(f"Run-set evidence: {run_set_path}")
        return (
            0
            if all(int(report.aggregate.get("failed_sample_count", 0) or 0) == 0 for report in reports)
            else 1
        )

    if command in {"baseline", "promote"}:
        destination = create_baseline(
            args.run_directory,
            args.destination,
            release_decision_path=args.release_decision,
        )
        print(f"Baseline created: {destination}")
        return 0

    if command == "verify-baseline":
        valid = verify_baseline(args.directory)
        print("Baseline integrity: PASSED" if valid else "Baseline integrity: FAILED")
        return 0 if valid else 5

    if command == "verify":
        path = Path(args.path).expanduser().resolve()
        if path.is_file() and path.suffix.lower() == ".zip":
            payload = verify_evidence_bundle(path)
        elif path.is_dir() and (path / "baseline_metadata.json").is_file():
            payload = {"valid": verify_baseline(path), "kind": "baseline"}
        elif path.is_dir() and (path / "artifact_manifest.json").is_file():
            valid, failures = verify_quality_run_integrity(path)
            payload = {"valid": valid, "kind": "quality_run", "failures": list(failures)}
        else:
            raise ValueError("Path is not a recognizable baseline, quality run, or evidence ZIP.")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["valid"] else 5

    if command == "bundle":
        release_inputs: dict[str, str] = {}
        for raw in args.release_input:
            name, separator, path = str(raw).partition("=")
            if not separator or not name or not path or name in release_inputs:
                raise ValueError("Each --release-input must be a unique NAME=PATH value.")
            release_inputs[name] = path
        payload = build_evidence_bundle(
            args.run_directory,
            args.output,
            privacy_mode="full" if args.full else "redacted",
            release_decision=args.release_decision,
            release_inputs=release_inputs or None,
        ).to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if command == "compare":
        comparison = compare_runs(
            _run_json(args.baseline),
            _run_json(args.candidate),
            allow_source_change=args.allow_source_change,
            bootstrap_resamples=args.paired_bootstrap,
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_block_size=args.bootstrap_block_size,
            confidence_level=args.confidence_level,
            noninferiority_margins={
                name: args.noninferiority_margin
                for name in (
                    "wer",
                    "cer",
                    "rtf",
                    "short_utterance_recall",
                    "harmful_repair_rate",
                    "hallucinated_words_per_silence_minute",
                    "vad_precision",
                    "vad_recall",
                    "speech_deletion_rate",
                    "cpwer",
                    "tcpwer",
                )
            },
        )
        save_comparison(args.output, comparison)
        if args.markdown:
            write_markdown(args.markdown, render_comparison_markdown(comparison))
        print(json.dumps(comparison["verdict_counts"], ensure_ascii=False, indent=2))
        return 0 if comparison.get("pairing", {}).get("complete") else 3

    if command == "gate":
        baseline_input = Path(args.baseline).expanduser().resolve()
        if (
            baseline_input.is_dir()
            and (baseline_input / "baseline_metadata.json").is_file()
            and not verify_baseline(baseline_input)
        ):
            raise RuntimeError("Baseline integrity verification failed.")
        rules = load_regression_rules(args.rules)
        if args.repeat_evidence and args.candidate_repeat_evidence:
            raise ValueError(
                "Use either --repeat-evidence or --candidate-repeat-evidence, not both."
            )
        candidate_evidence_path = args.candidate_repeat_evidence or args.repeat_evidence
        candidate_repeat_evidence = (
            None
            if candidate_evidence_path is None
            else read_json(Path(candidate_evidence_path).expanduser().resolve())
        )
        baseline_repeat_evidence = (
            None
            if args.baseline_repeat_evidence is None
            else read_json(Path(args.baseline_repeat_evidence).expanduser().resolve())
        )
        gate_result = evaluate_regression_gate(
            _run_json(args.baseline),
            _run_json(args.candidate),
            rules,
            baseline_repeat_evidence=baseline_repeat_evidence,
            candidate_repeat_evidence=candidate_repeat_evidence,
        )
        save_gate_result(args.output, gate_result, rules_path=args.rules)
        if gate_result.passed:
            print("Quality gate: PASSED")
            return 0
        print("Quality gate: FAILED")
        for violation in gate_result.violations:
            print(f"- {violation}")
        return 3

    if command == "calibrate":
        calibration_result = calibrate_from_file(args.input)
        save_calibration(args.output, calibration_result)
        print(json.dumps(calibration_result.to_dict(), ensure_ascii=False, indent=2))
        return 0 if calibration_result.selected_trial_id is not None else 4

    if command == "pareto":
        payload = calculate_pareto_frontier([_run_json(item) for item in args.runs])
        save_pareto(args.output, payload)
        print(json.dumps(payload["frontier"], ensure_ascii=False, indent=2))
        return 0

    if command == "stability":
        payload = analyze_run_stability(
            [_run_json(item) for item in args.runs],
            expected_run_count=args.expected_runs,
        )
        save_stability_report(args.output, payload)
        print(json.dumps(payload["metrics"], ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unknown evaluate command: {command}")
