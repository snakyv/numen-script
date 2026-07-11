from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import AppConfig
from app.evaluation.ablation import ABLATIONS
from app.evaluation.baseline import create_baseline, verify_baseline
from app.evaluation.calibration import calibrate_from_file, save_calibration
from app.evaluation.comparison import compare_runs, save_comparison
from app.evaluation.corpus_builder import build_corpus_manifest
from app.evaluation.manifest import CorpusSplit, load_corpus_manifest
from app.evaluation.pareto import calculate_pareto_frontier, save_pareto
from app.evaluation.regression import evaluate_regression_gate, load_regression_rules, save_gate_result
from app.evaluation.reporting import render_comparison_markdown, render_run_markdown, write_markdown
from app.evaluation.runner import QualityLabRunner, QualityRunOptions
from app.evaluation.stability import analyze_run_stability, save_stability_report
from app.evaluation.validation import validate_corpus_manifest
from app.storage.manifest import write_json
from app.ui.logger import setup_logger


def add_evaluate_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser], add_common_options) -> None:
    evaluate = subparsers.add_parser("evaluate", help="Evidence-driven quality laboratory")
    commands = evaluate.add_subparsers(dest="evaluate_command", required=True)

    index = commands.add_parser("index", help="Scaffold a corpus manifest from sample/reference folders")
    index.add_argument("--samples", default="benchmarks/samples")
    index.add_argument("--references", default="benchmarks/references")
    index.add_argument("--output", default="benchmarks/corpus.json")
    index.add_argument("--corpus-id", required=True)
    index.add_argument("--corpus-version", required=True)
    index.add_argument("--split", choices=[item.value for item in CorpusSplit], required=True)
    index.add_argument("--language", default="auto")
    index.add_argument("--no-recursive", action="store_true")

    validate = commands.add_parser("validate", help="Validate a benchmark corpus manifest")
    validate.add_argument("manifest")
    validate.add_argument("--output")

    run = commands.add_parser("run", help="Run the production pipeline against a corpus")
    run.add_argument("manifest")
    run.add_argument("--run-id")
    run.add_argument("--output-root", default="benchmarks/runs")
    run.add_argument("--split", choices=[item.value for item in CorpusSplit])
    run.add_argument("--ablation", choices=sorted(ABLATIONS), default="full")
    run.add_argument("--fail-fast", action="store_true")
    add_common_options(run)

    baseline = commands.add_parser("baseline", help="Promote a completed run to an immutable baseline")
    baseline.add_argument("run_directory")
    baseline.add_argument("destination")

    verify = commands.add_parser("verify-baseline", help="Verify immutable baseline contents")
    verify.add_argument("directory")

    compare = commands.add_parser("compare", help="Compare candidate and baseline runs")
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    compare.add_argument("--output", required=True)
    compare.add_argument("--markdown")

    gate = commands.add_parser("gate", help="Apply explicit regression rules")
    gate.add_argument("baseline")
    gate.add_argument("candidate")
    gate.add_argument("--rules", required=True)
    gate.add_argument("--output", required=True)

    calibrate = commands.add_parser("calibrate", help="Select allowlisted parameters from offline trials")
    calibrate.add_argument("input")
    calibrate.add_argument("--output", required=True)

    pareto = commands.add_parser("pareto", help="Build a quality-versus-RTF Pareto frontier")
    pareto.add_argument("runs", nargs="+")
    pareto.add_argument("--output", required=True)

    stability = commands.add_parser("stability", help="Measure repeated-run variance")
    stability.add_argument("runs", nargs="+")
    stability.add_argument("--output", required=True)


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
        )
        print(f"Corpus manifest created: {Path(args.output).expanduser().resolve()}")
        print(f"Samples indexed: {len(manifest.samples)}")
        return 0

    if command == "validate":
        manifest_path = Path(args.manifest).expanduser().resolve()
        manifest = load_corpus_manifest(manifest_path)
        validation_report = validate_corpus_manifest(manifest, manifest_path)
        payload = {
            "valid": validation_report.valid,
            "sample_count": validation_report.sample_count,
            "errors": [asdict(item) for item in validation_report.errors],
            "warnings": [asdict(item) for item in validation_report.warnings],
            "corpus_identity": manifest.identity,
        }
        if args.output:
            write_json(Path(args.output).expanduser().resolve(), payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if validation_report.valid else 2

    if command == "run":
        config = AppConfig.from_env().merged_with_namespace(args)
        config.validate()
        logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)
        run_id = args.run_id or datetime.now(UTC).strftime("quality_%Y%m%dT%H%M%SZ")
        options = QualityRunOptions(
            run_id=run_id,
            output_dir=Path(args.output_root),
            split=None if args.split is None else CorpusSplit(args.split),
            profile=args.profile,
            ablation=args.ablation,
            fail_fast=args.fail_fast,
        )
        quality_report = QualityLabRunner(config, logger).run_manifest(args.manifest, options)
        run_dir = options.output_dir.expanduser().resolve() / run_id
        write_markdown(run_dir / "report.md", render_run_markdown(quality_report.to_dict()))
        print(f"Quality run completed: {run_dir}")
        print(f"Samples: {quality_report.aggregate.get('sample_count')}")
        print(f"WER: {quality_report.aggregate.get('wer')}")
        print(f"RTF: {quality_report.aggregate.get('rtf')}")
        return 0 if int(quality_report.aggregate.get("failed_sample_count", 0) or 0) == 0 else 1

    if command == "baseline":
        destination = create_baseline(args.run_directory, args.destination)
        print(f"Baseline created: {destination}")
        return 0

    if command == "verify-baseline":
        valid = verify_baseline(args.directory)
        print("Baseline integrity: PASSED" if valid else "Baseline integrity: FAILED")
        return 0 if valid else 5

    if command == "compare":
        comparison = compare_runs(_run_json(args.baseline), _run_json(args.candidate))
        save_comparison(args.output, comparison)
        if args.markdown:
            write_markdown(args.markdown, render_comparison_markdown(comparison))
        print(json.dumps(comparison["verdict_counts"], ensure_ascii=False, indent=2))
        return 0

    if command == "gate":
        baseline_input = Path(args.baseline).expanduser().resolve()
        if (
            baseline_input.is_dir()
            and (baseline_input / "baseline_metadata.json").is_file()
            and not verify_baseline(baseline_input)
        ):
            raise RuntimeError("Baseline integrity verification failed.")
        rules = load_regression_rules(args.rules)
        gate_result = evaluate_regression_gate(_run_json(args.baseline), _run_json(args.candidate), rules)
        save_gate_result(args.output, gate_result)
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
        payload = analyze_run_stability([_run_json(item) for item in args.runs])
        save_stability_report(args.output, payload)
        print(json.dumps(payload["metrics"], ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unknown evaluate command: {command}")
