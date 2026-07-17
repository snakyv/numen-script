from __future__ import annotations

from pathlib import Path
from typing import Any


def _format(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_run_markdown(run: dict[str, Any]) -> str:
    aggregate = run.get("aggregate", {})
    lines = [
        f"# Quality run: {run.get('run_id', 'unknown')}",
        "",
        f"Corpus: `{run.get('corpus_id')}` / `{run.get('corpus_version')}`",
        f"Corpus identity: `{run.get('corpus_identity', 'unknown')}`",
        f"Evaluation policy: `{run.get('evaluation_policy_identity', 'legacy')}`",
        f"Source identity: `{run.get('source_identity', 'legacy')}`",
        f"Environment: `{run.get('environment', {}).get('environment_fingerprint', 'unknown')}`",
        f"Release eligible: `{bool(run.get('qualification', {}).get('release_eligible', False))}`",
        "",
        "## Aggregate",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in (
        "sample_count",
        "failed_sample_count",
        "wer",
        "cer",
        "rtf",
        "short_utterance_recall",
        "harmful_repair_rate",
        "repair_trigger_rate",
        "extra_decode_rate",
        "retry_acceptance_rate",
        "no_op_retry_rate",
        "policy_suppression_rate",
        "shadow_disagreement_rate",
        "hallucinated_words_per_silence_minute",
    ):
        lines.append(f"| {key} | {_format(aggregate.get(key))} |")
    lines.extend(
        [
            "",
            "## Metric availability",
            "",
            "| Metric | Policy | Status | Value | Numerator | Denominator | Coverage | Reason |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for name, envelope in sorted(run.get("metric_availability", {}).items()):
        lines.append(
            "| {name} | {policy} | {status} | {value} | {numerator} | {denominator} | "
            "{coverage}s | {reason} |".format(
                name=name,
                policy=envelope.get("policy_decision", "informational"),
                status=envelope.get("status", "unknown"),
                value=_format(envelope.get("value")),
                numerator=_format(envelope.get("numerator")),
                denominator=_format(envelope.get("denominator")),
                coverage=_format(envelope.get("coverage_seconds"), 2),
                reason=str(envelope.get("reason") or "").replace("|", "\\|"),
            )
        )
    qualification_issues = run.get("qualification", {}).get("issues", [])
    lines.extend(["", "## Qualification", ""])
    if qualification_issues:
        lines.extend(f"- {item}" for item in qualification_issues)
    else:
        lines.append("All qualification requirements passed.")
    lines.extend(["", "## Samples", "", "| Sample | Status | WER | CER | RTF |", "|---|---|---:|---:|---:|"])
    for sample in run.get("samples", []):
        metrics = sample.get("metrics", {})
        lines.append(
            "| {sample} | {status} | {wer} | {cer} | {rtf} |".format(
                sample=sample.get("sample_id"),
                status=sample.get("status"),
                wer=_format(metrics.get("text", {}).get("wer")),
                cer=_format(metrics.get("text", {}).get("cer")),
                rtf=_format(sample.get("runtime", {}).get("rtf"), 6),
            )
        )
    return "\n".join(lines) + "\n"


def render_comparison_markdown(comparison: dict[str, Any]) -> str:
    lines = [
        "# Quality comparison",
        "",
        f"Baseline: `{comparison.get('baseline_run_id')}`",
        f"Candidate: `{comparison.get('candidate_run_id')}`",
        "",
        "## Aggregate deltas",
        "",
        "| Metric | Candidate - baseline |",
        "|---|---:|",
    ]
    for key, value in comparison.get("aggregate_deltas", {}).items():
        lines.append(f"| {key} | {_format(value)} |")
    lines.extend(
        ["", "## Per sample", "", "| Sample | Verdict | ΔWER | ΔCER | ΔRTF |", "|---|---|---:|---:|---:|"]
    )
    for sample in comparison.get("samples", []):
        lines.append(
            f"| {sample.get('sample_id')} | {sample.get('verdict')} | "
            f"{_format(sample.get('wer_delta'))} | {_format(sample.get('cer_delta'))} | "
            f"{_format(sample.get('rtf_delta'), 6)} |"
        )
    return "\n".join(lines) + "\n"


def write_markdown(path: Path | str, content: str) -> Path:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(destination)
    return destination
