from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CpuFastPathGatePair:
    key: str
    baseline_case: str
    candidate_case: str
    baseline_rtf: float
    candidate_rtf: float
    rtf_source: str
    rtf_reduction: float
    wer_delta: float | None
    hallucination_ratio_delta: float | None
    baseline_chunk_count: int | None
    candidate_chunk_count: int | None
    speed_passed: bool
    wer_passed: bool | None
    hallucination_passed: bool | None
    quality_evidence_available: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CpuFastPathGateReport:
    policy_version: str
    minimum_rtf_reduction: float
    maximum_wer_delta: float
    maximum_hallucination_ratio_delta: float
    pairs: tuple[CpuFastPathGatePair, ...]
    ready: bool
    passed: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pairs"] = [pair.to_dict() for pair in self.pairs]
        return payload


def evaluate_cpu_fast_path_gate(
    cases: list[Any],
    *,
    minimum_rtf_reduction: float = 0.30,
    maximum_wer_delta: float = 0.005,
    maximum_hallucination_ratio_delta: float = 0.0,
) -> CpuFastPathGateReport:
    """Pair feature-off/on cases and enforce speed plus reference-quality gates."""

    grouped: dict[str, dict[bool, Any]] = {}
    for case in cases:
        details = case.details if isinstance(getattr(case, "details", None), dict) else {}
        benchmark_case = details.get("benchmark_case", {})
        if not isinstance(benchmark_case, dict):
            continue
        enabled = benchmark_case.get("cpu_adaptive_fast_path")
        if not isinstance(enabled, bool):
            continue
        model_size = benchmark_case.get("model_size_override") or case.model_size
        key = "|".join(
            (
                str(case.profile),
                str(model_size),
                f"prep={int(bool(case.smart_audio_prep))}",
                f"retry={int(bool(case.confidence_retry))}",
            )
        )
        grouped.setdefault(key, {})[enabled] = case

    pairs: list[CpuFastPathGatePair] = []
    issues: list[str] = []
    for key, variants in sorted(grouped.items()):
        baseline = variants.get(False)
        candidate = variants.get(True)
        if baseline is None or candidate is None:
            issues.append(f"Missing feature-off/on pair for {key}.")
            continue

        baseline_error = _case_error(baseline)
        candidate_error = _case_error(candidate)
        if baseline_error is not None or candidate_error is not None:
            failed_variants = ", ".join(
                name
                for name, error in (
                    ("baseline", baseline_error),
                    ("candidate", candidate_error),
                )
                if error is not None
            )
            issues.append(f"Benchmark execution failed for {key}: {failed_variants}.")

        baseline_rtf, baseline_source = _effective_rtf(baseline)
        candidate_rtf, candidate_source = _effective_rtf(candidate)
        rtf_source = (
            "inference_rtf"
            if baseline_source == candidate_source == "inference_rtf"
            else "processing_rtf"
        )
        if rtf_source == "processing_rtf":
            baseline_rtf = float(baseline.rtf)
            candidate_rtf = float(candidate.rtf)
        reduction = (
            0.0
            if baseline_rtf <= 0
            else (baseline_rtf - candidate_rtf) / baseline_rtf
        )
        wer_delta = (
            None
            if baseline.wer is None or candidate.wer is None
            else float(candidate.wer) - float(baseline.wer)
        )
        baseline_hallucination = _hallucination_ratio(baseline)
        candidate_hallucination = _hallucination_ratio(candidate)
        hallucination_delta = (
            None
            if baseline_hallucination is None or candidate_hallucination is None
            else candidate_hallucination - baseline_hallucination
        )
        speed_passed = reduction >= minimum_rtf_reduction
        wer_passed = None if wer_delta is None else wer_delta <= maximum_wer_delta
        hallucination_passed = (
            None
            if hallucination_delta is None
            else hallucination_delta <= maximum_hallucination_ratio_delta
        )
        execution_succeeded = baseline_error is None and candidate_error is None
        quality_available = (
            execution_succeeded
            and wer_passed is not None
            and hallucination_passed is not None
        )
        pair_passed = (
            execution_succeeded
            and speed_passed
            and quality_available
            and bool(wer_passed)
            and bool(hallucination_passed)
        )
        pairs.append(
            CpuFastPathGatePair(
                key=key,
                baseline_case=baseline.name,
                candidate_case=candidate.name,
                baseline_rtf=round(baseline_rtf, 6),
                candidate_rtf=round(candidate_rtf, 6),
                rtf_source=rtf_source,
                rtf_reduction=round(reduction, 6),
                wer_delta=None if wer_delta is None else round(wer_delta, 6),
                hallucination_ratio_delta=(
                    None if hallucination_delta is None else round(hallucination_delta, 6)
                ),
                baseline_chunk_count=_chunk_count(baseline),
                candidate_chunk_count=_chunk_count(candidate),
                speed_passed=speed_passed,
                wer_passed=wer_passed,
                hallucination_passed=hallucination_passed,
                quality_evidence_available=quality_available,
                passed=pair_passed,
            )
        )

    if not pairs:
        issues.append("No complete CPU fast-path benchmark pairs were found.")
    if any(not pair.quality_evidence_available for pair in pairs):
        issues.append("WER/hallucination evidence is incomplete; run with --reference.")
    ready = bool(pairs) and all(pair.quality_evidence_available for pair in pairs)
    return CpuFastPathGateReport(
        policy_version="cpu-fast-path-gate-v1",
        minimum_rtf_reduction=minimum_rtf_reduction,
        maximum_wer_delta=maximum_wer_delta,
        maximum_hallucination_ratio_delta=maximum_hallucination_ratio_delta,
        pairs=tuple(pairs),
        ready=ready,
        passed=ready and all(pair.passed for pair in pairs),
        issues=tuple(issues),
    )


def _effective_rtf(case: Any) -> tuple[float, str]:
    if case.inference_seconds is not None and float(case.audio_duration_seconds) > 0:
        return (
            float(case.inference_seconds) / float(case.audio_duration_seconds),
            "inference_rtf",
        )
    return float(case.rtf), "processing_rtf"


def _case_error(case: Any) -> str | None:
    details = case.details if isinstance(getattr(case, "details", None), dict) else {}
    error = details.get("error")
    return None if error is None else str(error)


def _hallucination_ratio(case: Any) -> float | None:
    details = case.details if isinstance(case.details, dict) else {}
    summary = details.get("quality_summary", {})
    if not isinstance(summary, dict) or summary.get("hallucination_ratio") is None:
        return None
    return float(summary["hallucination_ratio"])


def _chunk_count(case: Any) -> int | None:
    details = case.details if isinstance(case.details, dict) else {}
    metrics = details.get("pipeline_metrics", {})
    if not isinstance(metrics, dict) or metrics.get("chunk_count") is None:
        return None
    return int(metrics["chunk_count"])
