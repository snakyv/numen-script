from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from statistics import fmean
from typing import Any


class PairedVerdict(StrEnum):
    IMPROVED = "improved"
    NON_INFERIOR = "non_inferior"
    REGRESSED = "regressed"
    INCONCLUSIVE = "inconclusive"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass(frozen=True, slots=True)
class PairedObservation:
    sample_id: str
    baseline: float
    candidate: float
    block_id: str | None = None

    @property
    def delta(self) -> float:
        return self.candidate - self.baseline


@dataclass(frozen=True, slots=True)
class PairedMetricComparison:
    metric: str
    n_pairs: int
    block_count: int
    baseline: float | None
    candidate: float | None
    delta: float | None
    ci_low: float | None
    ci_high: float | None
    confidence_level: float
    margin: float
    higher_is_better: bool
    verdict: PairedVerdict
    seed: int
    resamples: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["verdict"] = self.verdict.value
        return payload


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("A quantile requires at least one value.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = min(1.0, max(0.0, probability)) * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def _validate_observations(
    observations: Iterable[PairedObservation],
) -> tuple[PairedObservation, ...]:
    values = tuple(observations)
    seen: set[str] = set()
    for item in values:
        if not item.sample_id or item.sample_id in seen:
            raise ValueError("Paired observations require unique non-empty sample_id values.")
        seen.add(item.sample_id)
        if not math.isfinite(item.baseline) or not math.isfinite(item.candidate):
            raise ValueError(f"Non-finite paired value for sample {item.sample_id!r}.")
    return values


def _contiguous_blocks(
    observations: tuple[PairedObservation, ...],
    block_size: int,
) -> tuple[tuple[PairedObservation, ...], ...]:
    explicit: dict[str, list[PairedObservation]] = defaultdict(list)
    ungrouped: list[PairedObservation] = []
    for item in observations:
        if item.block_id:
            explicit[item.block_id].append(item)
        else:
            ungrouped.append(item)
    blocks: list[tuple[PairedObservation, ...]] = [tuple(explicit[key]) for key in sorted(explicit)]
    size = max(1, int(block_size))
    blocks.extend(tuple(ungrouped[index : index + size]) for index in range(0, len(ungrouped), size))
    return tuple(block for block in blocks if block)


def paired_block_bootstrap(
    observations: Iterable[PairedObservation],
    *,
    metric: str,
    resamples: int = 10_000,
    seed: int = 20_260_720,
    confidence_level: float = 0.95,
    margin: float = 0.0,
    higher_is_better: bool = False,
    block_size: int = 1,
) -> PairedMetricComparison:
    """Estimate a paired macro delta while resampling whole correlation blocks.

    An explicit ``block_id`` keeps all observations from one recording/session
    together.  Observations without a block ID are grouped into deterministic,
    contiguous blocks of ``block_size`` after the caller's ordering.
    """

    values = _validate_observations(observations)
    if resamples <= 0:
        raise ValueError("resamples must be a positive integer.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be strictly between 0 and 1.")
    if margin < 0.0 or not math.isfinite(margin):
        raise ValueError("margin must be a finite non-negative number.")
    if not values:
        return PairedMetricComparison(
            metric=metric,
            n_pairs=0,
            block_count=0,
            baseline=None,
            candidate=None,
            delta=None,
            ci_low=None,
            ci_high=None,
            confidence_level=confidence_level,
            margin=margin,
            higher_is_better=higher_is_better,
            verdict=PairedVerdict.INSUFFICIENT_DATA,
            seed=seed,
            resamples=resamples,
        )

    blocks = _contiguous_blocks(values, block_size)
    baseline = fmean(item.baseline for item in values)
    candidate = fmean(item.candidate for item in values)
    point_delta = candidate - baseline
    if len(values) < 2 or len(blocks) < 2:
        return PairedMetricComparison(
            metric=metric,
            n_pairs=len(values),
            block_count=len(blocks),
            baseline=baseline,
            candidate=candidate,
            delta=point_delta,
            ci_low=None,
            ci_high=None,
            confidence_level=confidence_level,
            margin=margin,
            higher_is_better=higher_is_better,
            verdict=PairedVerdict.INSUFFICIENT_DATA,
            seed=seed,
            resamples=resamples,
        )

    generator = random.Random(seed)
    estimates: list[float] = []
    for _ in range(resamples):
        sampled: list[PairedObservation] = []
        for _block_index in range(len(blocks)):
            sampled.extend(blocks[generator.randrange(len(blocks))])
        estimates.append(fmean(item.delta for item in sampled))
    estimates.sort()
    alpha = (1.0 - confidence_level) / 2.0
    ci_low = _quantile(estimates, alpha)
    ci_high = _quantile(estimates, 1.0 - alpha)

    if higher_is_better:
        if ci_low > 0.0:
            verdict = PairedVerdict.IMPROVED
        elif ci_high < -margin:
            verdict = PairedVerdict.REGRESSED
        elif ci_low >= -margin:
            verdict = PairedVerdict.NON_INFERIOR
        else:
            verdict = PairedVerdict.INCONCLUSIVE
    elif ci_high < 0.0:
        verdict = PairedVerdict.IMPROVED
    elif ci_low > margin:
        verdict = PairedVerdict.REGRESSED
    elif ci_high <= margin:
        verdict = PairedVerdict.NON_INFERIOR
    else:
        verdict = PairedVerdict.INCONCLUSIVE

    return PairedMetricComparison(
        metric=metric,
        n_pairs=len(values),
        block_count=len(blocks),
        baseline=baseline,
        candidate=candidate,
        delta=point_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        margin=margin,
        higher_is_better=higher_is_better,
        verdict=verdict,
        seed=seed,
        resamples=resamples,
    )


__all__ = [
    "PairedMetricComparison",
    "PairedObservation",
    "PairedVerdict",
    "paired_block_bootstrap",
]
