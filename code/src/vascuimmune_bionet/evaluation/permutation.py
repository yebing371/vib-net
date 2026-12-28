from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vascuimmune_bionet.metrics.discrimination import auroc


@dataclass(frozen=True)
class PermutationNull:
    centre: float
    standard_deviation: float
    interval: tuple[float, float]
    resamples: int
    minimum_attainable_p: float
    observed: float
    empirical_p: float
    design_fixed_standard_deviation: float
    interval_lower: float
    interval_upper: float


def design_fixed_null_standard_deviation(positive_count: int, negative_count: int) -> float:
    if positive_count <= 0 or negative_count <= 0:
        raise ValueError("both class counts must be positive")
    total = positive_count + negative_count
    return float(np.sqrt((total + 1.0) / (12.0 * positive_count * negative_count)))


def minimum_attainable_p(resamples: int) -> float:
    return 1.0 / (resamples + 1.0)


def permuted_pairing_null(
    labels: NDArray[np.int64],
    scores: NDArray[np.float64],
    resamples: int = 1000,
    seed: int = 7,
) -> PermutationNull:
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        permutation = rng.permutation(labels.shape[0])
        draws[index] = auroc(labels, scores[permutation])
    centre = float(draws.mean())
    spread = float(draws.std(ddof=1))
    lower, upper = np.quantile(draws, [0.025, 0.975])
    observed = auroc(labels, scores)
    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())
    exceedances = int((draws >= observed).sum())
    return PermutationNull(
        centre=centre,
        standard_deviation=spread,
        interval=(float(lower), float(upper)),
        resamples=resamples,
        minimum_attainable_p=minimum_attainable_p(resamples),
        observed=observed,
        empirical_p=max((exceedances + 1.0) / (resamples + 1.0), minimum_attainable_p(resamples)),
        design_fixed_standard_deviation=design_fixed_null_standard_deviation(positive_count, negative_count),
        interval_lower=centre - 1.96 * design_fixed_null_standard_deviation(positive_count, negative_count),
        interval_upper=centre + 1.96 * design_fixed_null_standard_deviation(positive_count, negative_count),
    )


def age_matched_permutation(
    labels: NDArray[np.int64],
    scores: NDArray[np.float64],
    ages: NDArray[np.float64],
    stratum_edges: NDArray[np.float64] | None = None,
    resamples: int = 1000,
    seed: int = 7,
) -> PermutationNull:
    edges = stratum_edges if stratum_edges is not None else np.quantile(ages, [0.25, 0.5, 0.75])
    strata = np.digitize(ages, edges)
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        permuted = labels.copy()
        for stratum in np.unique(strata):
            selection = np.nonzero(strata == stratum)[0]
            permuted[selection] = labels[selection][rng.permutation(selection.shape[0])]
        draws[index] = auroc(permuted, scores)
    centre = float(draws.mean())
    lower, upper = np.quantile(draws, [0.025, 0.975])
    observed = auroc(labels, scores)
    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())
    exceedances = int((draws >= observed).sum())
    return PermutationNull(
        centre=centre,
        standard_deviation=float(draws.std(ddof=1)),
        interval=(float(lower), float(upper)),
        resamples=resamples,
        minimum_attainable_p=minimum_attainable_p(resamples),
        observed=observed,
        empirical_p=max((exceedances + 1.0) / (resamples + 1.0), minimum_attainable_p(resamples)),
        design_fixed_standard_deviation=design_fixed_null_standard_deviation(positive_count, negative_count),
        interval_lower=centre - 1.96 * design_fixed_null_standard_deviation(positive_count, negative_count),
        interval_upper=centre + 1.96 * design_fixed_null_standard_deviation(positive_count, negative_count),
    )


def centre_within_criterion(
    centre: float,
    lower: float = 0.48,
    upper: float = 0.52,
) -> bool:
    return bool(lower <= centre <= upper)


def exceeds_interval(observed: float, interval: tuple[float, float]) -> float:
    return float((observed - max(interval)) * 100.0)


def cross_platform_concordance_cost(internal: float, second_platform: float) -> float:
    return float((internal - second_platform) * 100.0)
