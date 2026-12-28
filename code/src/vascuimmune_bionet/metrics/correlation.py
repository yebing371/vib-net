from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from vascuimmune_bionet.metrics.discrimination import midranks


def spearman(first: NDArray[np.float64], second: NDArray[np.float64]) -> float:
    if first.shape != second.shape:
        raise ValueError("both vectors must have the same length")
    return float(stats.spearmanr(first, second).statistic)


def pearson(first: NDArray[np.float64], second: NDArray[np.float64]) -> float:
    if first.shape != second.shape:
        raise ValueError("both vectors must have the same length")
    return float(stats.pearsonr(first, second).statistic)


def rank_transform(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return midranks(values)


def partial_correlation(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    covariates: NDArray[np.float64],
) -> float:
    design = np.column_stack([np.ones(covariates.shape[0]), covariates])
    first_residual = first - design @ np.linalg.lstsq(design, first, rcond=None)[0]
    second_residual = second - design @ np.linalg.lstsq(design, second, rcond=None)[0]
    return pearson(first_residual, second_residual)


def spearman_interval(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, float, float]:
    point = spearman(first, second)
    rng = np.random.default_rng(seed)
    size = first.shape[0]
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = rng.integers(0, size, size=size)
        draws[index] = spearman(first[selection], second[selection])
    draws = draws[np.isfinite(draws)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return point, float(low), float(high)


def attenuation_factor(reliability_exposure: float, reliability_outcome: float) -> float:
    if reliability_exposure <= 0 or reliability_outcome <= 0:
        raise ValueError("reliabilities must be positive")
    return float(np.sqrt(reliability_exposure * reliability_outcome))
