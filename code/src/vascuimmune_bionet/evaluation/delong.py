from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats


@dataclass(frozen=True)
class PairedComparison:
    first_auc: float
    second_auc: float
    difference: float
    z_statistic: float
    p_value: float
    variance_difference: float
    covariance: float
    n_positive: int
    n_negative: int


def compute_midrank(values: NDArray[np.float64]) -> NDArray[np.float64]:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    count = values.shape[0]
    ranks = np.zeros(count, dtype=np.float64)
    index = 0
    while index < count:
        stop = index
        while stop + 1 < count and sorted_values[stop + 1] == sorted_values[index]:
            stop += 1
        ranks[index : stop + 1] = 0.5 * (index + stop) + 1.0
        index = stop + 1
    output = np.empty(count, dtype=np.float64)
    output[order] = ranks
    return output


def _placement_values(
    scores: NDArray[np.float64],
    positive_count: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    positive = scores[:, :positive_count]
    negative = scores[:, positive_count:]
    positive_ranks = np.stack([compute_midrank(row) for row in positive])
    negative_ranks = np.stack([compute_midrank(row) for row in negative])
    combined_ranks = np.stack([compute_midrank(row) for row in scores])
    return positive_ranks, negative_ranks, combined_ranks


def delong_auc_and_covariance(
    scores: NDArray[np.float64],
    positive_count: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if scores.ndim != 2:
        raise ValueError("scores arrive as model by participant")
    negative_count = scores.shape[1] - positive_count
    if positive_count <= 1 or negative_count <= 1:
        raise ValueError("both classes need more than one participant")
    positive_ranks, negative_ranks, combined_ranks = _placement_values(scores, positive_count)
    auc = (
        combined_ranks[:, :positive_count].sum(axis=1) / positive_count / negative_count
        - (positive_count + 1.0) / 2.0 / negative_count
    )
    v01 = (combined_ranks[:, :positive_count] - positive_ranks) / negative_count
    v10 = 1.0 - (combined_ranks[:, positive_count:] - negative_ranks) / positive_count
    covariance = np.cov(v01) / positive_count + np.cov(v10) / negative_count
    return auc, np.atleast_2d(covariance)


def paired_delong(
    labels: NDArray[np.int64],
    first_scores: NDArray[np.float64],
    second_scores: NDArray[np.float64],
) -> PairedComparison:
    positive = labels == 1
    negative = labels == 0
    positive_count = int(positive.sum())
    order = np.concatenate([np.nonzero(positive)[0], np.nonzero(negative)[0]])
    stacked = np.stack([first_scores[order], second_scores[order]])
    auc, covariance = delong_auc_and_covariance(stacked, positive_count)
    contrast = np.array([-1.0, 1.0])
    variance = float(contrast @ covariance @ contrast.T)
    difference = float(auc[1] - auc[0])
    z_statistic = difference / float(np.sqrt(max(variance, 1e-18)))
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z_statistic))))
    return PairedComparison(
        first_auc=float(auc[0]),
        second_auc=float(auc[1]),
        difference=difference,
        z_statistic=z_statistic,
        p_value=p_value,
        variance_difference=variance,
        covariance=float(covariance[0, 1]),
        n_positive=positive_count,
        n_negative=int(negative.sum()),
    )


def delong_variance(labels: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    positive = labels == 1
    positive_count = int(positive.sum())
    order = np.concatenate([np.nonzero(positive)[0], np.nonzero(labels == 0)[0]])
    _, covariance = delong_auc_and_covariance(scores[order].reshape(1, -1), positive_count)
    return float(covariance[0, 0])


def minimum_detectable_difference(
    positive_count: int,
    negative_count: int,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    if positive_count <= 0 or negative_count <= 0:
        raise ValueError("both class counts must be positive")
    variance_null = (positive_count + negative_count + 1.0) / (12.0 * positive_count * negative_count)
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_power = float(stats.norm.ppf(power))
    return float((z_alpha + z_power) * np.sqrt(2.0 * variance_null))
