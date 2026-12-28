from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vascuimmune_bionet.data.reliability import intraclass_correlation_2_1

COEFFICIENT_OF_REPEATABILITY_FACTOR = 2.77


def cohens_kappa(first: NDArray[np.int64], second: NDArray[np.int64]) -> float:
    if first.shape != second.shape:
        raise ValueError("both rating vectors must be aligned")
    categories = sorted({int(value) for value in np.concatenate([first, second])})
    index = {value: position for position, value in enumerate(categories)}
    matrix = np.zeros((len(categories), len(categories)), dtype=np.float64)
    for left, right in zip(first, second, strict=True):
        matrix[index[int(left)], index[int(right)]] += 1.0
    total = matrix.sum()
    if total == 0:
        raise ValueError("ratings must not be empty")
    observed = float(np.trace(matrix) / total)
    row = matrix.sum(axis=1) / total
    column = matrix.sum(axis=0) / total
    expected = float((row * column).sum())
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(observed - 1.0) < 1e-12 else 0.0
    return (observed - expected) / (1.0 - expected)


def rank_per_participant(values: NDArray[np.float64]) -> NDArray[np.int64]:
    order = np.argsort(-values)
    ranks = np.empty_like(order, dtype=np.int64)
    ranks[order] = np.arange(values.shape[0], dtype=np.int64)
    return ranks + 1


def territory_rank_matrix(
    shares: NDArray[np.float64],
) -> NDArray[np.int64]:
    if shares.ndim != 2:
        raise ValueError("shares arrive as participant by territory")
    return np.stack([rank_per_participant(row) for row in shares], axis=0)


def between_method_kappa(
    first_shares: NDArray[np.float64],
    second_shares: NDArray[np.float64],
) -> float:
    if first_shares.shape != second_shares.shape:
        raise ValueError("both attribution methods must score the same participants and territories")
    first_ranks = territory_rank_matrix(first_shares)
    second_ranks = territory_rank_matrix(second_shares)
    return cohens_kappa(first_ranks.reshape(-1), second_ranks.reshape(-1))


def coefficient_of_repeatability(within_subject_standard_deviation: float) -> float:
    return COEFFICIENT_OF_REPEATABILITY_FACTOR * within_subject_standard_deviation


def limits_of_agreement(
    differences: NDArray[np.float64],
    multiplier: float = 1.96,
) -> tuple[float, float]:
    mean = float(differences.mean())
    spread = float(differences.std(ddof=1))
    return mean - multiplier * spread, mean + multiplier * spread


def intraclass_correlation(ratings: NDArray[np.float64]) -> float:
    return intraclass_correlation_2_1(ratings)


def observed_change_over_window(rate_um_per_year: float, years: float) -> float:
    return abs(rate_um_per_year) * years


def repeatability_ratio(coefficient: float, observed_change: float) -> float:
    if observed_change <= 0:
        raise ValueError("observed change must be positive")
    return coefficient / observed_change


def analysis_of_repeatability(measurements: NDArray[np.float64]) -> dict[str, float]:
    replicate_count = measurements.shape[1]
    subject_means = measurements.mean(axis=1)
    grand_mean = float(measurements.mean())
    within = measurements - subject_means[:, None]
    between = subject_means - grand_mean
    total = measurements.shape[0] * replicate_count - 1
    within_sum = float((within**2).sum())
    between_sum = float(replicate_count * (between**2).sum())
    within_degrees = measurements.shape[0] * (replicate_count - 1)
    between_degrees = measurements.shape[0] - 1
    within_variance = within_sum / max(within_degrees, 1)
    between_variance = max(between_sum / max(between_degrees, 1) - within_variance, 0.0) / replicate_count
    reliability = between_variance / max(between_variance + within_variance, 1e-12)
    return {
        "within_subject_standard_deviation": float(np.sqrt(within_variance)),
        "between_subject_variance": float(between_variance),
        "reliability": float(reliability),
        "coefficient_of_repeatability": coefficient_of_repeatability(float(np.sqrt(within_variance))),
        "total": float(total),
    }
