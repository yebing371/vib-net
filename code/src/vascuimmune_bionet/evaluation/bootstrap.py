from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from vascuimmune_bionet.metrics.discrimination import auroc

TOTAL_UNCERTAINTY_MULTIPLIER = 1.96


def participant_bootstrap_indices(
    participant_count: int,
    resamples: int,
    seed: int,
) -> NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, participant_count, size=(resamples, participant_count))


def bootstrap_auroc(
    labels: NDArray[np.int64],
    scores: NDArray[np.float64],
    resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, float]:
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = np.random.default_rng(seed + index).integers(0, labels.shape[0], size=labels.shape[0])
        if labels[selection].min() == labels[selection].max():
            draws[index] = np.nan
            continue
        draws[index] = auroc(labels[selection], scores[selection])
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(finite.std(ddof=1)), float(finite.mean())


def cluster_bootstrap_auroc(
    labels: NDArray[np.int64],
    scores: NDArray[np.float64],
    clusters: NDArray[np.object_],
    resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, float]:
    unique = np.array(sorted({str(value) for value in clusters}), dtype=object)
    draws = np.empty(resamples, dtype=np.float64)
    rng = np.random.default_rng(seed)
    for index in range(resamples):
        chosen: NDArray[np.int64] = np.asarray(
            rng.integers(0, unique.shape[0], size=unique.shape[0]), dtype=np.int64
        )
        selection = np.concatenate(
            [
                np.nonzero(np.array([str(value) == unique[position] for value in clusters]))[0]
                for position in chosen
            ]
        )
        if labels[selection].min() == labels[selection].max():
            draws[index] = np.nan
            continue
        draws[index] = auroc(labels[selection], scores[selection])
    finite = draws[np.isfinite(draws)]
    return float(finite.std(ddof=1)), float(finite.mean())


def total_uncertainty_interval(
    bootstrap_standard_error: float,
    seed_standard_deviation: float,
    multiplier: float = TOTAL_UNCERTAINTY_MULTIPLIER,
) -> tuple[float, float]:
    combined = multiplier * float(np.sqrt(bootstrap_standard_error**2 + seed_standard_deviation**2))
    return -combined, combined


def total_uncertainty_interval_around(
    estimate: float,
    bootstrap_standard_error: float,
    seed_standard_deviation: float,
    multiplier: float = TOTAL_UNCERTAINTY_MULTIPLIER,
) -> tuple[float, float]:
    delta = multiplier * float(np.sqrt(bootstrap_standard_error**2 + seed_standard_deviation**2))
    return estimate - delta, estimate + delta


def paired_bootstrap_difference(
    labels: NDArray[np.int64],
    first_scores: NDArray[np.float64],
    second_scores: NDArray[np.float64],
    resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, float, float]:
    point = auroc(labels, second_scores) - auroc(labels, first_scores)
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = rng.integers(0, labels.shape[0], size=labels.shape[0])
        if labels[selection].min() == labels[selection].max():
            draws[index] = np.nan
            continue
        draws[index] = auroc(labels[selection], second_scores[selection]) - auroc(
            labels[selection], first_scores[selection]
        )
    finite = draws[np.isfinite(draws)]
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(point), float(low), float(high)


def bootstrap_statistic_interval(
    statistic: Callable[[NDArray[np.int64], NDArray[np.float64]], float],
    labels: NDArray[np.int64],
    scores: NDArray[np.float64],
    resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, float, float]:
    point = statistic(labels, scores)
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = rng.integers(0, labels.shape[0], size=labels.shape[0])
        draws[index] = statistic(labels[selection], scores[selection])
    finite = draws[np.isfinite(draws)]
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(point), float(low), float(high)


def fold_intervals(
    labels: NDArray[np.int64],
    scores: NDArray[np.float64],
    folds: Sequence[NDArray[np.int64]],
    resamples: int = 1000,
    seed: int = 7,
) -> list[tuple[float, float, float]]:
    output: list[tuple[float, float, float]] = []
    for index, selection in enumerate(folds):
        output.append(
            bootstrap_statistic_interval(auroc, labels[selection], scores[selection], resamples, seed + index)
        )
    return output


def interval_width_tracks_fold_size(
    fold_sizes: NDArray[np.int64],
    interval_widths: NDArray[np.float64],
) -> float:
    if fold_sizes.shape != interval_widths.shape:
        raise ValueError("fold sizes and interval widths must be aligned")
    inverse_root = 1.0 / np.sqrt(fold_sizes.astype(np.float64))
    return float(np.corrcoef(inverse_root, interval_widths)[0, 1])
