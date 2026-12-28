from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import stats

from vascuimmune_bionet.data.schema import Interval, ReliabilityEstimate


@dataclass(frozen=True)
class DisattenuationCeiling:
    observed: float
    ceiling: float
    interval: Interval
    attainable_fraction: float
    reliability: float


def intraclass_correlation_2_1(ratings: NDArray[np.float64]) -> float:
    if ratings.ndim != 2 or ratings.shape[1] != 2:
        raise ValueError("ICC(2,1) is defined here for exactly two preparations")
    subject_count, rater_count = ratings.shape
    grand_mean = float(ratings.mean())
    subject_means = ratings.mean(axis=1)
    rater_means = ratings.mean(axis=0)
    mean_square_subject = float(
        rater_count * ((subject_means - grand_mean) ** 2).sum() / max(subject_count - 1, 1)
    )
    mean_square_rater = float(
        subject_count * ((rater_means - grand_mean) ** 2).sum() / max(rater_count - 1, 1)
    )
    residual = ratings - subject_means[:, None] - rater_means[None, :] + grand_mean
    mean_square_error = float((residual**2).sum() / max((subject_count - 1) * (rater_count - 1), 1))
    denominator = (
        mean_square_subject
        + (rater_count - 1) * mean_square_error
        + rater_count * (mean_square_rater - mean_square_error) / max(subject_count, 1)
    )
    if denominator <= 1e-12:
        return 0.0
    return float(np.clip((mean_square_subject - mean_square_error) / denominator, 0.0, 1.0))


def bootstrap_agreement(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, float, Interval, Interval]:
    coefficient, _ = stats.spearmanr(first, second)
    icc = intraclass_correlation_2_1(np.stack([first, second], axis=1))
    rng = np.random.default_rng(seed)
    size = first.shape[0]
    rho_draws = np.empty(resamples, dtype=np.float64)
    icc_draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = rng.integers(0, size, size=size)
        rho_draws[index] = stats.spearmanr(first[selection], second[selection]).statistic
        icc_draws[index] = intraclass_correlation_2_1(np.stack([first[selection], second[selection]], axis=1))
    rho_draws = rho_draws[np.isfinite(rho_draws)]
    icc_draws = icc_draws[np.isfinite(icc_draws)]
    rho_interval = (
        Interval(*np.quantile(rho_draws, [0.025, 0.975]))
        if rho_draws.size
        else Interval(float("nan"), float("nan"))
    )
    icc_interval = (
        Interval(*np.quantile(icc_draws, [0.025, 0.975]))
        if icc_draws.size
        else Interval(float("nan"), float("nan"))
    )
    return float(coefficient), icc, rho_interval, icc_interval


def estimate_preparation_agreement(
    mononuclear_scores: NDArray[np.float64],
    purified_scores: NDArray[np.float64],
    resamples: int = 1000,
    seed: int = 7,
) -> ReliabilityEstimate:
    if mononuclear_scores.shape != purified_scores.shape:
        raise ValueError("both preparations must be scored on the same participants")
    coefficient, icc, rho_interval, icc_interval = bootstrap_agreement(
        mononuclear_scores, purified_scores, resamples, seed
    )
    return ReliabilityEstimate(
        spearman_rho=coefficient,
        intraclass_correlation=icc,
        n_participants=int(mononuclear_scores.shape[0]),
        spearman_interval=rho_interval,
        icc_interval=icc_interval,
    )


def disattenuate_discrimination(
    observed: float,
    reliability: float,
    observed_interval: Interval | None = None,
) -> DisattenuationCeiling:
    if not 0.0 < reliability <= 1.0:
        raise ValueError("reliability must lie in (0, 1]")
    ceiling = 0.5 + (observed - 0.5) / float(np.sqrt(reliability))
    if observed_interval is not None:
        interval = Interval(
            lower=0.5 + (observed_interval.lower - 0.5) / float(np.sqrt(reliability)),
            upper=0.5 + (observed_interval.upper - 0.5) / float(np.sqrt(reliability)),
        )
    else:
        interval = Interval(lower=float("nan"), upper=float("nan"))
    attainable = 0.0 if abs(ceiling - 0.5) < 1e-12 else (observed - 0.5) / (ceiling - 0.5)
    return DisattenuationCeiling(
        observed=observed,
        ceiling=ceiling,
        interval=interval,
        attainable_fraction=attainable,
        reliability=reliability,
    )


def agreement_weight_matrix(
    per_participant_agreement: NDArray[np.float64],
    has_both_preparations: NDArray[np.bool_],
    pooled_agreement: float,
    floor: float = 0.0,
) -> torch.Tensor:
    if per_participant_agreement.shape != has_both_preparations.shape:
        raise ValueError("agreement and availability masks must be aligned")
    weights = np.where(
        has_both_preparations,
        np.clip(per_participant_agreement, floor, 1.0),
        float(pooled_agreement),
    )
    return torch.from_numpy(np.ascontiguousarray(weights)).to(torch.float32)


def participant_agreement(
    mononuclear_scores: NDArray[np.float64],
    purified_scores: NDArray[np.float64],
) -> NDArray[np.float64]:
    if mononuclear_scores.shape != purified_scores.shape:
        raise ValueError("both preparations must be aligned")
    scale = np.maximum(np.abs(mononuclear_scores) + np.abs(purified_scores), 1e-8)
    discrepancy = np.abs(mononuclear_scores - purified_scores) / scale
    return cast(NDArray[np.float64], np.asarray(np.clip(1.0 - discrepancy, 0.0, 1.0), dtype=np.float64))


def available_discrimination_fraction(observed: float, ceiling: float) -> float:
    return (observed - 0.5) / (ceiling - 0.5)


def weight_summary(weights: torch.Tensor) -> dict[str, float]:
    return {
        "mean": float(weights.mean().item()),
        "standard_deviation": float(weights.std(unbiased=True).item()) if weights.numel() > 1 else 0.0,
        "minimum": float(weights.min().item()),
        "maximum": float(weights.max().item()),
        "effective_sample_size": float(
            weights.sum().item() ** 2 / weights.pow(2).sum().clamp_min(1e-12).item()
        ),
    }
