from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class InteractionEstimate:
    first_component: str
    second_component: str
    joint_drop_points: float
    separate_drop_points: float
    ratio: float
    sub_additive: bool
    joint_drop_interval: tuple[float, float]


def drop_points(full_value: float, ablated_value: float) -> float:
    return float((full_value - ablated_value) * 100.0)


def interaction_ratio(
    joint_drop_points_value: float,
    separate_drops_points: tuple[float, ...],
) -> float:
    total = float(sum(abs(value) for value in separate_drops_points))
    if total <= 0.0:
        raise ValueError("the separate drops must sum to a positive quantity")
    return float(abs(joint_drop_points_value)) / total


def sum_of_drops_standard_deviation(
    single_drop_standard_deviation: float,
    drop_count: int,
    implied_correlation: float,
) -> float:
    if not 0.0 <= implied_correlation <= 1.0:
        raise ValueError("the implied correlation must lie in [0, 1]")
    variance = drop_count + drop_count * (drop_count - 1) * implied_correlation
    return float(single_drop_standard_deviation * np.sqrt(variance))


def implied_correlation_from_sum(
    single_drop_standard_deviation: float,
    sum_standard_deviation: float,
    drop_count: int,
) -> float:
    if drop_count < 2:
        raise ValueError("a correlation is only defined for two or more drops")
    target = (sum_standard_deviation / single_drop_standard_deviation) ** 2
    correlation = (target - drop_count) / (drop_count * (drop_count - 1))
    return float(np.clip(correlation, 0.0, 1.0))


def ratio_uncertainty(
    numerator: float,
    denominator: float,
    numerator_standard_deviation: float,
    denominator_standard_deviation: float,
) -> float:
    if abs(denominator) < 1e-12:
        raise ValueError("the denominator must be non-zero")
    first = (numerator_standard_deviation / denominator) ** 2
    second = (numerator * denominator_standard_deviation / denominator**2) ** 2
    return float(np.sqrt(first + second))


def coverage_ratio(
    numerator_points: float,
    denominator_points: float,
    numerator_standard_deviation: float | None = None,
    denominator_standard_deviation: float | None = None,
) -> tuple[float, float | None]:
    ratio = numerator_points / denominator_points
    if numerator_standard_deviation is None or denominator_standard_deviation is None:
        return ratio, None
    return ratio, ratio_uncertainty(
        numerator_points, denominator_points, numerator_standard_deviation, denominator_standard_deviation
    )


def uncertainty_exceeds_estimate(estimate: float, standard_deviation: float) -> bool:
    return bool(abs(standard_deviation) >= abs(estimate))


def sub_additivity_bound_from_construction(total_drop: float, maximum_subset_drop: float) -> float:
    if maximum_subset_drop <= 0.0:
        raise ValueError("the maximum subset drop must be positive")
    return float(total_drop / maximum_subset_drop)


def interaction_estimate(
    first_component: str,
    second_component: str,
    joint_drop: float,
    first_drop: float,
    second_drop: float,
    joint_interval: tuple[float, float] = (float("nan"), float("nan")),
) -> InteractionEstimate:
    ratio = interaction_ratio(joint_drop, (first_drop, second_drop))
    return InteractionEstimate(
        first_component=first_component,
        second_component=second_component,
        joint_drop_points=joint_drop,
        separate_drop_points=first_drop + second_drop,
        ratio=ratio,
        sub_additive=bool(ratio < 1.0),
        joint_drop_interval=joint_interval,
    )


def minimum_effect_size_floor(per_seed_standard_deviation_points: float) -> float:
    return float(per_seed_standard_deviation_points)


def numerators_within_floor(
    drops: NDArray[np.float64],
    floor: float,
) -> int:
    return int((drops <= floor).sum())
