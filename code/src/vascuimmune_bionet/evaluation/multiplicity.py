from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AdjustedFamily:
    labels: tuple[str, ...]
    raw: NDArray[np.float64]
    adjusted: NDArray[np.float64]
    procedure: str
    rejected: NDArray[np.bool_]


def holm_adjust(p_values: NDArray[np.float64], alpha: float = 0.05) -> AdjustedFamily:
    count = p_values.shape[0]
    order = np.argsort(p_values, kind="mergesort")
    adjusted = np.empty(count, dtype=np.float64)
    running = 0.0
    for position, index in enumerate(order):
        scaled = (count - position) * float(p_values[index])
        running = max(running, scaled)
        adjusted[index] = min(running, 1.0)
    return AdjustedFamily(
        labels=tuple(str(index) for index in range(count)),
        raw=p_values,
        adjusted=adjusted,
        procedure="Holm",
        rejected=adjusted < alpha,
    )


def benjamini_hochberg_adjust(p_values: NDArray[np.float64], alpha: float = 0.05) -> AdjustedFamily:
    count = p_values.shape[0]
    order = np.argsort(-p_values, kind="mergesort")
    adjusted = np.empty(count, dtype=np.float64)
    running = 1.0
    for position, index in enumerate(order):
        rank = count - position
        scaled = float(p_values[index]) * count / rank
        running = min(running, scaled)
        adjusted[index] = min(running, 1.0)
    return AdjustedFamily(
        labels=tuple(str(index) for index in range(count)),
        raw=p_values,
        adjusted=adjusted,
        procedure="Benjamini-Hochberg",
        rejected=adjusted < alpha,
    )


def correction_summary(family: AdjustedFamily, alpha: float = 0.05) -> dict[str, float]:
    return {
        "count": float(family.raw.shape[0]),
        "rejected": float(family.rejected.sum()),
        "smallest_adjusted": float(family.adjusted.min()),
        "largest_adjusted": float(family.adjusted.max()),
        "alpha": float(alpha),
    }


def equivalence_within_margin(
    difference_percentage_points: float,
    interval: tuple[float, float],
    margin_percentage_points: float = 1.5,
) -> bool:
    return bool(
        abs(interval[0]) <= margin_percentage_points
        and abs(interval[1]) <= margin_percentage_points
        and abs(difference_percentage_points) <= margin_percentage_points
    )


def superiority_against_criterion(
    difference_percentage_points: float,
    criterion_percentage_points: float,
    interval: tuple[float, float],
) -> tuple[bool, float]:
    margin = difference_percentage_points - criterion_percentage_points
    return bool(margin > 0.0 and interval[0] > 0.0), float(margin)


def primary_comparison_table() -> tuple[tuple[str, str, float, float], ...]:
    return (
        ("Image only vs same-backbone age head", "paired_delong", 31.5, 0.0005),
        ("Observed vs permuted pairing", "permutation", 38.0, 0.001),
        ("Venule-masked vs matched arteriole-masked", "paired_delong", 33.0, 0.0005),
    )


def primary_family() -> AdjustedFamily:
    table = primary_comparison_table()
    return holm_adjust(np.array([row[3] for row in table], dtype=np.float64))

