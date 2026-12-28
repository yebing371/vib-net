from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TransportResult:
    internal_auroc: float
    transported_auroc: float
    cost_points: float
    named_shift: str


def transport_cost(internal_auroc: float, transported_auroc: float) -> float:
    return float((internal_auroc - transported_auroc) * 100.0)


def transport_result(
    internal_auroc: float,
    transported_auroc: float,
    named_shift: str,
) -> TransportResult:
    return TransportResult(
        internal_auroc=internal_auroc,
        transported_auroc=transported_auroc,
        cost_points=transport_cost(internal_auroc, transported_auroc),
        named_shift=named_shift,
    )


def external_delta(value: float, published_reference: float) -> float:
    return float((value - published_reference) * 100.0)


def tied_rows(
    first: float,
    second: float,
    interval: tuple[float, float],
) -> bool:
    return bool(interval[0] <= 0.0 <= interval[1] or abs(first - second) < 1e-12)


def per_centre_spread(values: NDArray[np.float64]) -> float:
    return float(values.max() - values.min())


def is_monotone(values: NDArray[np.float64]) -> bool:
    differences = np.diff(values)
    return bool(np.all(differences >= 0.0) or np.all(differences <= 0.0))


def within_resource_variation(values: NDArray[np.float64]) -> float:
    return float(values.std(ddof=1))


def external_variation_exceeds_internal(
    external_costs: NDArray[np.float64],
    internal_costs: NDArray[np.float64],
) -> bool:
    return bool(np.abs(external_costs).max() >= np.abs(internal_costs).max())


def transport_significance(
    interval: tuple[float, float],
) -> bool:
    return bool(interval[0] > 0.0 or interval[1] < 0.0)


def transport_summary(rows: tuple[TransportResult, ...]) -> dict[str, float]:
    costs = np.array([row.cost_points for row in rows], dtype=np.float64)
    return {
        "row_count": float(len(rows)),
        "maximum_cost_points": float(np.abs(costs).max()),
        "minimum_cost_points": float(np.abs(costs).min()),
        "mean_cost_points": float(costs.mean()),
    }
