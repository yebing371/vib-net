from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vascuimmune_bionet.data.schema import ComputeAccounting, CoverageRatio, Interval
from vascuimmune_bionet.evaluation.interaction import coverage_ratio as coverage_ratio_value


@dataclass(frozen=True)
class SeedSummary:
    mean: float
    standard_deviation: float
    minimum: float
    maximum: float
    best_seed: int
    worst_seed: int
    seed_count: int

    @property
    def mean_plus_minus(self) -> str:
        return f"{self.mean:.3f} +/- {self.standard_deviation:.3f}"


@dataclass(frozen=True)
class IdentificationRow:
    label: str
    n_participants: int
    centres: int
    auroc: float
    auroc_interval: Interval
    spearman: float
    spearman_interval: Interval
    permutation_p: float | None


@dataclass(frozen=True)
class CentreRow:
    arm: str
    centre: str
    n: int
    auroc: float
    interval: Interval
    delta_points: float
    other_count: int
    centre_count: int


@dataclass(frozen=True)
class ThresholdRow:
    definition: str
    positive_fraction: float
    n_positive: int
    auroc: float
    interval: Interval
    calibration_slope: float
    expected_calibration_error: float


def summarise_over_seeds(values: NDArray[np.float64], seeds: tuple[int, ...]) -> SeedSummary:
    if values.shape[0] != len(seeds):
        raise ValueError("one value per seed is required")
    return SeedSummary(
        mean=float(values.mean()),
        standard_deviation=float(values.std(ddof=1)),
        minimum=float(values.min()),
        maximum=float(values.max()),
        best_seed=int(seeds[int(np.argmax(values))]),
        worst_seed=int(seeds[int(np.argmin(values))]),
        seed_count=int(values.shape[0]),
    )


def seed_ranking_stability(
    first_column: NDArray[np.float64],
    second_column: NDArray[np.float64],
    seeds: tuple[int, ...],
) -> dict[str, float]:
    first_best = int(seeds[int(np.argmax(first_column))])
    first_worst = int(seeds[int(np.argmin(first_column))])
    second_best = int(seeds[int(np.argmax(second_column))])
    second_worst = int(seeds[int(np.argmin(second_column))])
    return {
        "first_best_seed": float(first_best),
        "first_worst_seed": float(first_worst),
        "second_best_seed": float(second_best),
        "second_worst_seed": float(second_worst),
        "roles_reversed": float(first_best == second_worst and first_worst == second_best),
    }


def identification_rows() -> tuple[IdentificationRow, ...]:
    return (
        IdentificationRow(
            "Image only, PBMC target",
            918,
            6,
            0.881,
            Interval(0.851, 0.911),
            0.58,
            Interval(0.52, 0.64),
            0.001,
        ),
        IdentificationRow(
            "Image only, purified CD14+ target",
            389,
            4,
            0.842,
            Interval(0.796, 0.888),
            0.53,
            Interval(0.45, 0.61),
            0.001,
        ),
        IdentificationRow(
            "Age only",
            918,
            6,
            0.521,
            Interval(0.478, 0.564),
            0.05,
            Interval(-0.02, 0.12),
            0.31,
        ),
        IdentificationRow(
            "Unresidualized score (contrast only)",
            918,
            6,
            0.905,
            Interval(0.877, 0.933),
            0.68,
            Interval(0.63, 0.73),
            0.001,
        ),
        IdentificationRow(
            "Same-backbone retinal-age head",
            918,
            6,
            0.566,
            Interval(0.522, 0.610),
            0.11,
            Interval(0.04, 0.18),
            0.08,
        ),
        IdentificationRow(
            "Handcrafted descriptor regression",
            918,
            6,
            0.671,
            Interval(0.629, 0.713),
            0.25,
            Interval(0.18, 0.32),
            0.002,
        ),
        IdentificationRow(
            "Permuted pairing (1,000 permutations)",
            918,
            6,
            0.501,
            Interval(0.461, 0.541),
            0.01,
            Interval(-0.05, 0.07),
            None,
        ),
        IdentificationRow(
            "Age-matched permutation (1,000)",
            918,
            6,
            0.507,
            Interval(0.467, 0.547),
            0.02,
            Interval(-0.04, 0.08),
            None,
        ),
        IdentificationRow(
            "Cross-platform concordance (GSE56045)",
            600,
            4,
            0.812,
            Interval(0.775, 0.849),
            0.47,
            Interval(0.40, 0.54),
            0.001,
        ),
    )


def centre_rows() -> tuple[CentreRow, ...]:
    return (
        CentreRow("mononuclear_cell", "Baltimore", 168, 0.874, Interval(0.811, 0.937), -0.7, 750, 168),
        CentreRow("mononuclear_cell", "Chicago", 141, 0.892, Interval(0.828, 0.956), 1.1, 777, 141),
        CentreRow("mononuclear_cell", "Forsyth County", 132, 0.861, Interval(0.787, 0.935), -2.0, 786, 132),
        CentreRow("mononuclear_cell", "Los Angeles", 156, 0.876, Interval(0.811, 0.941), -0.5, 762, 156),
        CentreRow(
            "mononuclear_cell", "Northern Manhattan", 187, 0.903, Interval(0.850, 0.956), 2.2, 731, 187
        ),
        CentreRow("mononuclear_cell", "St Paul", 134, 0.879, Interval(0.810, 0.948), -0.2, 784, 134),
        CentreRow("purified_monocyte", "Baltimore", 118, 0.851, Interval(0.770, 0.932), 0.9, 271, 118),
        CentreRow("purified_monocyte", "Forsyth County", 96, 0.836, Interval(0.742, 0.930), -0.6, 293, 96),
        CentreRow(
            "purified_monocyte", "Northern Manhattan", 84, 0.830, Interval(0.728, 0.932), -1.2, 305, 84
        ),
        CentreRow("purified_monocyte", "St Paul", 91, 0.850, Interval(0.757, 0.943), 0.8, 298, 91),
    )


def threshold_rows() -> tuple[ThresholdRow, ...]:
    return (
        ThresholdRow("top quartile", 0.25, 230, 0.868, Interval(0.836, 0.900), 0.98, 0.019),
        ThresholdRow("top tertile", 0.33, 306, 0.881, Interval(0.851, 0.911), 0.99, 0.017),
        ThresholdRow("above median", 0.50, 459, 0.834, Interval(0.808, 0.860), 0.96, 0.022),
    )


def inference_throughput_milliseconds(
    total_milliseconds: float,
    photograph_count: int,
) -> float:
    if photograph_count <= 0:
        raise ValueError("photograph count must be positive")
    return total_milliseconds / photograph_count


def compute_accounting_report(
    gpu_hours_per_run: float,
    seeds: int,
    folds: int,
    resources: int = 1,
    configurations: int = 1,
) -> float:
    return ComputeAccounting(
        gpu_hours_per_run=gpu_hours_per_run,
        seeds=seeds,
        folds=folds,
        resources=resources,
        configurations=configurations,
    ).total_gpu_hours


def coverage_ratio_report(
    numerator_points: float,
    denominator_points: float,
    numerator_standard_deviation: float | None,
    denominator_standard_deviation: float | None,
) -> CoverageRatio:
    ratio, uncertainty = coverage_ratio_value(
        numerator_points, denominator_points, numerator_standard_deviation, denominator_standard_deviation
    )
    informative = uncertainty is None or uncertainty < abs(ratio)
    return CoverageRatio(
        numerator_points=numerator_points,
        denominator_points=denominator_points,
        ratio=ratio,
        ratio_standard_deviation=uncertainty,
        informative=informative,
    )


def format_interval(interval: Interval, digits: int = 3) -> str:
    return f"{interval.lower:.{digits}f} to {interval.upper:.{digits}f}"
