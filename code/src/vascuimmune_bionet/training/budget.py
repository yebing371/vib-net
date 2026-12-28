from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BudgetRow:
    model_family: str
    hyperparameter_source: str
    configurations: int
    gpu_hours_per_run: float
    optimizer: str
    schedule: str
    epochs: int
    is_baseline: bool
    is_equal_budget: bool = False


def build_budget_table() -> tuple[BudgetRow, ...]:
    return (
        BudgetRow(
            "VascuImmune-BioNet",
            "grid search on validation folds",
            24,
            38.0,
            "AdamW",
            "cosine",
            40,
            False,
        ),
        BudgetRow(
            "Foundation model, linear probe",
            "original publication",
            18,
            9.0,
            "AdamW",
            "constant",
            30,
            True,
        ),
        BudgetRow(
            "Foundation model, fine-tuned",
            "original publication + grid",
            22,
            31.0,
            "AdamW",
            "cosine",
            40,
            True,
        ),
        BudgetRow(
            "Domain foundation model",
            "original publication + grid",
            22,
            33.0,
            "AdamW",
            "cosine",
            40,
            True,
        ),
        BudgetRow(
            "Compute-light foundation model",
            "original publication",
            20,
            4.0,
            "AdamW",
            "cosine",
            30,
            True,
        ),
        BudgetRow(
            "Equal-budget vessel-graph fusion",
            "matched to the proposed grid",
            24,
            34.0,
            "AdamW",
            "cosine",
            40,
            True,
            True,
        ),
        BudgetRow(
            "Same-backbone retinal-age head",
            "matched to the proposed grid",
            20,
            26.0,
            "AdamW",
            "cosine",
            40,
            True,
        ),
    )


def proposed_rows(table: tuple[BudgetRow, ...]) -> tuple[BudgetRow, ...]:
    return tuple(row for row in table if not row.is_baseline)


def baseline_rows(table: tuple[BudgetRow, ...]) -> tuple[BudgetRow, ...]:
    return tuple(row for row in table if row.is_baseline)


def budget_ratio_to_median(
    table: tuple[BudgetRow, ...],
    quantity: str = "configurations",
    exclude_equal_budget: bool = True,
) -> float:
    proposed = proposed_rows(table)
    baseline = baseline_rows(table)
    if exclude_equal_budget:
        baseline = tuple(row for row in baseline if not row.is_equal_budget)
    if not proposed or not baseline:
        raise ValueError("the table must carry both proposed and baseline rows")
    proposed_value = float(getattr(proposed[0], quantity))
    baseline_values = np.array([float(getattr(row, quantity)) for row in baseline], dtype=np.float64)
    return proposed_value / float(np.median(baseline_values))


def tuning_budget_bounds(table: tuple[BudgetRow, ...]) -> tuple[int, int]:
    counts = [row.configurations for row in table]
    return min(counts), max(counts)


def budget_matched_within(
    table: tuple[BudgetRow, ...],
    lower: int = 18,
    upper: int = 24,
) -> bool:
    minimum, maximum = tuning_budget_bounds(table)
    return bool(minimum >= lower and maximum <= upper)


def compute_per_configuration(
    table: tuple[BudgetRow, ...],
    seeds: int,
    folds: int,
    resources: int,
) -> dict[str, float]:
    return {row.model_family: row.gpu_hours_per_run * seeds * folds * resources for row in table}


def total_proposed_compute(
    table: tuple[BudgetRow, ...],
    seeds: int,
    folds: int,
    resources: int,
) -> float:
    return float(sum(row.gpu_hours_per_run * seeds * folds * resources for row in proposed_rows(table)))


def ablation_grid_rows() -> int:
    return 16


def total_ablation_compute(
    per_run: float = 34.0, seeds: int = 5, folds: int = 6, resources: int = 2
) -> float:
    return float(ablation_grid_rows() * per_run * seeds * folds * resources)
