from __future__ import annotations

import numpy as np
import pytest

from vascuimmune_bionet.evaluation.interaction import (
    coverage_ratio,
    drop_points,
    implied_correlation_from_sum,
    interaction_estimate,
    interaction_ratio,
    ratio_uncertainty,
    sum_of_drops_standard_deviation,
)
from vascuimmune_bionet.evaluation.reporting import identification_rows, summarise_over_seeds
from vascuimmune_bionet.training.budget import (
    budget_ratio_to_median,
    build_budget_table,
)


def test_drop_points_are_percentage_points() -> None:
    assert drop_points(0.881, 0.724) == pytest.approx(15.7, abs=0.05)


def test_interaction_ratio_matches_the_reported_block() -> None:
    assert interaction_ratio(17.2, (15.7, 4.5)) == pytest.approx(0.85, abs=0.01)
    assert interaction_ratio(5.3, (3.6, 2.3)) == pytest.approx(0.90, abs=0.01)
    assert interaction_ratio(2.5, (2.0, 1.3)) == pytest.approx(0.76, abs=0.01)


def test_sum_of_drops_reproduces_the_stated_spread() -> None:
    correlation = implied_correlation_from_sum(0.7, 3.9, 8)
    assert sum_of_drops_standard_deviation(0.7, 8, correlation) == pytest.approx(3.9, abs=0.05)


def test_ratio_uncertainty_is_first_order() -> None:
    uncertainty = ratio_uncertainty(7.1, 16.6, 0.7, 3.9)
    assert 0.08 < uncertainty < 0.13


def test_coverage_ratio_returns_uncertainty_when_provided() -> None:
    ratio, uncertainty = coverage_ratio(7.1, 16.6, 0.7, 3.9)
    assert ratio == pytest.approx(0.428, abs=0.01)
    assert uncertainty is not None


def test_interaction_estimate_marks_sub_additivity() -> None:
    estimate = interaction_estimate("a", "b", 17.2, 15.7, 4.5)
    assert estimate.sub_additive
    assert estimate.ratio == pytest.approx(0.85, abs=0.01)


def test_identification_table_has_nine_rows() -> None:
    rows = identification_rows()
    assert len(rows) == 9
    assert rows[0].label == "Image only, PBMC target"
    assert rows[0].auroc == pytest.approx(0.881)
    assert rows[-1].label == "Cross-platform concordance (GSE56045)"


def test_budget_ratio_uses_the_non_equal_budget_comparators() -> None:
    table = build_budget_table()
    assert budget_ratio_to_median(table) == pytest.approx(1.20, abs=0.01)
    assert budget_ratio_to_median(table, exclude_equal_budget=False) == pytest.approx(1.14, abs=0.01)


def test_summarise_over_seeds_reports_mean_and_spread() -> None:
    values = np.array([0.869, 0.890, 0.885, 0.872, 0.889])
    summary = summarise_over_seeds(values, (7, 19, 43, 128, 512))
    assert summary.mean == pytest.approx(0.881, abs=0.001)
    assert summary.best_seed == 19
    assert summary.worst_seed == 7
