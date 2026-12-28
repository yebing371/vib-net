from __future__ import annotations

import numpy as np
import pytest

from vascuimmune_bionet.evaluation.bootstrap import (
    bootstrap_auroc,
    total_uncertainty_interval,
    total_uncertainty_interval_around,
)
from vascuimmune_bionet.evaluation.delong import (
    delong_auc_and_covariance,
    minimum_detectable_difference,
    paired_delong,
)


def _dataset(seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.concatenate([np.zeros(300, dtype=np.int64), np.ones(300, dtype=np.int64)])
    first = np.concatenate([rng.normal(0, 1, 300), rng.normal(1.5, 1, 300)])
    second = np.concatenate([rng.normal(0, 1, 300), rng.normal(1.0, 1, 300)])
    return labels, first, second


def test_bootstrap_auroc_returns_a_positive_standard_error() -> None:
    labels, scores, _ = _dataset()
    standard_error, _ = bootstrap_auroc(labels, scores, resamples=100, seed=7)
    assert standard_error > 0.0


def test_total_uncertainty_interval_combines_both_sources() -> None:
    delta = total_uncertainty_interval(bootstrap_standard_error=0.01, seed_standard_deviation=0.005)
    assert delta[0] == -delta[1]
    assert delta[1] == pytest.approx(1.96 * np.sqrt(0.01**2 + 0.005**2))


def test_total_uncertainty_interval_is_centred_on_the_estimate() -> None:
    lower, upper = total_uncertainty_interval_around(0.881, 0.008, 0.009)
    assert lower < 0.881 < upper


def test_paired_delong_orders_the_two_models() -> None:
    labels, first, second = _dataset()
    comparison = paired_delong(labels, first, second)
    assert comparison.first_auc > comparison.second_auc
    assert comparison.p_value < 0.01
    assert comparison.n_positive == 300


def test_delong_covariance_is_positive_semidefinite() -> None:
    labels, first, second = _dataset()
    positive = labels == 1
    order = np.concatenate([np.nonzero(positive)[0], np.nonzero(labels == 0)[0]])
    stacked = np.stack([first[order], second[order]])
    _, covariance = delong_auc_and_covariance(stacked, int(positive.sum()))
    assert covariance.shape == (2, 2)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-10


def test_minimum_detectable_difference_is_positive() -> None:
    difference = minimum_detectable_difference(306, 918 - 306)
    assert 0.0 < difference < 0.2


def test_paired_delong_against_itself_gives_zero_difference() -> None:
    labels, scores, _ = _dataset()
    comparison = paired_delong(labels, scores, scores.copy())
    assert comparison.difference == pytest.approx(0.0, abs=1e-12)
