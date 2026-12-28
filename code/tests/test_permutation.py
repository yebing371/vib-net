from __future__ import annotations

import numpy as np
import pytest

from vascuimmune_bionet.evaluation.permutation import (
    age_matched_permutation,
    centre_within_criterion,
    design_fixed_null_standard_deviation,
    minimum_attainable_p,
    permuted_pairing_null,
)


def test_design_fixed_null_standard_deviation_matches_the_reported_value() -> None:
    assert design_fixed_null_standard_deviation(306, 612) == pytest.approx(0.0202, abs=0.0002)


def test_minimum_attainable_p_at_one_thousand_permutations() -> None:
    assert minimum_attainable_p(1000) == pytest.approx(0.001, abs=0.0002)


def test_permuted_pairing_null_centres_near_chance() -> None:
    rng = np.random.default_rng(1)
    labels = np.concatenate([np.zeros(300, dtype=np.int64), np.ones(100, dtype=np.int64)])
    scores = rng.normal(size=400)
    null = permuted_pairing_null(labels, scores, resamples=100, seed=7)
    assert null.centre == pytest.approx(0.5, abs=0.05)


def test_permuted_pairing_null_preserves_the_observed_value() -> None:
    rng = np.random.default_rng(2)
    labels = np.concatenate([np.zeros(200, dtype=np.int64), np.ones(200, dtype=np.int64)])
    scores = np.concatenate([rng.normal(0, 1, 200), rng.normal(2, 1, 200)])
    null = permuted_pairing_null(labels, scores, resamples=50, seed=7)
    assert null.observed > 0.9
    assert null.empirical_p <= minimum_attainable_p(50) + 1e-9


def test_age_matched_permutation_shuffles_within_strata() -> None:
    rng = np.random.default_rng(3)
    count = 400
    labels = rng.integers(0, 2, size=count).astype(np.int64)
    ages = rng.normal(60, 10, size=count)
    scores = rng.normal(size=count)
    null = age_matched_permutation(labels, scores, ages, resamples=40, seed=7)
    assert null.centre == pytest.approx(0.5, abs=0.05)


def test_permutation_centre_criterion_band() -> None:
    assert centre_within_criterion(0.501)
    assert not centre_within_criterion(0.53)
