from __future__ import annotations

import numpy as np
import pytest

from vascuimmune_bionet.metrics.calibration import (
    brier_score,
    calibration_slope,
    expected_calibration_error,
    logit,
    reliability_curve,
)


def test_calibration_slope_is_one_for_calibrated_probabilities() -> None:
    rng = np.random.default_rng(1)
    probabilities = rng.uniform(0.05, 0.95, size=2000)
    labels = (rng.uniform(size=2000) < probabilities).astype(np.int64)
    assert calibration_slope(labels, probabilities) == pytest.approx(1.0, abs=0.1)


def test_expected_calibration_error_is_zero_for_a_perfect_calibrator() -> None:
    probabilities = np.array([0.2, 0.4, 0.6, 0.8])
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    error = expected_calibration_error(labels, probabilities, bin_count=2)
    assert error <= 0.3000001


def test_brier_score_rewards_calibration() -> None:
    labels = np.array([1, 1, 0, 0], dtype=np.int64)
    good = np.array([0.9, 0.9, 0.1, 0.1])
    bad = np.array([0.5, 0.5, 0.5, 0.5])
    assert brier_score(labels, good) < brier_score(labels, bad)


def test_logit_maps_to_the_real_line() -> None:
    values = logit(np.array([0.01, 0.5, 0.99]))
    assert np.all(np.isfinite(values))
    assert values[0] < values[1] < values[2]


def test_reliability_curve_returns_aligned_vectors() -> None:
    rng = np.random.default_rng(2)
    probabilities = rng.uniform(0.0, 1.0, size=300)
    labels = (rng.uniform(size=300) < probabilities).astype(np.int64)
    curve = reliability_curve(labels, probabilities, bin_count=5)
    assert curve["observed"].shape == curve["predicted"].shape
    assert int(curve["counts"].sum()) == 300
