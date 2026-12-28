from __future__ import annotations

import numpy as np
import pytest

from vascuimmune_bionet.data.reliability import (
    agreement_weight_matrix,
    disattenuate_discrimination,
    estimate_preparation_agreement,
    intraclass_correlation_2_1,
    participant_agreement,
)
from vascuimmune_bionet.data.schema import Interval


def test_intraclass_correlation_2_1_is_one_for_perfect_agreement() -> None:
    ratings = np.column_stack([np.arange(20, dtype=np.float64), np.arange(20, dtype=np.float64)])
    assert intraclass_correlation_2_1(ratings) == pytest.approx(1.0)


def test_intraclass_correlation_2_1_is_bounded() -> None:
    rng = np.random.default_rng(1)
    ratings = rng.normal(size=(50, 2))
    value = intraclass_correlation_2_1(ratings)
    assert 0.0 <= value <= 1.0


def test_disattenuation_follows_its_definition() -> None:
    result = disattenuate_discrimination(0.881, 0.68, Interval(0.851, 0.911))
    expected = 0.5 + (0.881 - 0.5) / np.sqrt(0.68)
    assert result.ceiling == pytest.approx(expected, abs=1e-9)
    assert result.attainable_fraction == pytest.approx(np.sqrt(0.68), abs=1e-9)
    assert result.interval.lower == pytest.approx(0.5 + (0.851 - 0.5) / np.sqrt(0.68), abs=1e-9)
    assert result.interval.upper == pytest.approx(0.5 + (0.911 - 0.5) / np.sqrt(0.68), abs=1e-9)


def test_agreement_weight_matrix_uses_the_pooled_value_as_fallback() -> None:
    agreement = np.array([0.9, 0.7, 0.1, 0.8])
    has_both = np.array([True, False, True, False])
    weights = agreement_weight_matrix(agreement, has_both, pooled_agreement=0.68)
    assert weights[1].item() == pytest.approx(0.68)
    assert weights[3].item() == pytest.approx(0.68)
    assert weights[0].item() == pytest.approx(0.9)


def test_participant_agreement_is_in_the_unit_interval() -> None:
    rng = np.random.default_rng(2)
    first = rng.normal(size=100)
    second = first + rng.normal(0, 0.2, size=100)
    agreement = participant_agreement(first, second)
    assert np.all(agreement >= 0.0) and np.all(agreement <= 1.0)


def test_estimate_preparation_agreement_reports_both_statistics() -> None:
    rng = np.random.default_rng(3)
    signal = rng.normal(size=120)
    first = signal + rng.normal(0, 0.2, size=120)
    second = signal + rng.normal(0, 0.2, size=120)
    result = estimate_preparation_agreement(first, second, resamples=100, seed=7)
    assert result.intraclass_correlation > 0.5
    assert result.spearman_rho > 0.5
    assert result.n_participants == 120
