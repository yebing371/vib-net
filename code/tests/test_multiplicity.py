from __future__ import annotations

import numpy as np
import pytest

from vascuimmune_bionet.evaluation.multiplicity import (
    benjamini_hochberg_adjust,
    equivalence_within_margin,
    holm_adjust,
    primary_family,
    superiority_against_criterion,
)


def test_holm_adjust_monotonically_scales() -> None:
    p_values = np.array([0.001, 0.02, 0.05, 0.2, 0.5])
    family = holm_adjust(p_values)
    assert family.adjusted.min() >= p_values.min()
    assert family.adjusted[0] == pytest.approx(0.001 * 5, abs=1e-9)


def test_benjamini_hochberg_adjust_is_bounded() -> None:
    p_values = np.array([0.001, 0.02, 0.05, 0.2, 0.5])
    family = benjamini_hochberg_adjust(p_values)
    assert np.all(family.adjusted <= 1.0)
    assert np.all(family.adjusted >= p_values)


def test_primary_family_rejects_all_three_comparisons() -> None:
    family = primary_family()
    assert family.raw.shape[0] == 3
    assert int(family.rejected.sum()) == 3
    assert float(family.adjusted.max()) <= 0.003


def test_equivalence_within_margin_accepts_a_tight_interval() -> None:
    assert equivalence_within_margin(0.5, (-0.5, 1.0), 1.5)
    assert not equivalence_within_margin(0.9, (-0.4, 2.2), 1.5)


def test_superiority_against_criterion_requires_positive_margin() -> None:
    passed, margin = superiority_against_criterion(5.3, 3.5, (3.8, 6.8))
    assert passed
    assert margin == pytest.approx(1.8)
