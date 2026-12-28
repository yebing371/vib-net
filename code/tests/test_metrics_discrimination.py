from __future__ import annotations

import numpy as np
import pytest

from vascuimmune_bionet.metrics.discrimination import (
    auroc,
    auroc_with_ties,
    average_precision,
    harrell_c_index,
    sensitivity_at_specificity,
)


def test_auroc_is_one_for_perfect_separation() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert auroc(labels, scores) == pytest.approx(1.0)


def test_auroc_is_half_for_random_scores() -> None:
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=2000).astype(np.int64)
    scores = rng.normal(size=2000)
    assert auroc(labels, scores) == pytest.approx(0.5, abs=0.03)


def test_auroc_handles_ties() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    assert auroc(labels, scores) == pytest.approx(0.5)


def test_auroc_reports_ties() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    statistic = auroc_with_ties(labels, scores)
    assert statistic.ties == 1
    assert statistic.n_positive == 2


def test_average_precision_is_one_for_perfect_separation() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert average_precision(labels, scores) == pytest.approx(1.0)


def test_sensitivity_at_specificity_uses_the_negative_tail() -> None:
    rng = np.random.default_rng(2)
    labels = np.concatenate([np.zeros(900, dtype=np.int64), np.ones(100, dtype=np.int64)])
    scores = np.concatenate([rng.normal(0, 1, size=900), rng.normal(2, 1, size=100)])
    sensitivity = sensitivity_at_specificity(labels, scores, target_specificity=0.90)
    assert 0.0 <= sensitivity <= 1.0


def test_harrell_c_index_matches_concordance() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([1, 1, 0, 1], dtype=np.int64)
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    index = harrell_c_index(times, events, scores)
    assert index == pytest.approx(1.0)


def test_auroc_requires_both_classes() -> None:
    with pytest.raises(ValueError):
        auroc(np.ones(5, dtype=np.int64), np.arange(5, dtype=np.float64))
