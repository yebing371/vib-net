from __future__ import annotations

import numpy as np
import pytest

from vascuimmune_bionet.metrics.agreement import (
    analysis_of_repeatability,
    between_method_kappa,
    coefficient_of_repeatability,
    cohens_kappa,
    intraclass_correlation,
    limits_of_agreement,
    territory_rank_matrix,
)
from vascuimmune_bionet.metrics.correlation import partial_correlation, pearson, spearman


def test_spearman_matches_the_linear_rank_case() -> None:
    first = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    second = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    assert spearman(first, second) == pytest.approx(1.0)


def test_pearson_matches_the_linear_case() -> None:
    first = np.array([1.0, 2.0, 3.0, 4.0])
    second = 3.0 * first + 2.0
    assert pearson(first, second) == pytest.approx(1.0)


def test_cohens_kappa_is_one_for_perfect_agreement() -> None:
    first = np.array([0, 1, 2, 3, 1, 2], dtype=np.int64)
    assert cohens_kappa(first, first) == pytest.approx(1.0)


def test_between_method_kappa_on_matching_rankings() -> None:
    shares = np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.4, 0.3, 0.2]])
    assert between_method_kappa(shares, shares) == pytest.approx(1.0)


def test_territory_rank_matrix_ranks_descending() -> None:
    shares = np.array([[0.4, 0.3, 0.2, 0.1]])
    ranks = territory_rank_matrix(shares)
    assert ranks[0].tolist() == [1, 2, 3, 4]


def test_coefficient_of_repeatability_uses_the_constant() -> None:
    assert coefficient_of_repeatability(1.0) == pytest.approx(2.77)


def test_limits_of_agreement_are_symmetric() -> None:
    differences = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    lower, upper = limits_of_agreement(differences)
    assert lower < 0.0 < upper


def test_intraclass_correlation_is_bounded() -> None:
    rng = np.random.default_rng(3)
    ratings = rng.normal(size=(30, 2))
    assert 0.0 <= intraclass_correlation(ratings) <= 1.0


def test_analysis_of_repeatability_reports_reliability() -> None:
    rng = np.random.default_rng(4)
    subject = rng.normal(size=40)
    measurements = np.column_stack([subject + rng.normal(0, 0.1, size=40) for _ in range(2)])
    report = analysis_of_repeatability(measurements)
    assert report["reliability"] > 0.9
    assert report["coefficient_of_repeatability"] > 0.0


def test_partial_correlation_removes_the_covariate() -> None:
    rng = np.random.default_rng(5)
    covariate = rng.normal(size=200)
    first = 0.9 * covariate + rng.normal(0, 0.05, size=200)
    second = 0.9 * covariate + rng.normal(0, 0.05, size=200)
    assert abs(partial_correlation(first, second, covariate[:, None])) < 0.1
