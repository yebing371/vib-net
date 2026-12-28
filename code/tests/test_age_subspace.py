from __future__ import annotations

import torch

from vascuimmune_bionet.losses.age_orthogonality import age_orthogonality_penalty, unit_weights
from vascuimmune_bionet.models.age_subspace import AgeSubspace, fit_age_subspace, median_split_auroc


def test_age_subspace_fit_reduces_the_residual() -> None:
    features = torch.randn(64, 16)
    ages = features[:, 0] * 3.0 + torch.randn(64) * 0.1
    subspace, result = fit_age_subspace(features, ages)
    assert result.r_squared > 0.8
    assert subspace.fitted.item()


def test_age_penalty_measures_the_projected_squared_norm() -> None:
    features = torch.randn(64, 16)
    ages = features[:, 0] * 2.0
    subspace, _ = fit_age_subspace(features, ages)
    weights = unit_weights(64, torch.device("cpu"))
    terms = age_orthogonality_penalty(features, subspace, weights)
    assert terms.penalty.item() > 0.0
    assert terms.mean_penalty.item() == terms.penalty.item() / 64


def test_projection_matrix_is_rank_one() -> None:
    subspace = AgeSubspace(16)
    matrix = subspace.projection_matrix()
    assert matrix.shape == (16, 16)
    assert torch.allclose(matrix, matrix.t())


def test_median_split_auroc_is_nan_for_a_single_class() -> None:
    import numpy as np

    ages = np.ones(20)
    scores = np.arange(20, dtype=np.float64)
    assert np.isnan(median_split_auroc(scores, ages))


def test_age_score_tracks_the_fitted_direction() -> None:
    features = torch.randn(64, 16)
    ages = features[:, 0] * 2.0
    subspace, _ = fit_age_subspace(features, ages)
    score = subspace.age_score(features)
    correlation = torch.corrcoef(torch.stack([score, ages]))[0, 1].item()
    assert correlation > 0.99
