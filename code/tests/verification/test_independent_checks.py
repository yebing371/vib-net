from __future__ import annotations

import numpy as np
import pytest
from tests.verification.independent import (
    naive_auroc,
    naive_average_precision,
    naive_disattenuated_ceiling,
    naive_e_value,
    naive_harrell_c,
    naive_icc_two_one,
    naive_info_nce_loss,
    naive_interaction_ratio,
    naive_permutation_null_sd,
)

from vascuimmune_bionet.data.reliability import disattenuate_discrimination, intraclass_correlation_2_1
from vascuimmune_bionet.evaluation.interaction import interaction_ratio
from vascuimmune_bionet.evaluation.mediation import e_value_from_indirect_effect
from vascuimmune_bionet.evaluation.permutation import design_fixed_null_standard_deviation
from vascuimmune_bionet.losses.alignment import reliability_weighted_contrastive_loss
from vascuimmune_bionet.metrics.discrimination import auroc, average_precision, harrell_c_index

RNG = np.random.default_rng(11)


def _labels_and_scores() -> tuple[np.ndarray, np.ndarray]:
    labels = np.concatenate([np.zeros(60, dtype=np.int64), np.ones(40, dtype=np.int64)])
    scores = np.concatenate([RNG.normal(0, 1, 60), RNG.normal(1.4, 1, 40)])
    return labels, scores


def test_naive_auroc_matches_the_library() -> None:
    labels, scores = _labels_and_scores()
    assert auroc(labels, scores) == pytest.approx(naive_auroc(labels, scores), abs=1e-9)


def test_naive_average_precision_matches_the_library() -> None:
    labels, scores = _labels_and_scores()
    assert average_precision(labels, scores) == pytest.approx(
        naive_average_precision(labels, scores), abs=1e-9
    )


def test_naive_info_nce_matches_the_library_loss() -> None:
    embeddings = RNG.normal(size=(16, 5))
    targets = RNG.normal(size=(16, 5))
    weights = np.ones(16)
    import torch

    library = reliability_weighted_contrastive_loss(
        torch.from_numpy(embeddings).to(torch.float32),
        torch.from_numpy(targets).to(torch.float32),
        torch.from_numpy(weights).to(torch.float32),
        temperature=0.1,
    ).loss.item()
    naive = naive_info_nce_loss(embeddings, targets, weights, 0.1)
    assert library == pytest.approx(naive, abs=1e-4)


def test_naive_icc_matches_the_library() -> None:
    signal = RNG.normal(size=40)
    ratings = signal[:, None] + RNG.normal(0, 0.1, size=(40, 2))
    assert intraclass_correlation_2_1(ratings) == pytest.approx(naive_icc_two_one(ratings), abs=1e-6)


def test_naive_harrell_c_matches_the_library() -> None:
    times = np.sort(RNG.uniform(1, 10, size=60))
    events = RNG.integers(0, 2, size=60).astype(np.int64)
    events[0] = 1
    scores = RNG.normal(size=60)
    assert harrell_c_index(times, events, scores) == pytest.approx(
        naive_harrell_c(times, events, scores), abs=1e-9
    )


def test_naive_disattenuation_matches_the_library() -> None:
    library = disattenuate_discrimination(0.881, 0.68).ceiling
    assert library == pytest.approx(naive_disattenuated_ceiling(0.881, 0.68), abs=1e-9)


def test_naive_null_sd_matches_the_library() -> None:
    assert design_fixed_null_standard_deviation(306, 612) == pytest.approx(
        naive_permutation_null_sd(306, 612), abs=1e-12
    )


def test_naive_e_value_matches_the_library() -> None:
    import math

    from vascuimmune_bionet.evaluation.mediation import (
        e_value_risk_ratio,
        risk_ratio_square_root_approximation,
    )

    risk_ratio = risk_ratio_square_root_approximation(math.exp(0.027))
    assert e_value_risk_ratio(risk_ratio) == pytest.approx(naive_e_value(risk_ratio), abs=1e-9)
    assert e_value_from_indirect_effect(0.027) == pytest.approx(naive_e_value(risk_ratio), abs=1e-9)


def test_naive_interaction_ratio_matches_the_library() -> None:
    assert interaction_ratio(6.8, (6.3, 2.2)) == pytest.approx(
        naive_interaction_ratio(6.8, (6.3, 2.2)), abs=1e-12
    )


def test_auroc_matches_sklearn_when_available() -> None:
    sklearn = pytest.importorskip("sklearn.metrics")
    labels, scores = _labels_and_scores()
    reference = sklearn.roc_auc_score(labels, scores)
    assert auroc(labels, scores) == pytest.approx(reference, abs=1e-9)

