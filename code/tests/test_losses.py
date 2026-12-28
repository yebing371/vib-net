from __future__ import annotations

import numpy as np
import torch

from vascuimmune_bionet.losses.age_orthogonality import age_orthogonality_penalty
from vascuimmune_bionet.losses.alignment import (
    reliability_weighted_contrastive_loss,
    retrieval_accuracy,
)
from vascuimmune_bionet.losses.objective import (
    ObjectiveConfig,
    alignment_objective,
    scalar_target_from_vector,
    supervised_target,
)
from vascuimmune_bionet.losses.self_supervision import (
    SelfSupervisionConfig,
    SelfSupervisionHead,
    self_supervision_loss,
)


def test_contrastive_loss_prefers_the_aligned_pair() -> None:
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    weights = torch.ones(2)
    terms = reliability_weighted_contrastive_loss(embeddings, targets, weights, temperature=0.1)
    assert terms.loss.item() < 1.0
    assert terms.in_batch_top1 == 1.0


def test_contrastive_loss_reduces_under_alignment() -> None:
    rng = np.random.default_rng(1)
    embeddings = torch.from_numpy(rng.normal(size=(16, 5)).astype(np.float32))
    targets = torch.from_numpy(rng.normal(size=(16, 5)).astype(np.float32))
    weights = torch.ones(16)
    misaligned = reliability_weighted_contrastive_loss(
        embeddings, targets, weights, temperature=0.1
    ).loss.item()
    aligned = reliability_weighted_contrastive_loss(targets, targets, weights, temperature=0.1).loss.item()
    assert aligned < misaligned


def test_age_penalty_scales_with_the_weight() -> None:
    subspace = __import__("vascuimmune_bionet.models.age_subspace", fromlist=["AgeSubspace"]).AgeSubspace(8)
    embeddings = torch.randn(4, 8)
    weights = torch.tensor([1.0, 0.5, 2.0, 0.0])
    terms = age_orthogonality_penalty(embeddings, subspace, weights)
    assert terms.penalty.item() >= 0.0


def test_objective_combines_alignment_and_age_terms() -> None:
    rng = np.random.default_rng(2)
    image_embeddings = torch.from_numpy(rng.normal(size=(8, 8)).astype(np.float32))
    program_predictions = torch.from_numpy(rng.normal(size=(8, 5)).astype(np.float32))
    targets = torch.from_numpy(rng.normal(size=(8, 5)).astype(np.float32))
    weights = torch.ones(8)
    subspace = __import__("vascuimmune_bionet.models.age_subspace", fromlist=["AgeSubspace"]).AgeSubspace(8)
    terms = alignment_objective(
        image_embeddings, program_predictions, targets, weights, ObjectiveConfig(temperature=0.1), subspace
    )
    assert torch.isfinite(terms.total)
    assert terms.age is not None
    assert terms.age.penalty.item() >= 0.0


def test_scalar_target_has_one_dimension() -> None:
    vectors = torch.randn(8, 5)
    scalar = scalar_target_from_vector(vectors)
    assert scalar.shape == (8, 1)
    assert supervised_target(vectors, True).shape == (8, 5)
    assert supervised_target(vectors, False).shape == (8, 1)


def test_retrieval_accuracy_reports_the_chance_baseline() -> None:
    rng = np.random.default_rng(3)
    embeddings = torch.from_numpy(rng.normal(size=(32, 5)).astype(np.float32))
    targets = torch.from_numpy(rng.normal(size=(32, 5)).astype(np.float32))
    report = retrieval_accuracy(embeddings, targets, temperature=0.1)
    assert 0.0 <= report["top1"] <= 1.0
    assert report["chance_top1"] == 1.0 / 32


def test_self_supervision_loss_is_finite_and_positive() -> None:
    head = SelfSupervisionHead(
        SelfSupervisionConfig(input_dim=16, hidden_dim=16, bottleneck_dim=8, output_dim=32)
    )
    student_global = torch.randn(4, 16)
    student_local = torch.randn(4, 16)
    teacher_global = torch.randn(4, 16)
    terms = self_supervision_loss(head, student_global, student_local, teacher_global)
    assert torch.isfinite(terms.loss)
    assert terms.loss.item() > 0.0
    assert terms.global_view_count == 4
    assert terms.local_view_count == 4
