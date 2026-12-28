from __future__ import annotations

from dataclasses import dataclass

import torch

from vascuimmune_bionet.losses.age_orthogonality import AgePenaltyTerms, age_orthogonality_penalty
from vascuimmune_bionet.losses.alignment import AlignmentLossTerms, reliability_weighted_contrastive_loss
from vascuimmune_bionet.models.age_subspace import AgeSubspace


@dataclass(frozen=True)
class ObjectiveConfig:
    temperature: float = 0.07
    age_penalty_weight: float = 0.05


@dataclass(frozen=True)
class ObjectiveTerms:
    alignment: AlignmentLossTerms
    age: AgePenaltyTerms | None
    total: torch.Tensor
    supervised_target_dimension: int
    morphology_gated_pooling: bool


def alignment_objective(
    image_embeddings: torch.Tensor,
    program_predictions: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    config: ObjectiveConfig,
    subspace: AgeSubspace | None = None,
) -> ObjectiveTerms:
    alignment = reliability_weighted_contrastive_loss(
        program_predictions, targets, weights, config.temperature
    )
    age_terms: AgePenaltyTerms | None = None
    total = alignment.loss
    if subspace is not None:
        age_terms = age_orthogonality_penalty(image_embeddings, subspace, weights)
        total = total + config.age_penalty_weight * age_terms.penalty
    return ObjectiveTerms(
        alignment=alignment,
        age=age_terms,
        total=total,
        supervised_target_dimension=int(targets.shape[1]),
        morphology_gated_pooling=True,
    )


def scalar_target_from_vector(program_vectors: torch.Tensor) -> torch.Tensor:
    if program_vectors.dim() != 2:
        raise ValueError("program vectors arrive as a participant by module matrix")
    composite = program_vectors.mean(dim=1, keepdim=True)
    return composite / composite.std(unbiased=False).clamp_min(1e-6)


def supervised_target(program_vectors: torch.Tensor, program_vector_target: bool) -> torch.Tensor:
    if program_vector_target:
        return program_vectors
    return scalar_target_from_vector(program_vectors)


@dataclass(frozen=True)
class StatementOfObjective:
    equation: str
    constrained_pooling: str
    minimizer_note: str
    endpoint_heads_withhold_target: bool


def statement_of_objective() -> StatementOfObjective:
    return StatementOfObjective(
        equation="min_theta E[ l(g_theta(X), S) ]",
        constrained_pooling="morphology-gated pooling over the four territories",
        minimizer_note=(
            "the weighted contrastive alignment loss depends on the other participants in the minibatch, "
            "so its minimizer is not the conditional mean E[Z | X]"
        ),
        endpoint_heads_withhold_target=True,
    )
