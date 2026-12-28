from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch

from vascuimmune_bionet.models.age_subspace import AgeSubspace


@dataclass(frozen=True)
class AgePenaltyTerms:
    penalty: torch.Tensor
    mean_penalty: torch.Tensor
    weight_mass: torch.Tensor
    mean_projected_norm: float


def age_orthogonality_penalty(
    embeddings: torch.Tensor,
    subspace: AgeSubspace,
    weights: torch.Tensor,
) -> AgePenaltyTerms:
    if embeddings.shape[0] != weights.shape[0]:
        raise ValueError("embeddings and weights must share the participant dimension")
    projected = subspace.projection_matrix() @ embeddings.t()
    squared_norm = projected.pow(2).sum(dim=0)
    weighted = weights * squared_norm
    mass = weights.sum().clamp_min(1e-8)
    return AgePenaltyTerms(
        penalty=weighted.sum(),
        mean_penalty=weighted.sum() / mass,
        weight_mass=mass,
        mean_projected_norm=float((squared_norm.mean()).sqrt().item()),
    )


def unit_weights(count: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.ones(count, device=device, dtype=dtype)


def projected_norm(embeddings: torch.Tensor, subspace: AgeSubspace) -> torch.Tensor:
    projected = subspace.projection_matrix() @ embeddings.t()
    return cast(torch.Tensor, projected.norm(dim=0))


def orthogonality_gradient_norm(
    embeddings: torch.Tensor,
    subspace: AgeSubspace,
) -> float:
    probe = embeddings.detach().clone().requires_grad_(True)
    penalty = projected_norm(probe, subspace).pow(2).sum()
    gradient = torch.autograd.grad(penalty, probe)[0]
    return float(gradient.norm().item())
