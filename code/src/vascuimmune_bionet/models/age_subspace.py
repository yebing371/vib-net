from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from vascuimmune_bionet.metrics.discrimination import auroc as receiver_operating_auroc


@dataclass(frozen=True)
class AgeProbeResult:
    correlation: float
    r_squared: float
    direction_norm: float
    median_split_auroc: float
    participant_count: int


class AgeSubspace(nn.Module):
    direction: torch.Tensor
    feature_mean: torch.Tensor
    feature_scale: torch.Tensor
    fitted: torch.Tensor

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.register_buffer("direction", torch.zeros(embed_dim))
        self.register_buffer("feature_mean", torch.zeros(embed_dim))
        self.register_buffer("feature_scale", torch.ones(embed_dim))
        self.register_buffer("fitted", torch.zeros(1, dtype=torch.bool))

    def projection_matrix(self) -> torch.Tensor:
        direction = self.direction
        return torch.outer(direction, direction)

    def fit(self, features: torch.Tensor, ages: torch.Tensor) -> AgeProbeResult:
        if features.shape[0] != ages.shape[0]:
            raise ValueError("features and ages must describe the same participants")
        if features.shape[0] < 4:
            raise ValueError("at least four participants are required to fit the age subspace")
        mean = features.mean(dim=0)
        scale = features.std(dim=0, unbiased=True).clamp_min(1e-6)
        standardised = (features - mean) / scale
        design = torch.cat([standardised, torch.ones(standardised.shape[0], 1)], dim=1)
        solution = torch.linalg.lstsq(
            design.to(torch.float64), ages.to(torch.float64).unsqueeze(-1)
        ).solution.squeeze(-1)
        weights = solution[:-1].to(features.dtype)
        norm = weights.norm().clamp_min(1e-8)
        self.direction.copy_(weights / norm)
        self.feature_mean.copy_(mean)
        self.feature_scale.copy_(scale)
        self.fitted.fill_(True)
        predicted = (standardised * weights.unsqueeze(0)).sum(dim=1) + solution[-1].to(features.dtype)
        residual = ages - predicted
        total = ((ages - ages.mean()) ** 2).sum().clamp_min(1e-12)
        r_squared = float(1.0 - (residual**2).sum() / total)
        correlation = float(torch.corrcoef(torch.stack([predicted, ages]))[0, 1].item())
        probe_auroc = median_split_auroc(predicted.detach().numpy(), ages.numpy())
        return AgeProbeResult(
            correlation=correlation,
            r_squared=r_squared,
            direction_norm=float(norm.item()),
            median_split_auroc=probe_auroc,
            participant_count=int(features.shape[0]),
        )

    def age_score(self, embeddings: torch.Tensor) -> torch.Tensor:
        standardised = (embeddings - self.feature_mean) / self.feature_scale
        return standardised @ self.direction

    def penalty(self, embeddings: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.age_score(embeddings)
        squared = scores.pow(2)
        if weights is None:
            return squared.mean()
        return (weights * squared).sum() / weights.sum().clamp_min(1e-8)

    def residual(self, embeddings: torch.Tensor, ages: torch.Tensor) -> torch.Tensor:
        return ages - self.age_score(embeddings)


def median_split_auroc(scores: NDArray[np.float64], ages: NDArray[np.float64]) -> float:
    threshold = float(np.median(ages))
    labels = (ages > threshold).astype(np.int64)
    if labels.min() == labels.max():
        return float("nan")
    return receiver_operating_auroc(labels, np.asarray(scores, dtype=np.float64))


def age_orthogonality_penalty(
    embeddings: torch.Tensor,
    subspace: AgeSubspace,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    return subspace.penalty(embeddings, weights)


def fit_age_subspace(
    features: torch.Tensor,
    ages: torch.Tensor,
) -> tuple[AgeSubspace, AgeProbeResult]:
    subspace = AgeSubspace(int(features.shape[1]))
    result = subspace.fit(features, ages)
    return subspace, result


def subspace_alignment(subspace: AgeSubspace, embeddings: torch.Tensor) -> torch.Tensor:
    scores = subspace.age_score(embeddings)
    norms = embeddings.norm(dim=1).clamp_min(1e-8)
    return cast(torch.Tensor, scores.abs() / norms)
