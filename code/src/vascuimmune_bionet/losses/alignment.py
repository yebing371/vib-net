from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class AlignmentLossTerms:
    loss: torch.Tensor
    weight_mass: torch.Tensor
    mean_loss: torch.Tensor
    in_batch_top1: float
    reference_size: int


def reliability_weighted_contrastive_loss(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    temperature: float,
) -> AlignmentLossTerms:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if embeddings.shape[0] != targets.shape[0] or embeddings.shape[0] != weights.shape[0]:
        raise ValueError("embeddings, targets and weights must share the participant dimension")
    similarity = embeddings @ targets.t() / temperature
    log_probability = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    diagonal = torch.diagonal(log_probability)
    weighted = weights * diagonal
    mass = weights.sum().clamp_min(1e-8)
    top1 = float(
        (similarity.argmax(dim=1) == torch.arange(similarity.shape[0])).to(torch.float32).mean().item()
    )
    return AlignmentLossTerms(
        loss=-weighted.sum(),
        weight_mass=mass,
        mean_loss=-weighted.sum() / mass,
        in_batch_top1=top1,
        reference_size=int(similarity.shape[0]),
    )


def alignment_loss_from_terms(terms: AlignmentLossTerms) -> torch.Tensor:
    return terms.loss


def cross_entropy_reference(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    similarity = embeddings @ targets.t() / temperature
    return torch.nn.functional.cross_entropy(similarity, torch.arange(similarity.shape[0])) * (
        weights.sum() / weights.numel()
    )


def similarity_matrix(embeddings: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    return embeddings @ targets.t() / temperature


def retrieval_accuracy(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
) -> dict[str, float]:
    similarity = similarity_matrix(embeddings, targets, temperature)
    ranks = (similarity > similarity.diagonal().unsqueeze(1)).sum(dim=1) + 1
    return {
        "top1": float((ranks == 1).to(torch.float32).mean().item()),
        "top5": float((ranks <= 5).to(torch.float32).mean().item()),
        "median_rank": float(ranks.to(torch.float32).median().item()),
        "mean_reciprocal_rank": float((1.0 / ranks.to(torch.float32)).mean().item()),
        "chance_top1": float(1.0 / max(similarity.shape[0], 1)),
        "minimum_attainable_p": float(1.0 / (similarity.shape[0] + 1)),
    }


def centre_targets(targets: torch.Tensor) -> torch.Tensor:
    centred = targets - targets.mean(dim=0, keepdim=True)
    scale = targets.std(dim=0, keepdim=True).clamp_min(1e-6)
    return centred / scale


class LearnableTemperature(nn.Module):
    def __init__(self, initial: float = 0.07) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(initial)))))
        self.minimum = 0.01
        self.maximum = 0.5

    def forward(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(self.minimum, self.maximum)

    @property
    def value(self) -> float:
        with torch.no_grad():
            return float(self.forward().item())
