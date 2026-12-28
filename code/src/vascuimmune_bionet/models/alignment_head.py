from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

from vascuimmune_bionet.data.schema import MODULE_COUNT, TERRITORY_COUNT
from vascuimmune_bionet.utils.tensor import tensor_call


@dataclass(frozen=True)
class AlignmentHeadConfig:
    embed_dim: int
    program_dim: int = MODULE_COUNT
    hidden_dim: int = 256
    normalize: bool = True
    scalar_target: bool = False

    @property
    def output_dim(self) -> int:
        return 1 if self.scalar_target else self.program_dim


class CrossCompartmentAlignmentHead(nn.Module):
    def __init__(self, config: AlignmentHeadConfig) -> None:
        super().__init__()
        self.config = config
        self.projection = nn.Sequential(
            nn.Linear(config.embed_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.output_dim),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        projected = tensor_call(self.projection, embeddings)
        if not self.config.normalize:
            return projected
        return cast(torch.Tensor, projected / projected.norm(dim=-1, keepdim=True).clamp_min(1e-6))


@dataclass(frozen=True)
class RetrievalReadout:
    readout: torch.Tensor
    retrieval_weights: torch.Tensor
    allocation: torch.Tensor
    alignment_mass: torch.Tensor


@dataclass(frozen=True)
class ReferenceSet:
    embeddings: torch.Tensor
    program_vectors: torch.Tensor

    @property
    def size(self) -> int:
        return int(self.embeddings.shape[0])

    def to(self, device: torch.device) -> ReferenceSet:
        return ReferenceSet(
            embeddings=self.embeddings.to(device),
            program_vectors=self.program_vectors.to(device),
        )


def retrieval_weights(
    embedding: torch.Tensor,
    reference: ReferenceSet,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scores = reference.embeddings @ embedding
    return torch.softmax(scores / temperature, dim=-1)


def retrieval_readout(
    embedding: torch.Tensor,
    reference: ReferenceSet,
    temperature: float,
    territory_embeddings: torch.Tensor | None = None,
    allocation: torch.Tensor | None = None,
) -> RetrievalReadout:
    weights = retrieval_weights(embedding, reference, temperature)
    readout = weights @ reference.program_vectors
    if territory_embeddings is None or allocation is None:
        empty = torch.zeros(TERRITORY_COUNT, device=embedding.device)
        return RetrievalReadout(
            readout=readout.unsqueeze(0),
            retrieval_weights=weights.detach(),
            allocation=empty,
            alignment_mass=empty,
        )
    mass = torch.stack(
        [
            allocation[index] * (weights * (reference.embeddings @ territory_embeddings[index])).sum()
            for index in range(territory_embeddings.shape[0])
        ]
    )
    return RetrievalReadout(
        readout=readout.unsqueeze(0),
        retrieval_weights=weights.detach(),
        allocation=allocation.detach(),
        alignment_mass=mass.detach(),
    )


def retrieval_readout_batch(
    embeddings: torch.Tensor,
    reference: ReferenceSet,
    temperature: float,
) -> torch.Tensor:
    weights = torch.softmax((embeddings @ reference.embeddings.t()) / temperature, dim=-1)
    return weights @ reference.program_vectors


def hold_out_self(reference: ReferenceSet, indices: torch.Tensor) -> ReferenceSet:
    mask = torch.ones(reference.size, dtype=torch.bool, device=reference.embeddings.device)
    mask[indices] = False
    if int(mask.sum().item()) == 0:
        raise ValueError("reference set is empty after removing the evaluated participants")
    return ReferenceSet(
        embeddings=reference.embeddings[mask], program_vectors=reference.program_vectors[mask]
    )


def alignment_head_capacity(head: CrossCompartmentAlignmentHead) -> dict[str, float]:
    return {
        "trainable_parameters": float(
            sum(parameter.numel() for parameter in head.parameters() if parameter.requires_grad)
        ),
        "output_dim": float(head.config.output_dim),
        "normalized": 1.0 if head.config.normalize else 0.0,
    }
