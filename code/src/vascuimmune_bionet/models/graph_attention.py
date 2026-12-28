from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from vascuimmune_bionet.data.schema import TERRITORY_COUNT
from vascuimmune_bionet.utils.tensor import tensor_call


@dataclass(frozen=True)
class GraphAttentionFusionConfig:
    texture_dim: int
    graph_dim: int
    output_dim: int
    heads: int = 4
    dropout: float = 0.0


class EqualBudgetGraphAttentionFusion(nn.Module):
    def __init__(self, config: GraphAttentionFusionConfig) -> None:
        super().__init__()
        self.config = config
        if config.output_dim % config.heads != 0:
            raise ValueError("output dimension must be divisible by the head count")
        self.head_dim = config.output_dim // config.heads
        self.scale = float(self.head_dim) ** -0.5
        self.token_projection = nn.Linear(config.texture_dim, config.output_dim)
        self.graph_projection = nn.Linear(config.graph_dim, config.output_dim)
        self.territory_query = nn.Parameter(torch.zeros(TERRITORY_COUNT, config.output_dim))
        self.output = nn.Linear(config.output_dim, config.output_dim)
        self.dropout = nn.Dropout(config.dropout)
        nn.init.trunc_normal_(self.territory_query, std=0.02)

    def forward(self, texture_pool: torch.Tensor, graph_pool: torch.Tensor) -> torch.Tensor:
        batch = texture_pool.shape[0]
        nodes = torch.cat(
            [
                tensor_call(self.token_projection, texture_pool),
                tensor_call(self.graph_projection, graph_pool),
            ],
            dim=1,
        )
        query = self.territory_query.unsqueeze(0).expand(batch, -1, -1)
        query = query.reshape(batch, TERRITORY_COUNT, self.config.heads, self.head_dim).transpose(1, 2)
        keys = nodes.reshape(batch, -1, self.config.heads, self.head_dim).transpose(1, 2)
        values = keys
        logits = (query @ keys.transpose(-2, -1)) * self.scale
        attention = self.dropout(logits.softmax(dim=-1))
        attended = (
            (attention @ values).transpose(1, 2).reshape(batch, TERRITORY_COUNT, self.config.output_dim)
        )
        return tensor_call(self.output, attended)


def equal_budget_gap(reference: nn.Module, candidate: nn.Module) -> float:
    reference_parameters = sum(p.numel() for p in reference.parameters() if p.requires_grad)
    candidate_parameters = sum(p.numel() for p in candidate.parameters() if p.requires_grad)
    return float(abs(reference_parameters - candidate_parameters)) / max(float(reference_parameters), 1.0)
