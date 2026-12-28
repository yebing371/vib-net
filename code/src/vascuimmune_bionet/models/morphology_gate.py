from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from vascuimmune_bionet.data.schema import TERRITORY_COUNT, TERRITORY_ORDER
from vascuimmune_bionet.data.vascular_graph import GRAPH_TERRITORY_ARTERIOLAR, GRAPH_TERRITORY_VENULAR
from vascuimmune_bionet.utils.tensor import tensor_call

VESSEL_TERRITORY_TO_GRAPH_SLOT: dict[int, int] = {
    TERRITORY_ORDER.index("arteriolar"): GRAPH_TERRITORY_ARTERIOLAR,
    TERRITORY_ORDER.index("venular"): GRAPH_TERRITORY_VENULAR,
}


@dataclass(frozen=True)
class FusionConfig:
    texture_dim: int
    graph_dim: int
    output_dim: int
    hidden_dim: int = 256
    dropout: float = 0.0


class MorphologyGatedFusion(nn.Module):
    def __init__(self, config: FusionConfig) -> None:
        super().__init__()
        self.config = config
        self.texture_projection = nn.Linear(config.texture_dim, config.output_dim)
        self.graph_projection = nn.Linear(config.graph_dim, config.output_dim)
        self.gate_texture = nn.Linear(config.texture_dim, config.output_dim)
        self.gate_graph = nn.Linear(config.graph_dim, config.output_dim)
        self.gate_bias = nn.Parameter(torch.zeros(TERRITORY_COUNT, config.output_dim))
        self.vessel_territories = tuple(sorted(VESSEL_TERRITORY_TO_GRAPH_SLOT))

    def forward(self, texture_pool: torch.Tensor, graph_pool: torch.Tensor) -> torch.Tensor:
        if texture_pool.shape[1] != TERRITORY_COUNT:
            raise ValueError("texture pooling must return one vector per territory")
        batch = texture_pool.shape[0]
        projected_texture = tensor_call(self.texture_projection, texture_pool)
        projected_graph = tensor_call(self.graph_projection, graph_pool)
        gate_texture = tensor_call(self.gate_texture, texture_pool)
        gate_graph = tensor_call(self.gate_graph, graph_pool)
        fused = projected_texture.clone()
        for territory, slot in VESSEL_TERRITORY_TO_GRAPH_SLOT.items():
            gate = torch.sigmoid(gate_texture[:, territory] + gate_graph[:, slot] + self.gate_bias[territory])
            fused[:, territory] = (
                gate * projected_graph[:, slot] + (1.0 - gate) * projected_texture[:, territory]
            )
        return fused.view(batch, TERRITORY_COUNT, self.config.output_dim)

    def gate_activation(self, texture_pool: torch.Tensor, graph_pool: torch.Tensor) -> torch.Tensor:
        gate_texture = tensor_call(self.gate_texture, texture_pool)
        gate_graph = tensor_call(self.gate_graph, graph_pool)
        gates = torch.zeros(
            texture_pool.shape[0], TERRITORY_COUNT, self.config.output_dim, device=texture_pool.device
        )
        for territory, slot in VESSEL_TERRITORY_TO_GRAPH_SLOT.items():
            gates[:, territory] = torch.sigmoid(
                gate_texture[:, territory] + gate_graph[:, slot] + self.gate_bias[territory]
            )
        return gates


class LateConcatenationFusion(nn.Module):
    def __init__(self, config: FusionConfig) -> None:
        super().__init__()
        self.config = config
        self.projection = nn.Sequential(
            nn.Linear(config.texture_dim + config.graph_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.output_dim),
        )

    def forward(self, texture_pool: torch.Tensor, graph_pool: torch.Tensor) -> torch.Tensor:
        global_texture = texture_pool.mean(dim=1)
        global_graph = graph_pool.mean(dim=1)
        fused = tensor_call(self.projection, torch.cat([global_texture, global_graph], dim=-1))
        return fused.unsqueeze(1).expand(-1, TERRITORY_COUNT, -1)


class AllocationHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.territory_bias = nn.Parameter(torch.zeros(TERRITORY_COUNT))
        self.content = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, territory_embeddings: torch.Tensor) -> torch.Tensor:
        content_logits = tensor_call(self.content, territory_embeddings).squeeze(-1)
        logits = content_logits + self.territory_bias.unsqueeze(0)
        return logits.softmax(dim=-1)


def fuse_territories(territory_embeddings: torch.Tensor, allocation: torch.Tensor) -> torch.Tensor:
    return (territory_embeddings * allocation.unsqueeze(-1)).sum(dim=1)


def uniform_allocation(batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.full((batch_size, TERRITORY_COUNT), 1.0 / TERRITORY_COUNT, device=device, dtype=dtype)


def fusion_capacity(module: nn.Module) -> dict[str, float]:
    return {
        "trainable_parameters": float(
            sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
        ),
        "territories": float(TERRITORY_COUNT),
    }
