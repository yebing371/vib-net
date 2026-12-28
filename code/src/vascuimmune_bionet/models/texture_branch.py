from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from vascuimmune_bionet.data.schema import TERRITORY_COUNT, TerritoryMasks
from vascuimmune_bionet.data.texture_tokens import resize_masks_to_grid
from vascuimmune_bionet.utils.tensor import tensor_call


@dataclass(frozen=True)
class TextureBranchConfig:
    embed_dim: int
    output_dim: int
    hidden_dim: int = 256
    dropout: float = 0.0


class TextureBranch(nn.Module):
    def __init__(self, config: TextureBranchConfig) -> None:
        super().__init__()
        self.config = config
        self.territory_embedding = nn.Parameter(torch.zeros(TERRITORY_COUNT, config.embed_dim))
        self.projection = nn.Sequential(
            nn.Linear(config.embed_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.output_dim),
        )
        nn.init.trunc_normal_(self.territory_embedding, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,
        masks: TerritoryMasks | None,
        grid_height: int,
        grid_width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if masks is None:
            weights = torch.full(
                (TERRITORY_COUNT, tokens.shape[1]),
                1.0 / TERRITORY_COUNT,
                dtype=tokens.dtype,
                device=tokens.device,
            )
        else:
            weights = resize_masks_to_grid(masks, grid_height, grid_width)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pooled = weights @ tokens
        mass = weights.sum(dim=-1)
        enriched = pooled + self.territory_embedding.unsqueeze(0)
        return tensor_call(self.projection, enriched), mass


def global_texture_pool(tokens: torch.Tensor) -> torch.Tensor:
    return tokens.mean(dim=1)


def texture_branch_capacity(branch: TextureBranch) -> dict[str, float]:
    return {
        "trainable_parameters": float(
            sum(parameter.numel() for parameter in branch.parameters() if parameter.requires_grad)
        ),
        "territories": float(TERRITORY_COUNT),
        "output_dim": float(branch.config.output_dim),
    }
