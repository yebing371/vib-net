from __future__ import annotations

from dataclasses import dataclass

import torch

from vascuimmune_bionet.data.schema import TERRITORY_COUNT, TERRITORY_ORDER, TerritoryMasks


@dataclass(frozen=True)
class TokenGrid:
    dimension: int
    grid_height: int
    grid_width: int

    @property
    def token_count(self) -> int:
        return self.grid_height * self.grid_width

    @property
    def patch_size(self) -> int:
        return self.dimension // max(self.grid_width, 1)


def resize_masks_to_grid(
    masks: TerritoryMasks,
    grid_height: int,
    grid_width: int,
) -> torch.Tensor:
    stacked = torch.stack([mask.to(torch.float32) for mask in masks.ordered()], dim=0)
    if not masks.batched:
        stacked = stacked.unsqueeze(0)
    resized = torch.nn.functional.adaptive_avg_pool2d(stacked, (grid_height, grid_width))
    if masks.batched:
        return resized.reshape(stacked.shape[0], TERRITORY_COUNT, grid_height * grid_width)
    return resized.squeeze(0).reshape(TERRITORY_COUNT, grid_height * grid_width)


def hard_territory_assignment(
    masks: TerritoryMasks,
    grid_height: int,
    grid_width: int,
) -> torch.Tensor:
    soft = resize_masks_to_grid(masks, grid_height, grid_width)
    return soft.argmax(dim=-2 if soft.dim() == 3 else 0)


def pool_tokens_over_territories(
    tokens: torch.Tensor,
    masks: TerritoryMasks,
    grid_height: int,
    grid_width: int,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    if tokens.dim() != 3:
        raise ValueError("tokens must be batch by token by channel")
    if tokens.shape[1] != grid_height * grid_width:
        raise ValueError("token count must equal the patch grid size")
    weights = resize_masks_to_grid(masks, grid_height, grid_width)
    if weights.dim() == 2:
        weights = weights.unsqueeze(0).expand(tokens.shape[0], -1, -1)
    normalised = weights / weights.sum(dim=-1, keepdim=True).clamp_min(epsilon)
    return normalised @ tokens


def soft_territory_weights(
    masks: TerritoryMasks,
    grid_height: int,
    grid_width: int,
    temperature: float = 0.1,
) -> torch.Tensor:
    logits = resize_masks_to_grid(masks, grid_height, grid_width) / temperature
    dimension = 1 if logits.dim() == 3 else 0
    return torch.softmax(logits, dim=dimension)


def territory_token_mass(
    masks: TerritoryMasks,
    grid_height: int,
    grid_width: int,
) -> torch.Tensor:
    weights = resize_masks_to_grid(masks, grid_height, grid_width)
    return weights.sum(dim=-1)


def territory_index(name: str) -> int:
    if name not in TERRITORY_ORDER:
        raise KeyError(name)
    return TERRITORY_ORDER.index(name)


def flatten_fusion_inputs(territory_tokens: torch.Tensor, graph_tokens: torch.Tensor) -> torch.Tensor:
    if territory_tokens.shape[0] != graph_tokens.shape[0]:
        raise ValueError("territory and graph token counts must agree")
    return torch.cat([territory_tokens, graph_tokens], dim=-1)
