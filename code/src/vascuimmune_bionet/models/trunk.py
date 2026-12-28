from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from vascuimmune_bionet.utils.tensor import tensor_call


@dataclass(frozen=True)
class TrunkConfig:
    image_size: int = 448
    patch_size: int = 16
    embed_dim: int = 384
    depth: int = 8
    num_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attention_dropout: float = 0.0

    @property
    def grid_height(self) -> int:
        return self.image_size // self.patch_size

    @property
    def grid_width(self) -> int:
        return self.image_size // self.patch_size

    @property
    def token_count(self) -> int:
        return self.grid_height * self.grid_width


class PatchEmbedding(nn.Module):
    def __init__(self, config: TrunkConfig) -> None:
        super().__init__()
        self.projection = nn.Conv2d(
            3,
            config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
        )
        self.config = config

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        embedded = tensor_call(self.projection, images)
        return embedded.flatten(2).transpose(1, 2)


class AttentionBlock(nn.Module):
    def __init__(self, config: TrunkConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        self.scale = float(self.head_dim) ** -0.5
        self.query = nn.Linear(config.embed_dim, config.embed_dim)
        self.key = nn.Linear(config.embed_dim, config.embed_dim)
        self.value = nn.Linear(config.embed_dim, config.embed_dim)
        self.output = nn.Linear(config.embed_dim, config.embed_dim)
        self.attention_dropout = nn.Dropout(config.attention_dropout)
        self.projection_dropout = nn.Dropout(config.dropout)
        self.norm_first = nn.LayerNorm(config.embed_dim)
        self.norm_second = nn.LayerNorm(config.embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(config.embed_dim, int(config.embed_dim * config.mlp_ratio)),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(int(config.embed_dim * config.mlp_ratio), config.embed_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, length, _ = tokens.shape
        normalized = tensor_call(self.norm_first, tokens)
        query = (
            tensor_call(self.query, normalized)
            .reshape(batch, length, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        key = (
            tensor_call(self.key, normalized)
            .reshape(batch, length, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        value = (
            tensor_call(self.value, normalized)
            .reshape(batch, length, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        logits = (query @ key.transpose(-2, -1)) * self.scale
        weights = tensor_call(self.attention_dropout, logits.softmax(dim=-1))
        attended = (weights @ value).transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)
        tokens = tokens + tensor_call(self.projection_dropout, tensor_call(self.output, attended))
        return tokens + tensor_call(self.mlp, tensor_call(self.norm_second, tokens))


class VisionTransformerTrunk(nn.Module):
    def __init__(self, config: TrunkConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else TrunkConfig()
        self.patch_embedding = PatchEmbedding(self.config)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.config.embed_dim))
        self.positional = nn.Parameter(torch.zeros(1, self.config.token_count + 1, self.config.embed_dim))
        self.blocks = nn.ModuleList([AttentionBlock(self.config) for _ in range(self.config.depth)])
        self.norm = nn.LayerNorm(self.config.embed_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.positional, std=0.02)

    @property
    def grid(self) -> tuple[int, int]:
        return (self.config.grid_height, self.config.grid_width)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patch_tokens = self.patch_embedding(images)
        cls = self.cls_token.expand(patch_tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, patch_tokens], dim=1) + self.positional
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        return tokens[:, 1:], tokens[:, 0]


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, layers: int = 3) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        current = input_dim
        for _ in range(layers - 1):
            modules.extend([nn.Linear(current, hidden_dim), nn.GELU()])
            current = hidden_dim
        modules.append(nn.Linear(current, output_dim))
        self.network = nn.Sequential(*modules)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return tensor_call(self.network, features)


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def trunk_capacity_report(trunk: VisionTransformerTrunk) -> dict[str, float]:
    return {
        "trainable_parameters": float(parameter_count(trunk)),
        "embed_dim": float(trunk.config.embed_dim),
        "depth": float(trunk.config.depth),
        "token_count": float(trunk.config.token_count),
        "head_dim": float(trunk.config.embed_dim // trunk.config.num_heads),
    }
