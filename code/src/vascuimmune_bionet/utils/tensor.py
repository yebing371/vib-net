from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn


def tensor_call(module: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
    return cast(torch.Tensor, module(*args, **kwargs))


def tensor_pair(module: nn.Module, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return cast(tuple[torch.Tensor, torch.Tensor], module(*args, **kwargs))


def move_to(value: object, device: torch.device) -> object:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return value


def masked_mean(values: torch.Tensor, mask: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(epsilon)


def masked_amax(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    filled = torch.where(mask.unsqueeze(-1), values, torch.full_like(values, float("-inf")))
    return torch.nan_to_num(filled.amax(dim=1), neginf=0.0)


def safe_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    finite = torch.nan_to_num(logits, nan=0.0, neginf=-1e9)
    return torch.softmax(finite, dim=dim)


def flatten_leading(tensor: torch.Tensor, keep: int = 1) -> torch.Tensor:
    if tensor.dim() <= keep:
        return tensor
    leading = tensor.shape[: tensor.dim() - keep]
    count = 1
    for value in leading:
        count *= int(value)
    return tensor.reshape(count, *tensor.shape[tensor.dim() - keep :])


def count_parameters(module: torch.nn.Module, trainable_only: bool = True) -> int:
    parameters = module.parameters()
    return int(
        sum(parameter.numel() for parameter in parameters if parameter.requires_grad or not trainable_only)
    )


def replace_nan(value: float, fallback: float = 0.0) -> float:
    return fallback if math.isnan(value) else value


def detach_to_numpy(value: torch.Tensor) -> NDArray[np.float64]:
    return np.asarray(value.detach().cpu().numpy(), dtype=np.float64)


def normalize_rows(matrix: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    return cast(torch.Tensor, matrix / matrix.norm(dim=-1, keepdim=True).clamp_min(epsilon))
