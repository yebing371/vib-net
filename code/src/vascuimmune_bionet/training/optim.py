from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    gradient_clip_norm: float | None = 1.0
    exclude_bias_and_norm_from_decay: bool = True


def build_adamw(
    module: nn.Module,
    config: OptimizerConfig,
) -> torch.optim.AdamW:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        if config.exclude_bias_and_norm_from_decay and (parameter.ndim <= 1 or name.endswith("bias")):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=config.learning_rate,
        betas=config.betas,
        eps=config.epsilon,
    )


def clip_gradients(module: nn.Module, maximum_norm: float | None) -> float:
    if maximum_norm is None:
        return 0.0
    total = torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in module.parameters() if parameter.grad is not None],
        maximum_norm,
    )
    return float(total.item())


def gradient_norm(module: nn.Module) -> float:
    squared = 0.0
    for parameter in module.parameters():
        if parameter.grad is not None:
            squared += float(parameter.grad.detach().pow(2).sum().item())
    return math.sqrt(squared)


def parameter_update_magnitude(before: dict[str, torch.Tensor], module: nn.Module) -> float:
    total = 0.0
    for name, parameter in module.named_parameters():
        if name in before:
            total += float((parameter.detach() - before[name]).pow(2).sum().item())
    return math.sqrt(total)


def snapshot_parameters(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in module.named_parameters()}


def scaled_learning_rate(
    base_learning_rate: float,
    reference_batch_size: int,
    actual_batch_size: int,
    world_size: int = 1,
) -> float:
    effective = actual_batch_size * world_size
    return base_learning_rate * math.sqrt(effective / reference_batch_size)


def effective_batch_size(batch_size: int, gradient_accumulation: int, world_size: int) -> int:
    return batch_size * gradient_accumulation * world_size
