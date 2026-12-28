from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch.optim.lr_scheduler import LRScheduler


@dataclass(frozen=True)
class ScheduleConfig:
    name: Literal["cosine", "constant"] = "cosine"
    learning_rate: float = 1e-4
    minimum_learning_rate: float = 0.0
    epochs: int = 40
    warmup_epochs: int = 0
    steps_per_epoch: int = 1


class CosineWithWarmup(LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        epochs: int,
        steps_per_epoch: int,
        minimum_learning_rate: float,
        warmup_epochs: int = 0,
    ) -> None:
        self.total_steps = max(epochs * steps_per_epoch, 1)
        self.warmup_steps = max(warmup_epochs * steps_per_epoch, 0)
        self.minimum_learning_rate = minimum_learning_rate
        self.base_learning_rate = float(optimizer.param_groups[0]["lr"])
        super().__init__(optimizer, last_epoch=-1)

    def get_lr(self) -> list[float | torch.Tensor]:
        step = self.last_epoch
        if self.warmup_steps > 0 and step < self.warmup_steps:
            scale = (step + 1) / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
            progress = min(max(progress, 0.0), 1.0)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.minimum_learning_rate + (self.base_learning_rate - self.minimum_learning_rate) * scale
            for _ in self.optimizer.param_groups
        ]


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ScheduleConfig,
) -> LRScheduler | None:
    if config.name == "constant":
        return None
    return CosineWithWarmup(
        optimizer,
        epochs=config.epochs,
        steps_per_epoch=max(config.steps_per_epoch, 1),
        minimum_learning_rate=config.minimum_learning_rate,
        warmup_epochs=config.warmup_epochs,
    )


def learning_rate_trace(config: ScheduleConfig) -> list[float]:
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=config.learning_rate)
    scheduler = build_scheduler(optimizer, config)
    trace: list[float] = []
    total = config.epochs * max(config.steps_per_epoch, 1)
    for _ in range(total):
        if scheduler is not None:
            scheduler.step()
        trace.append(float(optimizer.param_groups[0]["lr"]))
    return trace


def reported_schedule(family: str) -> ScheduleConfig:
    table = {
        "vascuimmune_bionet": ScheduleConfig("cosine", 1e-4, 0.0, 40, 0),
        "foundation_linear_probe": ScheduleConfig("constant", 1e-3, 1e-3, 30, 0),
        "foundation_fine_tuned": ScheduleConfig("cosine", 1e-4, 0.0, 40, 0),
        "domain_foundation_model": ScheduleConfig("cosine", 1e-4, 0.0, 40, 0),
        "compute_light_foundation_model": ScheduleConfig("cosine", 1e-4, 0.0, 30, 0),
        "equal_budget_vessel_graph_fusion": ScheduleConfig("cosine", 1e-4, 0.0, 40, 0),
        "same_backbone_retinal_age_head": ScheduleConfig("cosine", 1e-4, 0.0, 40, 0),
    }
    if family not in table:
        raise KeyError(family)
    return table[family]


def reported_epoch_count(family: str) -> int:
    return reported_schedule(family).epochs
