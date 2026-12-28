from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from vascuimmune_bionet.models.trunk import ProjectionHead
from vascuimmune_bionet.utils.tensor import tensor_call


@dataclass(frozen=True)
class SelfSupervisionConfig:
    input_dim: int
    hidden_dim: int = 1024
    bottleneck_dim: int = 128
    output_dim: int = 4096
    student_temperature: float = 0.1
    teacher_temperature: float = 0.04
    centre_momentum: float = 0.9
    teacher_momentum: float = 0.996
    global_crops: int = 2
    local_crops: int = 4


@dataclass(frozen=True)
class SelfSupervisionTerms:
    loss: torch.Tensor
    teacher_entropy: float
    student_entropy: float
    centre_norm: float
    teacher_temperature: float
    student_temperature: float
    global_view_count: int
    local_view_count: int


class SelfSupervisionHead(nn.Module):
    last_layer: nn.Module
    centre: torch.Tensor
    teacher_temperature_value: torch.Tensor
    student_temperature_value: torch.Tensor
    steps: torch.Tensor

    def __init__(self, config: SelfSupervisionConfig) -> None:
        super().__init__()
        self.config = config
        self.projection = ProjectionHead(config.input_dim, config.hidden_dim, config.bottleneck_dim)
        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(config.bottleneck_dim, config.output_dim, bias=False)
        )
        self.register_buffer("centre", torch.zeros(1, config.output_dim))
        self.register_buffer("teacher_temperature_value", torch.tensor(config.teacher_temperature))
        self.register_buffer("student_temperature_value", torch.tensor(config.student_temperature))
        self.register_buffer("steps", torch.zeros(1, dtype=torch.long))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return tensor_call(self.last_layer, tensor_call(self.projection, features))

    def set_temperatures(self, teacher: float, student: float) -> None:
        self.teacher_temperature_value.fill_(teacher)
        self.student_temperature_value.fill_(student)

    def schedule_temperatures(self, total_steps: int) -> None:
        progress = min(float(self.steps.item()) / max(total_steps, 1), 1.0)
        self.set_temperatures(
            self.config.teacher_temperature + 0.03 * progress,
            max(self.config.student_temperature - 0.05 * progress, 0.02),
        )

    def update_centre(self, teacher_logits: torch.Tensor) -> None:
        batch_mean = teacher_logits.mean(dim=0, keepdim=True)
        self.centre.mul_(self.config.centre_momentum).add_(
            batch_mean, alpha=1.0 - self.config.centre_momentum
        )

    def teacher_probabilities(self, teacher_logits: torch.Tensor) -> torch.Tensor:
        centred = teacher_logits - self.centre
        return torch.softmax(centred / self.teacher_temperature_value, dim=-1)

    def student_log_probabilities(self, student_logits: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.log_softmax(student_logits / self.student_temperature_value, dim=-1)


def cross_view_loss(
    student_log_probabilities: torch.Tensor,
    teacher_probabilities: torch.Tensor,
) -> torch.Tensor:
    return -(teacher_probabilities * student_log_probabilities).sum(dim=-1)


def entropy(probabilities: torch.Tensor) -> float:
    return float((-(probabilities.clamp_min(1e-8).log() * probabilities).sum(dim=-1)).mean().item())


def self_supervision_loss(
    head: SelfSupervisionHead,
    student_global: torch.Tensor,
    student_local: torch.Tensor,
    teacher_global: torch.Tensor,
    teacher_local: torch.Tensor | None = None,
) -> SelfSupervisionTerms:
    del teacher_local
    student_global_logits = head(student_global)
    student_local_logits = head(student_local) if student_local.numel() > 0 else student_local.reshape(0, 0)
    with torch.no_grad():
        teacher_logits = head(teacher_global.detach())
        teacher_probability = head.teacher_probabilities(teacher_logits)
    head.update_centre(teacher_logits.detach())
    head.steps.add_(1)
    student_log_probability = head.student_log_probabilities(student_global_logits)
    global_crop_count = student_global_logits.shape[0]
    total = torch.zeros((), device=student_global_logits.device)
    terms = 0
    for target in range(global_crop_count):
        for source in range(global_crop_count):
            if source == target:
                continue
            total = (
                total
                + cross_view_loss(
                    student_log_probability[source : source + 1], teacher_probability[target : target + 1]
                ).mean()
            )
            terms += 1
    global_loss = total / max(terms, 1)
    local_count = student_local_logits.shape[0]
    if local_count > 0:
        mean_teacher = teacher_probability.mean(dim=0, keepdim=True).expand(local_count, -1)
        local_loss = cross_view_loss(
            head.student_log_probabilities(student_local_logits), mean_teacher.detach()
        ).mean()
        loss = global_loss + local_loss
    else:
        local_loss = torch.zeros((), device=student_global_logits.device)
        loss = global_loss
    del local_loss
    return SelfSupervisionTerms(
        loss=loss,
        teacher_entropy=entropy(teacher_probability),
        student_entropy=entropy(student_log_probability.exp()),
        centre_norm=float(head.centre.norm().item()),
        teacher_temperature=float(head.teacher_temperature_value.item()),
        student_temperature=float(head.student_temperature_value.item()),
        global_view_count=global_crop_count,
        local_view_count=int(local_count),
    )


def cosine_momentum_schedule(base: float, final: float, step: int, total_steps: int) -> float:
    if total_steps <= 0:
        return base
    progress = min(max(step / total_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + float(torch.cos(torch.tensor(3.141592653589793 * progress))))
    return final - (final - base) * cosine


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, momentum: float) -> None:
    teacher_state = teacher.state_dict()
    student_state = student.state_dict()
    for name, value in student_state.items():
        if name not in teacher_state:
            continue
        target = teacher_state[name]
        if target.dtype.is_floating_point:
            target.mul_(momentum).add_(value.detach().to(target.dtype), alpha=1.0 - momentum)
        else:
            target.copy_(value.detach())
