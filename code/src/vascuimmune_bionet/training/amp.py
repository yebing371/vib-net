from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Literal

import torch
from torch.amp.grad_scaler import GradScaler

Precision = Literal["fp32", "fp16", "bf16", "tf32"]


@dataclass(frozen=True)
class PrecisionConfig:
    precision: Precision = "bf16"


def resolve_precision(requested: Precision) -> Precision:
    if requested == "fp16" and not torch.cuda.is_available():
        return "fp32"
    if requested == "bf16" and not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        return "fp32"
    return requested


def autocast_context(config: PrecisionConfig) -> AbstractContextManager[None]:
    precision = resolve_precision(config.precision)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if precision == "bf16":
        device = "cuda" if torch.cuda.is_available() else "mps"
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    return nullcontext()


def build_grad_scaler(config: PrecisionConfig) -> GradScaler:
    enabled = resolve_precision(config.precision) == "fp16"
    return GradScaler("cuda", enabled=enabled and torch.cuda.is_available())


def enable_tf32(enabled: bool) -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled


def precision_report(config: PrecisionConfig) -> dict[str, object]:
    resolved = resolve_precision(config.precision)
    return {
        "requested": config.precision,
        "resolved": resolved,
        "scaler_enabled": resolved == "fp16" and torch.cuda.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }


def dynamic_range_headroom(config: PrecisionConfig) -> float:
    table = {"fp32": 1.0, "tf32": 1.0, "bf16": 0.5, "fp16": 0.25}
    return table[resolve_precision(config.precision)]
