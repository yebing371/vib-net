from __future__ import annotations

from typing import Literal, cast

from vascuimmune_bionet.models.encoder import EncoderConfig
from vascuimmune_bionet.models.trunk import TrunkConfig
from vascuimmune_bionet.training.amp import PrecisionConfig
from vascuimmune_bionet.training.optim import OptimizerConfig
from vascuimmune_bionet.training.scheduler import ScheduleConfig
from vascuimmune_bionet.utils.config import ExperimentSettings

PrecisionName = Literal["fp32", "fp16", "bf16", "tf32"]


def to_encoder_config(settings: ExperimentSettings) -> EncoderConfig:
    return EncoderConfig(
        trunk=TrunkConfig(
            image_size=settings.model.image_size,
            patch_size=settings.model.patch_size,
            embed_dim=settings.model.embed_dim,
            depth=settings.model.depth,
            num_heads=settings.model.num_heads,
        ),
        texture_dim=settings.model.texture_dim,
        graph_dim=settings.model.graph_dim,
        fusion_dim=settings.model.fusion_dim,
        program_dim=settings.model.program_dim,
        temperature=settings.model.temperature,
    )


def to_optimizer_config(settings: ExperimentSettings) -> OptimizerConfig:
    return OptimizerConfig(
        learning_rate=settings.train.learning_rate,
        weight_decay=settings.train.weight_decay,
        gradient_clip_norm=settings.train.gradient_clip_norm,
    )


def to_schedule_config(settings: ExperimentSettings) -> ScheduleConfig:
    return ScheduleConfig(
        name="cosine" if settings.train.schedule == "cosine" else "constant",
        learning_rate=settings.train.learning_rate,
        minimum_learning_rate=settings.train.minimum_learning_rate,
        epochs=settings.train.epochs,
        warmup_epochs=settings.train.warmup_epochs,
    )


def to_precision_config(settings: ExperimentSettings) -> PrecisionConfig:
    literal = settings.train.precision
    if literal not in {"fp32", "fp16", "bf16", "tf32"}:
        raise ValueError(f"unsupported precision {literal}")
    return PrecisionConfig(precision=cast(PrecisionName, literal))
