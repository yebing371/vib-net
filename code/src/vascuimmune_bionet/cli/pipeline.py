from __future__ import annotations

from collections.abc import Sequence

import torch

from vascuimmune_bionet.data.cohort import PreparedEntry
from vascuimmune_bionet.data.graph_features import GraphFeatureBuilder
from vascuimmune_bionet.losses.objective import ObjectiveConfig
from vascuimmune_bionet.models.encoder import VascuImmuneBioNet
from vascuimmune_bionet.models.registry import build_encoder
from vascuimmune_bionet.training.builders import (
    to_encoder_config,
    to_optimizer_config,
    to_precision_config,
    to_schedule_config,
)
from vascuimmune_bionet.training.trainer import (
    AlignmentBatch,
    AlignmentTrainer,
    TrainerConfig,
    collate_alignment_batch,
)
from vascuimmune_bionet.utils.config import ExperimentSettings


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model_from_settings(settings: ExperimentSettings) -> VascuImmuneBioNet:
    return build_encoder(to_encoder_config(settings))


def build_trainer_from_settings(
    model: VascuImmuneBioNet,
    settings: ExperimentSettings,
    device: torch.device | None = None,
) -> AlignmentTrainer:
    resolved = device if device is not None else select_device()
    feature_builder = GraphFeatureBuilder()
    trainer_config = TrainerConfig(
        optimizer=to_optimizer_config(settings),
        schedule=to_schedule_config(settings),
        precision=to_precision_config(settings),
        objective=ObjectiveConfig(
            temperature=settings.model.temperature,
            age_penalty_weight=settings.model.age_penalty_weight,
        ),
        gradient_accumulation=settings.train.gradient_accumulation,
    )
    return AlignmentTrainer(
        model=model,
        config=trainer_config,
        feature_builder=feature_builder,
        device=resolved,
    )


def build_alignment_batches(
    entries: Sequence[PreparedEntry],
    batch_size: int,
    feature_builder: GraphFeatureBuilder | None = None,
) -> list[AlignmentBatch]:
    builder = feature_builder if feature_builder is not None else GraphFeatureBuilder()
    samples = [entry.sample for entry in entries]
    targets = torch.stack([entry.target for entry in entries], dim=0)
    weights = torch.tensor([entry.weight for entry in entries], dtype=torch.float32)
    batches: list[AlignmentBatch] = []
    for start in range(0, len(samples), max(batch_size, 1)):
        stop = min(start + batch_size, len(samples))
        batches.append(
            collate_alignment_batch(
                samples[start:stop], targets[start:stop], weights[start:stop], builder
            )
        )
    return batches
