from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from vascuimmune_bionet.data.graph_features import GraphFeatureBuilder
from vascuimmune_bionet.data.schema import FundusSample, SegmentGraph, TerritoryMasks
from vascuimmune_bionet.losses.alignment import retrieval_accuracy
from vascuimmune_bionet.losses.objective import ObjectiveConfig, ObjectiveTerms, alignment_objective
from vascuimmune_bionet.models.age_subspace import AgeSubspace
from vascuimmune_bionet.models.encoder import VascuImmuneBioNet
from vascuimmune_bionet.models.geometry_branch import collate_graphs
from vascuimmune_bionet.training.amp import PrecisionConfig, autocast_context, build_grad_scaler
from vascuimmune_bionet.training.optim import (
    OptimizerConfig,
    build_adamw,
    clip_gradients,
    parameter_update_magnitude,
    snapshot_parameters,
)
from vascuimmune_bionet.training.scheduler import ScheduleConfig, build_scheduler

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlignmentBatch:
    images: torch.Tensor
    masks: TerritoryMasks
    graph_batch: object
    targets: torch.Tensor
    weights: torch.Tensor
    participant_ids: tuple[str, ...]

    @property
    def size(self) -> int:
        return int(self.images.shape[0])


@dataclass
class EpochHistory:
    losses: list[float] = field(default_factory=list)
    alignment_losses: list[float] = field(default_factory=list)
    age_penalties: list[float] = field(default_factory=list)
    gradient_norms: list[float] = field(default_factory=list)
    update_magnitudes: list[float] = field(default_factory=list)
    learning_rates: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, list[float]]:
        return {
            "loss": self.losses,
            "alignment_loss": self.alignment_losses,
            "age_penalty": self.age_penalties,
            "gradient_norm": self.gradient_norms,
            "update_magnitude": self.update_magnitudes,
            "learning_rate": self.learning_rates,
        }


@dataclass(frozen=True)
class TrainerConfig:
    optimizer: OptimizerConfig
    schedule: ScheduleConfig
    precision: PrecisionConfig
    objective: ObjectiveConfig
    gradient_accumulation: int = 1
    shuffle_labels: bool = False
    maximum_steps: int | None = None


def collate_alignment_batch(
    samples: Sequence[FundusSample],
    targets: torch.Tensor,
    weights: torch.Tensor,
    feature_builder: GraphFeatureBuilder,
) -> AlignmentBatch:
    if targets.shape[0] != len(samples) or weights.shape[0] != len(samples):
        raise ValueError("targets and weights must carry one row per sample")
    images = torch.stack([sample.image for sample in samples], dim=0)
    masks = TerritoryMasks.stack([sample.masks for sample in samples])
    graphs: list[SegmentGraph] = [sample.graph for sample in samples]
    return AlignmentBatch(
        images=images,
        masks=masks,
        graph_batch=collate_graphs(graphs, feature_builder, images.device),
        targets=targets,
        weights=weights,
        participant_ids=tuple(sample.participant_id for sample in samples),
    )


class AlignmentTrainer:
    def __init__(
        self,
        model: VascuImmuneBioNet,
        config: TrainerConfig,
        feature_builder: GraphFeatureBuilder,
        subspace: AgeSubspace | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.feature_builder = feature_builder
        self.subspace = subspace if subspace is not None else model.age_subspace
        self.device = device if device is not None else torch.device("cpu")
        self.model.to(self.device)
        self.optimizer = build_adamw(self.model, config.optimizer)
        self.scaler = build_grad_scaler(config.precision)
        self.scheduler = build_scheduler(
            self.optimizer,
            ScheduleConfig(
                name=config.schedule.name,
                learning_rate=config.schedule.learning_rate,
                minimum_learning_rate=config.schedule.minimum_learning_rate,
                epochs=max(config.schedule.epochs, 1),
                warmup_epochs=config.schedule.warmup_epochs,
                steps_per_epoch=max(config.schedule.steps_per_epoch, 1),
            ),
        )
        self.history = EpochHistory()
        self.global_step = 0

    def move_batch(self, batch: AlignmentBatch) -> AlignmentBatch:
        return AlignmentBatch(
            images=batch.images.to(self.device),
            masks=batch.masks.to(self.device),
            graph_batch=batch.graph_batch.to(self.device)
            if hasattr(batch.graph_batch, "to")
            else batch.graph_batch,
            targets=batch.targets.to(self.device),
            weights=batch.weights.to(self.device),
            participant_ids=batch.participant_ids,
        )

    def prepare_targets(self, targets: torch.Tensor) -> torch.Tensor:
        if not self.config.shuffle_labels:
            return targets
        permutation = torch.randperm(targets.shape[0], device=targets.device)
        return targets[permutation]

    def loss_terms(self, batch: AlignmentBatch) -> ObjectiveTerms:
        outputs = self.model(batch.images, batch.masks, batch.graph_batch)
        prediction = self.model.program_prediction(outputs)
        program_predictions = prediction if prediction is not None else outputs.embedding
        targets = self.prepare_targets(batch.targets)
        targets = targets.to(program_predictions.dtype)
        weights = batch.weights.to(program_predictions.dtype)
        if not self.model.ablation.reliability_weighting:
            weights = torch.ones_like(weights)
        subspace = self.subspace if self.model.ablation.age_orthogonality else None
        return alignment_objective(
            outputs.embedding, program_predictions, targets, weights, self.config.objective, subspace
        )

    def step(self, batch: AlignmentBatch, accumulate: bool = False) -> float:
        self.model.train()
        with autocast_context(self.config.precision):
            terms = self.loss_terms(batch)
            scaled_loss = terms.total / max(self.config.gradient_accumulation, 1)
        if self.scaler.is_enabled():
            torch.autograd.backward(self.scaler.scale(scaled_loss))
        else:
            torch.autograd.backward(scaled_loss)
        return float(terms.total.detach().item())

    def optimizer_step(self) -> dict[str, float]:
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        norm = clip_gradients(self.model, self.config.optimizer.gradient_clip_norm)
        before = snapshot_parameters(self.model)
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        return {
            "gradient_norm": norm,
            "update_magnitude": parameter_update_magnitude(before, self.model),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    def fit_batches(self, batches: Sequence[AlignmentBatch]) -> float:
        total = 0.0
        for index, batch in enumerate(batches):
            moved = self.move_batch(batch)
            total += self.step(moved)
            if (index + 1) % max(self.config.gradient_accumulation, 1) == 0:
                self.optimizer_step()
        return total / max(len(batches), 1)

    def fit_epoch(self, batches: Sequence[AlignmentBatch], epoch: int) -> float:
        epoch_losses: list[float] = []
        for index, batch in enumerate(batches):
            if self.config.maximum_steps is not None and index >= self.config.maximum_steps:
                break
            moved = self.move_batch(batch)
            with autocast_context(self.config.precision):
                terms = self.loss_terms(moved)
            reduction = 1.0 / max(self.config.gradient_accumulation, 1)
            if self.scaler.is_enabled():
                torch.autograd.backward(self.scaler.scale(terms.total * reduction))
            else:
                torch.autograd.backward(terms.total * reduction)
            epoch_losses.append(float(terms.total.detach().item()))
            if (index + 1) % max(self.config.gradient_accumulation, 1) == 0:
                statistics = self.optimizer_step()
                self.history.gradient_norms.append(statistics["gradient_norm"])
                self.history.update_magnitudes.append(statistics["update_magnitude"])
                self.history.learning_rates.append(statistics["learning_rate"])
            self.history.alignment_losses.append(float(terms.alignment.loss.detach().item()))
            self.history.age_penalties.append(
                0.0 if terms.age is None else float(terms.age.penalty.detach().item())
            )
        if epoch_losses and len(epoch_losses) % max(self.config.gradient_accumulation, 1) != 0:
            statistics = self.optimizer_step()
            self.history.gradient_norms.append(statistics["gradient_norm"])
            self.history.update_magnitudes.append(statistics["update_magnitude"])
            self.history.learning_rates.append(statistics["learning_rate"])
        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        self.history.losses.append(mean_loss)
        LOGGER.info("epoch %d mean alignment loss %.6f", epoch, mean_loss)
        return mean_loss

    def fit(
        self,
        batches: Sequence[AlignmentBatch],
        epochs: int,
    ) -> EpochHistory:
        for epoch in range(epochs):
            self.model.train()
            self.fit_epoch(batches, epoch)
        return self.history

    def evaluate_batch(self, batch: AlignmentBatch) -> dict[str, float]:
        self.model.eval()
        with torch.no_grad(), autocast_context(self.config.precision):
            moved = self.move_batch(batch)
            outputs = self.model(moved.images, moved.masks, moved.graph_batch)
            prediction = self.model.program_prediction(outputs)
            program_predictions = prediction if prediction is not None else outputs.embedding
            targets = moved.targets.to(program_predictions.dtype)
            terms = alignment_objective(
                outputs.embedding,
                program_predictions,
                targets,
                moved.weights.to(program_predictions.dtype),
                self.config.objective,
                self.subspace if self.model.ablation.age_orthogonality else None,
            )
            metrics = retrieval_accuracy(program_predictions, targets, self.config.objective.temperature)
        metrics["loss"] = float(terms.total.item())
        return metrics

    def allocation_profile(self, batch: AlignmentBatch) -> NDArray[np.float64]:
        self.model.eval()
        with torch.no_grad(), autocast_context(self.config.precision):
            moved = self.move_batch(batch)
            outputs = self.model(moved.images, moved.masks, moved.graph_batch)
        return cast(
            NDArray[np.float64], np.asarray(outputs.allocation.mean(dim=0).cpu().numpy(), dtype=np.float64)
        )


def build_trainer(
    model: VascuImmuneBioNet,
    optimizer_config: OptimizerConfig,
    schedule_config: ScheduleConfig,
    precision_config: PrecisionConfig,
    objective_config: ObjectiveConfig,
    feature_builder: GraphFeatureBuilder,
    device: torch.device,
    shuffle_labels: bool = False,
    gradient_accumulation: int = 1,
) -> AlignmentTrainer:
    return AlignmentTrainer(
        model=model,
        config=TrainerConfig(
            optimizer=optimizer_config,
            schedule=schedule_config,
            precision=precision_config,
            objective=objective_config,
            gradient_accumulation=gradient_accumulation,
            shuffle_labels=shuffle_labels,
        ),
        feature_builder=feature_builder,
        device=device,
    )


def count_trainable(module: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad))
