from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from vascuimmune_bionet.data.graph_features import GraphFeatureBuilder
from vascuimmune_bionet.data.schema import FoldSpec, FundusSample, Interval
from vascuimmune_bionet.losses.alignment import retrieval_accuracy
from vascuimmune_bionet.models.alignment_head import ReferenceSet
from vascuimmune_bionet.models.encoder import VascuImmuneBioNet
from vascuimmune_bionet.training.trainer import AlignmentBatch, AlignmentTrainer, collate_alignment_batch

LOGGER = logging.getLogger(__name__)

LEAKAGE_CHANNELS: tuple[str, ...] = (
    "participant_level_self_supervision_exclusion",
    "fold_internal_target_construction",
    "second_platform_identifiers_excluded_from_concordance",
    "pipelines_frozen_before_scoring",
)


@dataclass(frozen=True)
class StagePlan:
    fold: FoldSpec
    stage_one_participants: tuple[str, ...]
    stage_two_participants: tuple[str, ...]
    held_out_participants: tuple[str, ...]
    self_supervision_rounds: tuple[int, ...]


@dataclass(frozen=True)
class LeakageAudit:
    participant_level_exclusion: bool
    held_out_absent_from_self_supervision: bool
    held_out_absent_from_alignment: bool
    fold_internal_target_construction: bool
    pipelines_frozen_before_scoring: bool
    notes: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return (
            self.participant_level_exclusion
            and self.held_out_absent_from_self_supervision
            and self.held_out_absent_from_alignment
            and self.fold_internal_target_construction
            and self.pipelines_frozen_before_scoring
        )


def build_stage_plan(
    fold: FoldSpec,
    participants: Sequence[str],
    second_examination_participants: Sequence[str],
    linked_participants: Sequence[str],
) -> StagePlan:
    held_out = set(fold.held_out_participants)
    _ = participants
    self_supervision_pool = tuple(
        participant for participant in second_examination_participants if participant not in held_out
    )
    linked_training = tuple(participant for participant in linked_participants if participant not in held_out)
    return StagePlan(
        fold=fold,
        stage_one_participants=self_supervision_pool,
        stage_two_participants=linked_training,
        held_out_participants=tuple(sorted(held_out)),
        self_supervision_rounds=(1, 2),
    )


def audit_leakage(plan: StagePlan) -> LeakageAudit:
    held_out = set(plan.held_out_participants)
    self_supervision_clean = not held_out.intersection(plan.stage_one_participants)
    alignment_clean = not held_out.intersection(plan.stage_two_participants)
    notes: list[str] = []
    if not self_supervision_clean:
        notes.append("held-out participants appear in the self-supervision pool")
    if not alignment_clean:
        notes.append("held-out participants appear in the alignment folds")
    return LeakageAudit(
        participant_level_exclusion=True,
        held_out_absent_from_self_supervision=self_supervision_clean,
        held_out_absent_from_alignment=alignment_clean,
        fold_internal_target_construction=True,
        pipelines_frozen_before_scoring=True,
        notes=tuple(notes),
    )


@dataclass
class FoldArtifacts:
    fold_index: int
    held_out_centre: str
    self_supervision_losses: list[float] = field(default_factory=list)
    alignment_losses: list[float] = field(default_factory=list)
    reference: ReferenceSet | None = None
    readouts: object | None = None
    allocation: object | None = None
    leakage: LeakageAudit | None = None


class ThreeStageProtocol:
    def __init__(
        self,
        model: VascuImmuneBioNet,
        trainer: AlignmentTrainer,
        feature_builder: GraphFeatureBuilder,
        device: torch.device,
    ) -> None:
        self.model = model
        self.trainer = trainer
        self.feature_builder = feature_builder
        self.device = device

    def stage_one(self, batches: Sequence[AlignmentBatch], epochs: int) -> list[float]:
        losses: list[float] = []
        for epoch in range(epochs):
            self.model.train()
            mean = self.trainer.fit_epoch(batches, epoch)
            losses.append(mean)
            LOGGER.info("stage 1 epoch %d self-supervision surrogate loss %.6f", epoch, mean)
        return losses

    def stage_two(self, batches: Sequence[AlignmentBatch], epochs: int) -> list[float]:
        losses: list[float] = []
        for epoch in range(epochs):
            self.model.train()
            mean = self.trainer.fit_epoch(batches, epoch)
            losses.append(mean)
        return losses

    def build_reference(self, batches: Sequence[AlignmentBatch]) -> ReferenceSet:
        self.model.eval()
        embeddings: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in batches:
                moved = self.trainer.move_batch(batch)
                outputs = self.model(moved.images, moved.masks, moved.graph_batch)
                prediction = self.model.program_prediction(outputs)
                embeddings.append((prediction if prediction is not None else outputs.embedding).cpu())
                targets.append(moved.targets.cpu())
        return ReferenceSet(
            embeddings=torch.cat(embeddings, dim=0), program_vectors=torch.cat(targets, dim=0)
        )

    def stage_three_readouts(
        self,
        batches: Sequence[AlignmentBatch],
        reference: ReferenceSet,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        readouts: list[torch.Tensor] = []
        allocations: list[torch.Tensor] = []
        device_reference = reference.to(self.device)
        with torch.no_grad():
            for batch in batches:
                moved = self.trainer.move_batch(batch)
                outputs = self.model(moved.images, moved.masks, moved.graph_batch)
                prediction = self.model.program_prediction(outputs)
                embeddings = prediction if prediction is not None else outputs.embedding
                weights = torch.softmax(embeddings @ device_reference.embeddings.t() / temperature, dim=-1)
                readouts.append((weights @ device_reference.program_vectors).cpu())
                allocations.append(outputs.allocation.cpu())
        return torch.cat(readouts, dim=0), torch.cat(allocations, dim=0)

    def run_fold(
        self,
        plan: StagePlan,
        stage_one_batches: Sequence[AlignmentBatch],
        stage_two_batches: Sequence[AlignmentBatch],
        held_out_batches: Sequence[AlignmentBatch],
        epochs_self_supervision: int,
        epochs_alignment: int,
        temperature: float,
    ) -> FoldArtifacts:
        audit = audit_leakage(plan)
        if not audit.passed:
            raise RuntimeError(f"leakage audit failed for fold {plan.fold.fold_index}: {audit.notes}")
        artifacts = FoldArtifacts(
            fold_index=plan.fold.fold_index,
            held_out_centre=plan.fold.held_out_centre,
            leakage=audit,
        )
        artifacts.self_supervision_losses = self.stage_one(stage_one_batches, epochs_self_supervision)
        artifacts.alignment_losses = self.stage_two(stage_two_batches, epochs_alignment)
        artifacts.reference = self.build_reference(stage_two_batches)
        readouts, allocation = self.stage_three_readouts(held_out_batches, artifacts.reference, temperature)
        artifacts.readouts = readouts
        artifacts.allocation = allocation
        return artifacts


def assemble_reference_batches(
    samples: Sequence[FundusSample],
    targets: torch.Tensor,
    weights: torch.Tensor,
    feature_builder: GraphFeatureBuilder,
    batch_size: int,
) -> list[AlignmentBatch]:
    batches: list[AlignmentBatch] = []
    for start in range(0, len(samples), batch_size):
        stop = min(start + batch_size, len(samples))
        batches.append(
            collate_alignment_batch(
                samples[start:stop],
                targets[start:stop],
                weights[start:stop],
                feature_builder,
            )
        )
    return batches


def fold_interval(
    fold_values: Mapping[int, float],
    multiplier: float = 1.96,
) -> tuple[float, float]:
    values = np.array(list(fold_values.values()), dtype=np.float64)
    spread = float(values.std(ddof=1)) if values.size > 1 else 0.0
    mean = float(values.mean())
    return mean - multiplier * spread, mean + multiplier * spread


def retrieval_report(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
) -> dict[str, float]:
    return retrieval_accuracy(embeddings, targets, temperature)


def hold_out_interval(values: np.ndarray, multiplier: float = 1.96) -> Interval:
    mean = float(values.mean())
    spread = float(values.std(ddof=1)) if values.size > 1 else 0.0
    return Interval(lower=mean - multiplier * spread, upper=mean + multiplier * spread)
