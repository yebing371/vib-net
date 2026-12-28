from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import nn

from vascuimmune_bionet.data.schema import MODULE_COUNT, TERRITORY_COUNT, TerritoryMasks
from vascuimmune_bionet.models.age_subspace import AgeSubspace
from vascuimmune_bionet.models.alignment_head import AlignmentHeadConfig, CrossCompartmentAlignmentHead
from vascuimmune_bionet.models.geometry_branch import (
    GeometryBranch,
    GeometryBranchConfig,
    PaddedGraphBatch,
)
from vascuimmune_bionet.models.graph_attention import (
    EqualBudgetGraphAttentionFusion,
    GraphAttentionFusionConfig,
)
from vascuimmune_bionet.models.morphology_gate import (
    AllocationHead,
    FusionConfig,
    LateConcatenationFusion,
    MorphologyGatedFusion,
    fuse_territories,
    uniform_allocation,
)
from vascuimmune_bionet.models.texture_branch import TextureBranch, TextureBranchConfig
from vascuimmune_bionet.models.trunk import TrunkConfig, VisionTransformerTrunk
from vascuimmune_bionet.utils.tensor import tensor_call, tensor_pair

GeometryMode = Literal["territory_resolved", "whole_tree", "absent"]
TextureMode = Literal["territory_pooled", "absent"]
FusionKind = Literal["morphology_gate", "late_concat", "graph_attention"]


@dataclass(frozen=True)
class AblationSpec:
    geometry_mode: GeometryMode = "territory_resolved"
    texture_mode: TextureMode = "territory_pooled"
    fusion_kind: FusionKind = "morphology_gate"
    alignment_head: bool = True
    program_vector_target: bool = True
    continued_self_supervision: bool = True
    reliability_weighting: bool = True
    age_orthogonality: bool = True
    initialize_from_scratch: bool = False
    shuffle_labels: bool = False

    @property
    def uses_geometry(self) -> bool:
        return self.geometry_mode != "absent"

    @property
    def uses_texture(self) -> bool:
        return self.texture_mode != "absent"

    @property
    def uses_territories(self) -> bool:
        return self.fusion_kind != "late_concat" and (self.uses_geometry or self.uses_texture)


def full_model() -> AblationSpec:
    return AblationSpec()


def without_alignment_head() -> AblationSpec:
    return replace(full_model(), alignment_head=False)


def scalar_target_instead_of_program_vector() -> AblationSpec:
    return replace(full_model(), program_vector_target=False)


def without_territory_resolved_geometry() -> AblationSpec:
    return replace(full_model(), geometry_mode="whole_tree")


def without_texture_branch() -> AblationSpec:
    return replace(full_model(), texture_mode="absent")


def without_continued_self_supervision() -> AblationSpec:
    return replace(full_model(), continued_self_supervision=False)


def late_concatenation_fusion() -> AblationSpec:
    return replace(full_model(), fusion_kind="late_concat")


def without_reliability_weighting() -> AblationSpec:
    return replace(full_model(), reliability_weighting=False)


def without_age_orthogonality() -> AblationSpec:
    return replace(full_model(), age_orthogonality=False)


def equal_budget_graph_attention() -> AblationSpec:
    return replace(full_model(), fusion_kind="graph_attention")


def trunk_swap_spec() -> AblationSpec:
    return replace(full_model(), continued_self_supervision=False)


def plain_trunk() -> AblationSpec:
    return replace(
        full_model(),
        geometry_mode="absent",
        texture_mode="absent",
        alignment_head=False,
        fusion_kind="late_concat",
    )


def random_initialized_encoder() -> AblationSpec:
    return replace(full_model(), initialize_from_scratch=True)


def shuffled_label_control() -> AblationSpec:
    return replace(full_model(), shuffle_labels=True)


def joint_removal(specs: tuple[AblationSpec, ...]) -> AblationSpec:
    combined = full_model()
    for spec in specs:
        combined = replace(
            combined,
            geometry_mode="absent" if spec.geometry_mode == "absent" else combined.geometry_mode,
            texture_mode="absent" if spec.texture_mode == "absent" else combined.texture_mode,
            fusion_kind="late_concat" if spec.fusion_kind == "late_concat" else combined.fusion_kind,
            alignment_head=combined.alignment_head and spec.alignment_head,
            program_vector_target=combined.program_vector_target and spec.program_vector_target,
            continued_self_supervision=(
                combined.continued_self_supervision and spec.continued_self_supervision
            ),
            reliability_weighting=combined.reliability_weighting and spec.reliability_weighting,
            age_orthogonality=combined.age_orthogonality and spec.age_orthogonality,
        )
    return combined


@dataclass(frozen=True)
class EncoderConfig:
    trunk: TrunkConfig
    texture_dim: int = 256
    graph_dim: int = 192
    fusion_dim: int = 384
    program_dim: int = MODULE_COUNT
    temperature: float = 0.07
    ablation: AblationSpec = AblationSpec()


@dataclass(frozen=True)
class EncoderOutput:
    embedding: torch.Tensor
    allocation: torch.Tensor
    territory_embeddings: torch.Tensor
    cls_token: torch.Tensor
    texture_pool: torch.Tensor
    graph_pool: torch.Tensor


class VascuImmuneBioNet(nn.Module):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.trunk = VisionTransformerTrunk(config.trunk)
        self.ablation = config.ablation
        self.texture_branch: TextureBranch | None = None
        if self.ablation.uses_texture:
            self.texture_branch = TextureBranch(
                TextureBranchConfig(
                    embed_dim=config.trunk.embed_dim,
                    output_dim=config.texture_dim,
                    hidden_dim=config.texture_dim,
                )
            )
        self.geometry_branch: GeometryBranch | None = None
        if self.ablation.uses_geometry:
            self.geometry_branch = GeometryBranch(
                GeometryBranchConfig(output_dim=config.graph_dim, embed_dim=config.graph_dim)
            )
        self.fusion, self.allocation_head = self._build_fusion()
        self.embedding_projection = nn.Linear(config.fusion_dim, config.trunk.embed_dim)
        self.alignment_head: CrossCompartmentAlignmentHead | None = None
        if self.ablation.alignment_head:
            self.alignment_head = CrossCompartmentAlignmentHead(
                AlignmentHeadConfig(
                    embed_dim=config.trunk.embed_dim,
                    program_dim=config.program_dim,
                    scalar_target=not self.ablation.program_vector_target,
                )
            )
        self.age_subspace = AgeSubspace(config.trunk.embed_dim) if self.ablation.age_orthogonality else None

    def _build_fusion(self) -> tuple[nn.Module, AllocationHead]:
        texture_dim = self.config.texture_dim if self.ablation.uses_texture else 8
        graph_dim = self.config.graph_dim if self.ablation.uses_geometry else 8
        fusion_config = FusionConfig(
            texture_dim=texture_dim,
            graph_dim=graph_dim,
            output_dim=self.config.fusion_dim,
        )
        if self.ablation.fusion_kind == "late_concat":
            return LateConcatenationFusion(fusion_config), AllocationHead(self.config.fusion_dim)
        if self.ablation.fusion_kind == "graph_attention":
            branch = EqualBudgetGraphAttentionFusion(
                GraphAttentionFusionConfig(
                    texture_dim=texture_dim,
                    graph_dim=graph_dim,
                    output_dim=self.config.fusion_dim,
                )
            )
            return branch, AllocationHead(self.config.fusion_dim)
        return MorphologyGatedFusion(fusion_config), AllocationHead(self.config.fusion_dim)

    def forward(
        self,
        images: torch.Tensor,
        masks: TerritoryMasks | None,
        graph_batch: PaddedGraphBatch | None,
    ) -> EncoderOutput:
        tokens, cls_token = tensor_pair(self.trunk, images)
        batch = tokens.shape[0]
        device = tokens.device
        grid_height, grid_width = self.trunk.grid
        if self.texture_branch is not None:
            texture_pool, _ = tensor_pair(self.texture_branch, tokens, masks, grid_height, grid_width)
        else:
            texture_pool = torch.zeros(
                batch, TERRITORY_COUNT, max(self.config.texture_dim, 8), device=device, dtype=tokens.dtype
            )
        if self.geometry_branch is not None and graph_batch is not None:
            graph_pool = tensor_call(self.geometry_branch, graph_batch)
            if self.ablation.geometry_mode == "whole_tree":
                graph_pool = graph_pool.mean(dim=1, keepdim=True).expand(-1, TERRITORY_COUNT, -1)
        else:
            graph_pool = torch.zeros(
                batch, TERRITORY_COUNT, max(self.config.graph_dim, 8), device=device, dtype=tokens.dtype
            )
        territory_embeddings = tensor_call(self.fusion, texture_pool, graph_pool)
        if self.ablation.uses_territories:
            allocation = tensor_call(self.allocation_head, territory_embeddings)
        else:
            allocation = uniform_allocation(batch, device, territory_embeddings.dtype)
        pooled = fuse_territories(territory_embeddings, allocation)
        embedding = tensor_call(self.embedding_projection, pooled)
        return EncoderOutput(
            embedding=embedding,
            allocation=allocation,
            territory_embeddings=territory_embeddings,
            cls_token=cls_token,
            texture_pool=texture_pool,
            graph_pool=graph_pool,
        )

    def program_prediction(self, outputs: EncoderOutput) -> torch.Tensor | None:
        if self.alignment_head is None:
            return None
        return tensor_call(self.alignment_head, outputs.embedding)

    def age_penalty(self, outputs: EncoderOutput, weights: torch.Tensor | None = None) -> torch.Tensor:
        if self.age_subspace is None:
            return torch.zeros((), device=outputs.embedding.device)
        return self.age_subspace.penalty(outputs.embedding, weights)


def encoder_capacity_report(model: VascuImmuneBioNet) -> dict[str, float]:
    report = {
        "trainable_parameters": float(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        ),
        "territory_count": float(TERRITORY_COUNT),
    }
    if model.texture_branch is not None:
        report["texture_parameters"] = float(
            sum(parameter.numel() for parameter in model.texture_branch.parameters())
        )
    if model.geometry_branch is not None:
        report["geometry_parameters"] = float(
            sum(parameter.numel() for parameter in model.geometry_branch.parameters())
        )
    report["fusion_parameters"] = float(sum(parameter.numel() for parameter in model.fusion.parameters()))
    return report
