from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import torch

TERRITORY_ORDER: Final[tuple[str, ...]] = ("venular", "perivenular", "arteriolar", "nonvascular")
TERRITORY_COUNT: Final[int] = len(TERRITORY_ORDER)
DESCRIPTOR_ORDER: Final[tuple[str, ...]] = (
    "fractal_dimension",
    "tortuosity",
    "branching_angle",
    "optic_disc",
)
DESCRIPTOR_COUNT: Final[int] = len(DESCRIPTOR_ORDER)
MODULE_ORDER: Final[tuple[str, ...]] = (
    "interferon_response",
    "inflammatory_effector",
    "oxidative_metabolism",
    "adhesion_migration",
    "proteostasis",
)
MODULE_GENE_COUNTS: Final[tuple[int, ...]] = (412, 368, 291, 247, 203)
MODULE_LOADINGS: Final[tuple[float, ...]] = (0.31, 0.28, 0.19, 0.14, 0.08)
MODULE_COUNT: Final[int] = len(MODULE_ORDER)

VESSEL_TYPE_TO_INDEX: Final[Mapping[str, int]] = {"arteriole": 0, "venule": 1, "unlabelled": 2}

ArmName = Literal[
    "mononuclear_cell",
    "purified_monocyte",
    "second_platform",
]
FusionMode = Literal["morphology_gate", "late_concat", "graph_attention"]
TargetMode = Literal["program_vector", "scalar"]


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def contains_zero(self) -> bool:
        return self.lower <= 0.0 <= self.upper

    def as_tuple(self) -> tuple[float, float]:
        return (self.lower, self.upper)


@dataclass(frozen=True)
class TerritoryMasks:
    venular: torch.Tensor
    perivenular: torch.Tensor
    arteriolar: torch.Tensor
    nonvascular: torch.Tensor
    height: int
    width: int

    def ordered(self) -> tuple[torch.Tensor, ...]:
        return (self.venular, self.perivenular, self.arteriolar, self.nonvascular)

    @property
    def batched(self) -> bool:
        return self.venular.dim() == 3

    def as_mapping(self) -> Mapping[str, torch.Tensor]:
        return dict(zip(TERRITORY_ORDER, self.ordered(), strict=True))

    def coverage(self) -> torch.Tensor:
        stacked = torch.stack([mask.to(torch.float32) for mask in self.ordered()], dim=0)
        return stacked.sum(dim=0)

    def counts(self) -> torch.Tensor:
        if self.batched:
            return torch.stack(
                [mask.reshape(mask.shape[0], -1).sum(dim=1) for mask in self.ordered()], dim=-1
            )
        return torch.tensor([int(mask.sum().item()) for mask in self.ordered()], dtype=torch.long)

    def to(self, device: torch.device) -> TerritoryMasks:
        return TerritoryMasks(
            venular=self.venular.to(device),
            perivenular=self.perivenular.to(device),
            arteriolar=self.arteriolar.to(device),
            nonvascular=self.nonvascular.to(device),
            height=self.height,
            width=self.width,
        )

    @classmethod
    def stack(cls, masks: Sequence[TerritoryMasks]) -> TerritoryMasks:
        if not masks:
            raise ValueError("at least one mask set is required")
        return cls(
            venular=torch.stack([item.venular for item in masks], dim=0),
            perivenular=torch.stack([item.perivenular for item in masks], dim=0),
            arteriolar=torch.stack([item.arteriolar for item in masks], dim=0),
            nonvascular=torch.stack([item.nonvascular for item in masks], dim=0),
            height=masks[0].height,
            width=masks[0].width,
        )


@dataclass(frozen=True)
class SegmentEdge:
    source: int
    target: int
    caliber_px: float
    length_px: float
    vessel_type: int
    branching_angle_deg: float


@dataclass(frozen=True)
class SegmentGraph:
    node_caliber_px: torch.Tensor
    node_length_px: torch.Tensor
    node_branching_deg: torch.Tensor
    node_vessel_type: torch.Tensor
    edge_index: torch.Tensor
    territory_index: torch.Tensor
    num_nodes: int

    def to(self, device: torch.device) -> SegmentGraph:
        return SegmentGraph(
            node_caliber_px=self.node_caliber_px.to(device),
            node_length_px=self.node_length_px.to(device),
            node_branching_deg=self.node_branching_deg.to(device),
            node_vessel_type=self.node_vessel_type.to(device),
            edge_index=self.edge_index.to(device),
            territory_index=self.territory_index.to(device),
            num_nodes=self.num_nodes,
        )


@dataclass(frozen=True)
class DescriptorSet:
    fractal_dimension: torch.Tensor
    tortuosity: torch.Tensor
    branching_angle: torch.Tensor
    optic_disc_share: torch.Tensor

    def ordered(self) -> tuple[torch.Tensor, ...]:
        return (
            self.fractal_dimension,
            self.tortuosity,
            self.branching_angle,
            self.optic_disc_share,
        )

    def stacked(self) -> torch.Tensor:
        return torch.stack(self.ordered(), dim=-1)


@dataclass(frozen=True)
class FundusSample:
    image: torch.Tensor
    graph: SegmentGraph
    masks: TerritoryMasks
    descriptors: DescriptorSet
    participant_id: str
    centre: str
    visit: int
    eye: Literal["right", "left"]
    image_quality: float


@dataclass(frozen=True)
class ProgramVector:
    participant_id: str
    module_scores: torch.Tensor
    composite: float
    residualized: bool
    reliable: bool
    preparation: ArmName


@dataclass(frozen=True)
class ReliabilityEstimate:
    spearman_rho: float
    intraclass_correlation: float
    n_participants: int
    spearman_interval: Interval
    icc_interval: Interval


@dataclass(frozen=True)
class FoldSpec:
    fold_index: int
    held_out_centre: str
    train_centres: tuple[str, ...]
    held_out_participants: tuple[str, ...]

    @property
    def fold_count(self) -> int:
        return len(self.train_centres) + 1


@dataclass(frozen=True)
class Discrimination:
    auroc: float
    auprc: float
    sensitivity_at_90_specificity: float
    n_positive: int
    n_negative: int
    interval: Interval
    seed_standard_deviation: float
    bootstrap_standard_error: float

    @property
    def values(self) -> tuple[float, float, float]:
        return (self.auroc, self.auprc, self.sensitivity_at_90_specificity)


@dataclass(frozen=True)
class Calibration:
    slope: float
    expected_calibration_error: float
    bin_count: int


@dataclass(frozen=True)
class ComparisonResult:
    label: str
    difference_percentage_points: float
    interval: Interval
    p_value: float
    test: Literal["paired_delong", "permutation", "descriptive"]
    adjusted_p_value: float | None
    family: Literal["primary_holm", "exploratory_fdr", "none"]


@dataclass(frozen=True)
class AttributionShare:
    name: str
    share: float
    interval: Interval
    occlusion_delta_auroc: float
    occlusion_interval: Interval
    auroc_after_masking: float | None
    masking_interval: Interval | None
    between_method_kappa: float


@dataclass(frozen=True)
class MediationDecomposition:
    total_effect: float
    direct_effect: float
    indirect_effect: float
    proportion_mediated: float
    total_interval: Interval
    indirect_interval: Interval
    proportion_interval: Interval
    e_value: float
    e_value_lower_bound: float


@dataclass(frozen=True)
class InteractionRatio:
    first_component: str
    second_component: str
    joint_drop_points: float
    separate_drop_points: float
    ratio: float
    sub_additive: bool


@dataclass(frozen=True)
class AblationRow:
    configuration: str
    tier: Literal["tier0", "tier1", "tier2", "joint", "full"]
    immune_auroc_mean: float
    immune_auroc_sd: float
    delta_immune_points: float | None


@dataclass(frozen=True)
class ComputeAccounting:
    gpu_hours_per_run: float
    seeds: int
    folds: int
    resources: int
    configurations: int

    @property
    def total_gpu_hours(self) -> float:
        return self.gpu_hours_per_run * self.seeds * self.folds * self.resources * self.configurations


@dataclass(frozen=True)
class CoverageRatio:
    numerator_points: float
    denominator_points: float
    ratio: float
    ratio_standard_deviation: float | None
    informative: bool


def loadings_tensor(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(MODULE_LOADINGS, dtype=dtype)


def module_gene_counts_tensor() -> torch.Tensor:
    return torch.tensor(MODULE_GENE_COUNTS, dtype=torch.long)


def empty_intervals(names: Sequence[str]) -> Mapping[str, Interval]:
    return {name: Interval(lower=float("nan"), upper=float("nan")) for name in names}
