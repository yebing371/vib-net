from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, cast

import numpy as np
import torch
from numpy.typing import NDArray

from vascuimmune_bionet.models.encoder import VascuImmuneBioNet
from vascuimmune_bionet.models.endpoint_heads import PenalizedLogisticHead, standardize_within_fold
from vascuimmune_bionet.models.trunk import VisionTransformerTrunk

ComparatorKind = Literal[
    "routine_factors",
    "hand_crafted_vessel",
    "whole_tree_descriptor",
    "same_backbone_retinal_age_head",
    "foundation_linear_probe",
    "foundation_fine_tuned",
    "domain_foundation_fine_tuned",
    "compute_light_foundation",
    "equal_budget_vessel_graph_fusion",
    "blood_based_immune_index",
    "inflammation_protein_subset",
    "reproduced_severity_standard",
    "trunk_without_morphology_branches",
]

ROUTINE_FACTOR_FIELDS: tuple[str, ...] = (
    "age_years",
    "sex",
    "systolic_bp",
    "diastolic_bp",
    "body_mass_index",
    "smoking_pack_years",
    "diabetes",
    "total_cholesterol",
    "antihypertensive_use",
)


class Comparator(Protocol):
    name: str

    def fit(self, features: NDArray[np.float64], labels: NDArray[np.int64]) -> None: ...

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]: ...


@dataclass
class RoutineFactorRecord:
    participant_id: str
    age_years: float
    sex: int
    systolic_bp: float
    diastolic_bp: float
    body_mass_index: float
    smoking_pack_years: float
    diabetes: int
    total_cholesterol: float
    antihypertensive_use: int

    def as_vector(self) -> NDArray[np.float64]:
        return np.array(
            [
                self.age_years,
                float(self.sex),
                self.systolic_bp,
                self.diastolic_bp,
                self.body_mass_index,
                self.smoking_pack_years,
                float(self.diabetes),
                self.total_cholesterol,
                float(self.antihypertensive_use),
            ],
            dtype=np.float64,
        )


def routine_factor_matrix(records: tuple[RoutineFactorRecord, ...]) -> NDArray[np.float64]:
    return np.stack([record.as_vector() for record in records], axis=0)


@dataclass
class PenalizedLikelihoodComparator:
    name: str
    feature_dim: int
    l2_penalty: float = 1e-2
    head: PenalizedLogisticHead | None = None
    centre: NDArray[np.float64] | None = None
    scale: NDArray[np.float64] | None = None

    def fit(self, features: NDArray[np.float64], labels: NDArray[np.int64]) -> None:
        standardised, centre, scale = standardize_within_fold(features)
        self.centre, self.scale = centre, scale
        self.head = PenalizedLogisticHead(self.feature_dim, self.l2_penalty)
        self.head.fit(
            torch.from_numpy(standardised).to(torch.float32),
            torch.from_numpy(labels).to(torch.float32),
        )

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.head is None or self.centre is None or self.scale is None:
            raise RuntimeError("comparator must be fitted before prediction")
        standardised = (features - self.centre) / self.scale
        return self.head.predict_proba(torch.from_numpy(standardised).to(torch.float32)).numpy()


@dataclass
class HandCraftedDescriptorComparator:
    name: str = "hand-crafted vessel descriptors with age and sex"
    l2_penalty: float = 1e-2
    head: PenalizedLogisticHead | None = None
    centre: NDArray[np.float64] | None = None
    scale: NDArray[np.float64] | None = None

    def fit(self, features: NDArray[np.float64], labels: NDArray[np.int64]) -> None:
        standardised, centre, scale = standardize_within_fold(features)
        self.centre, self.scale = centre, scale
        self.head = PenalizedLogisticHead(features.shape[1], self.l2_penalty)
        self.head.fit(
            torch.from_numpy(standardised).to(torch.float32),
            torch.from_numpy(labels).to(torch.float32),
        )

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.head is None or self.centre is None or self.scale is None:
            raise RuntimeError("comparator must be fitted before prediction")
        standardised = (features - self.centre) / self.scale
        return self.head.predict_proba(torch.from_numpy(standardised).to(torch.float32)).numpy()


@dataclass
class FrozenFeatureComparator:
    name: str
    trunk: VisionTransformerTrunk
    l2_penalty: float = 1e-2
    batch_size: int = 16
    head: PenalizedLogisticHead | None = None
    centre: NDArray[np.float64] | None = None
    scale: NDArray[np.float64] | None = None

    def encode(self, images: torch.Tensor) -> NDArray[np.float64]:
        self.trunk.eval()
        outputs: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, images.shape[0], self.batch_size):
                chunk = images[start : start + self.batch_size]
                _, cls_token = self.trunk(chunk)
                outputs.append(cls_token)
        return torch.cat(outputs, dim=0).numpy().astype(np.float64)

    def fit(self, features: NDArray[np.float64], labels: NDArray[np.int64]) -> None:
        standardised, centre, scale = standardize_within_fold(features)
        self.centre, self.scale = centre, scale
        self.head = PenalizedLogisticHead(features.shape[1], self.l2_penalty)
        self.head.fit(
            torch.from_numpy(standardised).to(torch.float32),
            torch.from_numpy(labels).to(torch.float32),
        )

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.head is None or self.centre is None or self.scale is None:
            raise RuntimeError("comparator must be fitted before prediction")
        standardised = (features - self.centre) / self.scale
        return self.head.predict_proba(torch.from_numpy(standardised).to(torch.float32)).numpy()


@dataclass
class FineTunedComparator:
    name: str
    model: VascuImmuneBioNet
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    epochs: int = 3
    l2_penalty: float = 1e-2
    head: PenalizedLogisticHead | None = None

    def embeddings(self, images: torch.Tensor, masks: object, graph_batch: object) -> NDArray[np.float64]:
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(images, masks, graph_batch)
        return cast(NDArray[np.float64], np.asarray(outputs.embedding.numpy(), dtype=np.float64))

    def fit(self, features: NDArray[np.float64], labels: NDArray[np.int64]) -> None:
        self.head = PenalizedLogisticHead(features.shape[1], self.l2_penalty)
        self.head.fit(
            torch.from_numpy(features).to(torch.float32),
            torch.from_numpy(labels).to(torch.float32),
        )

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.head is None:
            raise RuntimeError("comparator must be fitted before prediction")
        return self.head.predict_proba(torch.from_numpy(features).to(torch.float32)).numpy()


@dataclass
class DescriptorComparator:
    name: str = "deep learning whole-tree descriptor model"
    l2_penalty: float = 1e-2
    head: PenalizedLogisticHead | None = None
    centre: NDArray[np.float64] | None = None
    scale: NDArray[np.float64] | None = None
    descriptor_names: tuple[str, ...] = field(
        default_factory=lambda: ("fractal_dimension", "tortuosity", "caliber_mean", "branching_angle")
    )

    def fit(self, features: NDArray[np.float64], labels: NDArray[np.int64]) -> None:
        standardised, centre, scale = standardize_within_fold(features)
        self.centre, self.scale = centre, scale
        self.head = PenalizedLogisticHead(features.shape[1], self.l2_penalty)
        self.head.fit(
            torch.from_numpy(standardised).to(torch.float32),
            torch.from_numpy(labels).to(torch.float32),
        )

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.head is None or self.centre is None or self.scale is None:
            raise RuntimeError("comparator must be fitted before prediction")
        standardised = (features - self.centre) / self.scale
        return self.head.predict_proba(torch.from_numpy(standardised).to(torch.float32)).numpy()


LAMBDA_FAMILIES: dict[ComparatorKind, str] = {
    "routine_factors": "penalized likelihood",
    "blood_based_immune_index": "penalized likelihood",
    "inflammation_protein_subset": "penalized likelihood",
    "reproduced_severity_standard": "penalized likelihood",
}

TRUNK_FAMILIES: dict[ComparatorKind, str] = {
    "foundation_linear_probe": "frozen linear probe",
    "foundation_fine_tuned": "full fine-tuning",
    "domain_foundation_fine_tuned": "full fine-tuning",
    "compute_light_foundation": "full fine-tuning",
    "equal_budget_vessel_graph_fusion": "matched grid",
    "same_backbone_retinal_age_head": "matched grid",
    "trunk_without_morphology_branches": "matched grid",
}


def comparator_family(kind: ComparatorKind) -> str:
    if kind in LAMBDA_FAMILIES:
        return LAMBDA_FAMILIES[kind]
    return TRUNK_FAMILIES.get(kind, "matched grid")


def build_likelihood_comparator(kind: ComparatorKind, feature_dim: int) -> PenalizedLikelihoodComparator:
    names = {
        "routine_factors": "age, sex, routine factors",
        "blood_based_immune_index": "blood-based immune index",
        "inflammation_protein_subset": "inflammation-protein subset",
        "reproduced_severity_standard": "reproduced severity-scale standard",
    }
    if kind not in names:
        raise KeyError(f"{kind} is not a penalized-likelihood comparator")
    return PenalizedLikelihoodComparator(name=names[kind], feature_dim=feature_dim)


def comparator_names() -> tuple[str, ...]:
    return (
        "age, sex, routine factors",
        "hand-crafted vessel descriptors with age and sex",
        "deep learning whole-tree descriptor model",
        "same-backbone retinal-age head",
        "foundation model, linear probe",
        "foundation model, fine-tuned",
        "domain foundation model, fine-tuned",
        "compute-light foundation model",
        "equal-budget vessel-graph fusion",
        "blood-based immune index",
        "inflammation-protein subset",
        "reproduced severity-scale standard",
        "trunk without morphology branches",
    )
