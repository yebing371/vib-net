from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import ndimage

from vascuimmune_bionet.data.schema import DESCRIPTOR_ORDER, DescriptorSet, SegmentGraph
from vascuimmune_bionet.data.vascular_graph import STRUCTURE_8, end_points

DEFAULT_BOX_SIZES: tuple[int, ...] = (2, 3, 4, 6, 8, 12, 16, 24, 32)


def box_counting_dimension(mask: NDArray[np.bool_], box_sizes: tuple[int, ...] = DEFAULT_BOX_SIZES) -> float:
    if not mask.any():
        return 0.0
    rows, columns = np.nonzero(mask)
    row_span = int(rows.max() - rows.min() + 1)
    column_span = int(columns.max() - columns.min() + 1)
    usable = [size for size in box_sizes if size <= max(row_span, column_span)]
    if len(usable) < 2:
        return 0.0
    counts: list[float] = []
    scales: list[float] = []
    for size in usable:
        reduced = mask[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
        padded_rows = int(np.ceil(reduced.shape[0] / size) * size)
        padded_columns = int(np.ceil(reduced.shape[1] / size) * size)
        padded = np.zeros((padded_rows, padded_columns), dtype=np.float64)
        padded[: reduced.shape[0], : reduced.shape[1]] = reduced
        blocks = padded.reshape(padded_rows // size, size, padded_columns // size, size)
        occupied = float((blocks.sum(axis=(1, 3)) > 0).sum())
        counts.append(max(occupied, 1.0))
        scales.append(1.0 / float(size))
    slope, _ = np.polyfit(np.log(scales), np.log(counts), 1)
    return float(slope)


def segment_tortuosity(skeleton: NDArray[np.bool_]) -> float:
    labelled, count = ndimage.label(skeleton, structure=STRUCTURE_8)
    ratios: list[float] = []
    for index in range(1, count + 1):
        component = labelled == index
        length = float(component.sum())
        if length < 3:
            continue
        extremes = end_points(component)
        rows, columns = np.nonzero(extremes)
        if rows.size < 2:
            rows, columns = np.nonzero(component)
        chord = float(np.hypot(rows.max() - rows.min(), columns.max() - columns.min()))
        ratios.append(length / chord if chord > 1e-6 else 1.0)
    return float(np.mean(ratios)) if ratios else 1.0


def aggregate_branching_angle(graph: SegmentGraph) -> float:
    if graph.num_nodes == 0:
        return 0.0
    angles = graph.node_branching_deg
    return float(angles.mean().item())


def optic_disc_share(mask: NDArray[np.bool_], optic_disc_mask: NDArray[np.bool_]) -> float:
    total = float(mask.sum())
    if total <= 0.0:
        return 0.0
    return float((mask & optic_disc_mask).sum()) / total


def build_descriptors(
    venular_skeleton: NDArray[np.bool_],
    arteriolar_skeleton: NDArray[np.bool_],
    graph: SegmentGraph,
    optic_disc_mask: NDArray[np.bool_],
    box_sizes: tuple[int, ...] = DEFAULT_BOX_SIZES,
) -> DescriptorSet:
    whole_tree = venular_skeleton | arteriolar_skeleton
    return DescriptorSet(
        fractal_dimension=torch.tensor([box_counting_dimension(whole_tree, box_sizes)], dtype=torch.float32),
        tortuosity=torch.tensor([segment_tortuosity(whole_tree)], dtype=torch.float32),
        branching_angle=torch.tensor([aggregate_branching_angle(graph)], dtype=torch.float32),
        optic_disc_share=torch.tensor([optic_disc_share(whole_tree, optic_disc_mask)], dtype=torch.float32),
    )


@dataclass
class GraphFeatureBuilder:
    caliber_scale_px: float = 40.0
    length_scale_px: float = 400.0
    angle_scale_deg: float = 90.0
    statistics: dict[str, tuple[float, float]] = field(default_factory=dict)

    def transform(self, graph: SegmentGraph) -> torch.Tensor:
        if graph.num_nodes == 0:
            return torch.zeros((0, 6), dtype=torch.float32)
        caliber = graph.node_caliber_px / self.caliber_scale_px
        length = torch.log1p(graph.node_length_px) / np.log1p(self.length_scale_px)
        angle = graph.node_branching_deg.abs() / self.angle_scale_deg
        arteriole = (graph.node_vessel_type == 0).to(torch.float32)
        venule = (graph.node_vessel_type == 1).to(torch.float32)
        degree = torch.zeros(graph.num_nodes, dtype=torch.float32)
        if graph.edge_index.numel() > 0:
            degree.index_add_(
                0, graph.edge_index[0], torch.ones_like(graph.edge_index[0], dtype=torch.float32)
            )
            degree.index_add_(
                0, graph.edge_index[1], torch.ones_like(graph.edge_index[1], dtype=torch.float32)
            )
        degree = degree / 4.0
        return torch.stack([caliber, length, angle, arteriole, venule, degree], dim=-1)

    def fit(self, graphs: list[SegmentGraph]) -> GraphFeatureBuilder:
        if not graphs:
            return self
        stacked = torch.cat([self.transform(graph) for graph in graphs if graph.num_nodes > 0], dim=0)
        if stacked.numel() == 0:
            return self
        self.statistics = {
            name: (float(stacked[:, index].mean()), float(stacked[:, index].std().clamp_min(1e-6)))
            for index, name in enumerate(("caliber", "length", "angle", "arteriole", "venule", "degree"))
        }
        return self

    def normalized(self, graph: SegmentGraph) -> torch.Tensor:
        features = self.transform(graph)
        if not self.statistics or features.numel() == 0:
            return features
        names = ("caliber", "length", "angle", "arteriole", "venule", "degree")
        mean = torch.tensor([self.statistics[name][0] for name in names], dtype=torch.float32)
        std = torch.tensor([self.statistics[name][1] for name in names], dtype=torch.float32)
        return (features - mean) / std


def standardize_graph_features(features: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    if features.numel() == 0:
        return features
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, keepdim=True).clamp_min(epsilon)
    return (features - mean) / std


def descriptor_vector(descriptors: DescriptorSet) -> torch.Tensor:
    return descriptors.stacked().reshape(-1)


def descriptor_share_vector(descriptors: DescriptorSet, total: float) -> torch.Tensor:
    vector = descriptor_vector(descriptors)
    return vector / max(total, 1e-6)


def descriptor_names() -> tuple[str, ...]:
    return DESCRIPTOR_ORDER
