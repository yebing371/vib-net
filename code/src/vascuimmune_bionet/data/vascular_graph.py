from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import ndimage

from vascuimmune_bionet.data.schema import VESSEL_TYPE_TO_INDEX, SegmentEdge, SegmentGraph

STRUCTURE_8: NDArray[np.bool_] = np.ones((3, 3), dtype=bool)

GRAPH_TERRITORY_ARTERIOLAR = 0
GRAPH_TERRITORY_VENULAR = 1

CLOCKWISE_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


def _green_channel(pixels: NDArray[np.float64]) -> NDArray[np.float64]:
    weights = np.array([0.30, 0.59, 0.11], dtype=np.float64)
    return cast(NDArray[np.float64], np.asarray(pixels @ weights, dtype=np.float64))


def _local_background(response: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    return cast(
        NDArray[np.float64],
        np.asarray(ndimage.uniform_filter(response, size=2 * radius + 1, mode="nearest"), dtype=np.float64),
    )


def segment_vessels(
    pixels: NDArray[np.float64],
    background_radius: int = 12,
    sensitivity: float = 1.35,
    minimum_component_px: int = 20,
) -> NDArray[np.bool_]:
    response = _green_channel(pixels) if pixels.ndim == 3 else pixels.astype(np.float64)
    top_hat = _local_background(response, background_radius) - response
    local_scale = np.sqrt(
        np.maximum(ndimage.uniform_filter(top_hat**2, size=2 * background_radius + 1, mode="nearest"), 1e-9)
    )
    mask = cast(
        NDArray[np.bool_],
        np.asarray(
            ndimage.binary_opening(top_hat / local_scale > sensitivity, structure=STRUCTURE_8),
            dtype=bool,
        ),
    )
    labelled, count = ndimage.label(mask, structure=STRUCTURE_8)
    if count == 0:
        return mask
    sizes = ndimage.sum(mask, labelled, index=np.arange(1, count + 1))
    keep = np.zeros(count + 1, dtype=bool)
    keep[1:] = sizes >= minimum_component_px
    return cast(NDArray[np.bool_], np.asarray(keep[labelled], dtype=bool))


def distance_transform_px(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    return cast(NDArray[np.float64], np.asarray(ndimage.distance_transform_edt(mask), dtype=np.float64))


def _shifted(field: NDArray[np.bool_], row_offset: int, column_offset: int) -> NDArray[np.bool_]:
    padded = np.pad(field, 1, mode="constant", constant_values=False)
    return padded[
        1 + row_offset : 1 + row_offset + field.shape[0],
        1 + column_offset : 1 + column_offset + field.shape[1],
    ]


def neighbour_count(skeleton: NDArray[np.bool_]) -> NDArray[np.int32]:
    total = np.zeros(skeleton.shape, dtype=np.int32)
    for row_offset, column_offset in CLOCKWISE_OFFSETS:
        total += _shifted(skeleton, row_offset, column_offset).astype(np.int32)
    return total


def _neighbour_stack(skeleton: NDArray[np.bool_]) -> list[NDArray[np.bool_]]:
    return [_shifted(skeleton, row_offset, column_offset) for row_offset, column_offset in CLOCKWISE_OFFSETS]


def _zhang_suen_step(skeleton: NDArray[np.bool_], step: int) -> NDArray[np.bool_]:
    neighbours = _neighbour_stack(skeleton)
    count = neighbour_count(skeleton)
    transitions = np.zeros(skeleton.shape, dtype=np.int32)
    for index in range(8):
        transitions += (~neighbours[index] & neighbours[(index + 1) % 8]).astype(np.int32)
    p2, p3, p4, p5, p6, p7, p8, p9 = neighbours
    del p3, p5, p7, p9
    first = ~(p2 & p4 & p6)
    second = ~(p4 & p6 & p8)
    if step == 0:
        third = ~(p2 & p4 & p8)
        fourth = ~(p2 & p6 & p8)
    else:
        third = ~(p2 & p4 & p6)
        fourth = ~(p2 & p4 & p8)
    removable = skeleton & (count >= 2) & (count <= 6) & (transitions == 1) & first & second & third & fourth
    return cast(NDArray[np.bool_], np.asarray(skeleton & ~removable, dtype=bool))


def skeletonize(mask: NDArray[np.bool_], max_iterations: int = 96) -> NDArray[np.bool_]:
    skeleton = mask.copy()
    for _ in range(max_iterations):
        previous = skeleton
        skeleton = _zhang_suen_step(skeleton, 0)
        skeleton = _zhang_suen_step(skeleton, 1)
        if np.array_equal(previous, skeleton):
            break
    return skeleton


def background_contrast(
    response: NDArray[np.float64],
    vessel_mask: NDArray[np.bool_],
    background_radius: int = 12,
) -> NDArray[np.float64]:
    contrast = np.zeros_like(response)
    contrast[vessel_mask] = (
        _local_background(response, background_radius)[vessel_mask] - response[vessel_mask]
    )
    return contrast


@dataclass(frozen=True)
class ArteryVeinClassifier:
    caliber_weight: float = 1.0
    contrast_weight: float = 1.6
    bias: float = -1.15
    decision_threshold: float = 0.5

    def venule_probability(
        self,
        caliber_px: NDArray[np.float64],
        background_contrast_value: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        standardised_caliber = _standardise(caliber_px)
        standardised_contrast = _standardise(background_contrast_value)
        logits = (
            self.caliber_weight * standardised_caliber
            - self.contrast_weight * standardised_contrast
            + self.bias
        )
        return 1.0 / (1.0 + np.exp(-logits))

    def label(
        self,
        caliber_px: NDArray[np.float64],
        background_contrast_value: NDArray[np.float64],
    ) -> NDArray[np.int32]:
        probability = self.venule_probability(caliber_px, background_contrast_value)
        return np.where(
            probability >= self.decision_threshold,
            VESSEL_TYPE_TO_INDEX["venule"],
            VESSEL_TYPE_TO_INDEX["arteriole"],
        ).astype(np.int32)


def _standardise(values: NDArray[np.float64]) -> NDArray[np.float64]:
    if values.size == 0:
        return values
    spread = float(np.std(values))
    return (values - float(np.mean(values))) / (spread if spread > 1e-6 else 1e-6)


def classify_artery_vein(
    response: NDArray[np.float64],
    skeleton: NDArray[np.bool_],
    caliber_px: NDArray[np.float64],
    classifier: ArteryVeinClassifier | None = None,
    background_radius: int = 12,
) -> NDArray[np.int32]:
    active = classifier if classifier is not None else ArteryVeinClassifier()
    contrast = background_contrast(response, skeleton, background_radius)
    return active.label(caliber_px[skeleton], contrast[skeleton])


def branch_points(skeleton: NDArray[np.bool_]) -> NDArray[np.bool_]:
    return skeleton & (neighbour_count(skeleton) >= 3)


def end_points(skeleton: NDArray[np.bool_]) -> NDArray[np.bool_]:
    return cast(NDArray[np.bool_], np.asarray(skeleton & (neighbour_count(skeleton) == 1), dtype=bool))


def _principal_angle_deg(selection: NDArray[np.bool_]) -> float:
    rows, columns = np.nonzero(selection)
    if rows.size < 2:
        return 0.0
    centered = np.stack([rows - rows.mean(), columns - columns.mean()], axis=1)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    principal = vectors[:, int(np.argmax(values))]
    return float(np.degrees(np.arctan2(principal[0], principal[1])))


@dataclass(frozen=True)
class SegmentGraphBuilder:
    caliber_percentile: float = 90.0
    minimum_segment_px: int = 6
    annulus_radius_px: int = 12

    def build(
        self,
        response: NDArray[np.float64],
        vessel_mask: NDArray[np.bool_],
        skeleton: NDArray[np.bool_],
        vessel_type_field: NDArray[np.int32] | None = None,
        classifier: ArteryVeinClassifier | None = None,
    ) -> SegmentGraph:
        distance = distance_transform_px(vessel_mask)
        branch_field, branch_count = _label_field(branch_points(skeleton))
        segment_field, segment_count = _label_field(skeleton & ~branch_points(skeleton))
        if segment_count == 0:
            return degenerate_graph()
        caliber_values: list[float] = [0.0] * branch_count
        length_values: list[float] = [0.0] * branch_count
        angle_values: list[float] = [0.0] * branch_count
        type_values: list[int] = [VESSEL_TYPE_TO_INDEX["unlabelled"]] * branch_count
        for branch_id in range(1, branch_count + 1):
            selection = branch_field == branch_id
            if selection.any():
                caliber_values[branch_id - 1] = float(np.mean(distance[selection]) * 2.0)
                angle_values[branch_id - 1] = _principal_angle_deg(selection)
        edges: list[SegmentEdge] = []
        active = classifier if classifier is not None else ArteryVeinClassifier()
        for segment_id in range(1, segment_count + 1):
            selection = segment_field == segment_id
            pixel_count = int(selection.sum())
            if pixel_count < self.minimum_segment_px:
                continue
            caliber = float(np.percentile(distance[selection] * 2.0, self.caliber_percentile))
            angle = _principal_angle_deg(selection)
            vessel_type = _segment_vessel_type(selection, vessel_type_field, response, active, caliber)
            caliber_values.append(caliber)
            length_values.append(float(pixel_count))
            angle_values.append(angle)
            type_values.append(vessel_type)
            node = len(caliber_values) - 1
            for branch_id, separation in _contacts(selection, branch_field):
                edges.append(
                    SegmentEdge(
                        source=branch_id - 1,
                        target=node,
                        caliber_px=caliber,
                        length_px=separation,
                        vessel_type=vessel_type,
                        branching_angle_deg=angle,
                    )
                )
        return assemble_graph(caliber_values, length_values, angle_values, type_values, edges)


def _label_field(field: NDArray[np.bool_]) -> tuple[NDArray[np.int32], int]:
    labelled, count = ndimage.label(field, structure=STRUCTURE_8)
    return labelled.astype(np.int32), int(count)


def _segment_vessel_type(
    selection: NDArray[np.bool_],
    vessel_type_field: NDArray[np.int32] | None,
    response: NDArray[np.float64],
    classifier: ArteryVeinClassifier,
    caliber: float,
) -> int:
    if vessel_type_field is not None:
        values = vessel_type_field[selection]
        if values.size and int(values.max()) > VESSEL_TYPE_TO_INDEX["unlabelled"]:
            return int(np.bincount(values, minlength=3).argmax())
    contrast = float(np.mean(background_contrast(response, selection)))
    return int(classifier.label(np.array([caliber]), np.array([contrast]))[0])


def _contacts(
    selection: NDArray[np.bool_],
    branch_field: NDArray[np.int32],
) -> list[tuple[int, float]]:
    touching = ndimage.binary_dilation(selection, structure=STRUCTURE_8) & (branch_field > 0)
    if not touching.any():
        return []
    rows, columns = np.nonzero(touching)
    extremities = end_points(selection)
    if not extremities.any():
        extremities = selection
    extremity_rows, extremity_columns = np.nonzero(extremities)
    closest: dict[int, float] = {}
    for row, column in zip(rows, columns, strict=True):
        branch_id = int(branch_field[row, column])
        separation = float(np.min(np.hypot(extremity_rows - row, extremity_columns - column)))
        if branch_id not in closest or separation < closest[branch_id]:
            closest[branch_id] = separation
    return sorted(closest.items())


def assemble_graph(
    caliber_values: list[float],
    length_values: list[float],
    angle_values: list[float],
    type_values: list[int],
    edges: list[SegmentEdge],
) -> SegmentGraph:
    if edges:
        edge_index = (
            torch.tensor([[edge.source, edge.target] for edge in edges], dtype=torch.long).t().contiguous()
        )
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    territory = torch.tensor(
        [
            GRAPH_TERRITORY_ARTERIOLAR
            if value == VESSEL_TYPE_TO_INDEX["arteriole"]
            else GRAPH_TERRITORY_VENULAR
            for value in type_values
        ],
        dtype=torch.long,
    )
    return SegmentGraph(
        node_caliber_px=torch.tensor(caliber_values, dtype=torch.float32),
        node_length_px=torch.tensor(length_values, dtype=torch.float32),
        node_branching_deg=torch.tensor(angle_values, dtype=torch.float32),
        node_vessel_type=torch.tensor(type_values, dtype=torch.long),
        edge_index=edge_index,
        territory_index=territory,
        num_nodes=len(caliber_values),
    )


def degenerate_graph() -> SegmentGraph:
    return assemble_graph([], [], [], [], [])


def build_segment_graph(
    pixels: NDArray[np.float64],
    background_radius: int = 12,
    sensitivity: float = 1.35,
    classifier: ArteryVeinClassifier | None = None,
    builder: SegmentGraphBuilder | None = None,
    minimum_component_px: int = 20,
) -> tuple[SegmentGraph, NDArray[np.bool_], NDArray[np.bool_]]:
    response = _green_channel(pixels) if pixels.ndim == 3 else pixels.astype(np.float64)
    mask = segment_vessels(
        pixels,
        background_radius=background_radius,
        sensitivity=sensitivity,
        minimum_component_px=minimum_component_px,
    )
    skeleton = skeletonize(mask)
    caliber = distance_transform_px(mask) * 2.0
    active = classifier if classifier is not None else ArteryVeinClassifier()
    type_field = np.full(skeleton.shape, VESSEL_TYPE_TO_INDEX["unlabelled"], dtype=np.int32)
    type_field[skeleton] = classify_artery_vein(response, skeleton, caliber, active, background_radius)
    active_builder = builder if builder is not None else SegmentGraphBuilder()
    graph = active_builder.build(response, mask, skeleton, type_field, active)
    return graph, mask, skeleton
