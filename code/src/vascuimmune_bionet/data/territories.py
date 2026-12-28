from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import ndimage

from vascuimmune_bionet.data.schema import VESSEL_TYPE_TO_INDEX, TerritoryMasks
from vascuimmune_bionet.data.vascular_graph import STRUCTURE_8, distance_transform_px


@dataclass(frozen=True)
class TerritoryExtraction:
    masks: TerritoryMasks
    annulus_width_px: int
    propagation_field: NDArray[np.int32]


@dataclass(frozen=True)
class MatchedCounterfactual:
    mask: torch.Tensor
    dilation_radius_px: int
    area_px: int
    skeleton_length_px: int
    at_least_venular_area: bool


def propagate_labels(
    vessel_mask: NDArray[np.bool_],
    skeleton: NDArray[np.bool_],
    vessel_type_field: NDArray[np.int32],
) -> NDArray[np.int32]:
    unlabelled = VESSEL_TYPE_TO_INDEX["unlabelled"]
    field = np.full(vessel_mask.shape, unlabelled, dtype=np.int32)
    if not skeleton.any():
        return field
    field[skeleton] = vessel_type_field[skeleton]
    _, nearest = ndimage.distance_transform_edt(~skeleton, return_indices=True)
    flat = (nearest[0] * skeleton.shape[1] + nearest[1]).astype(np.int64)
    assignable = vessel_mask & ~skeleton
    field[assignable] = field.reshape(-1)[flat[assignable]]
    return field


def perivenular_annulus(venular_mask: NDArray[np.bool_], width_px: int) -> NDArray[np.bool_]:
    if width_px <= 0:
        return np.zeros_like(venular_mask)
    distance = distance_transform_px(~venular_mask)
    return (distance <= float(width_px)) & ~venular_mask


def arteriolar_tree_mask(vessel_type_field: NDArray[np.int32]) -> NDArray[np.bool_]:
    return cast(
        NDArray[np.bool_], np.asarray(vessel_type_field == VESSEL_TYPE_TO_INDEX["arteriole"], dtype=bool)
    )


def venular_tree_mask(vessel_type_field: NDArray[np.int32]) -> NDArray[np.bool_]:
    return cast(
        NDArray[np.bool_], np.asarray(vessel_type_field == VESSEL_TYPE_TO_INDEX["venule"], dtype=bool)
    )


def extract_territories(
    vessel_mask: NDArray[np.bool_],
    skeleton: NDArray[np.bool_],
    vessel_type_field: NDArray[np.int32],
    annulus_width_px: int = 12,
) -> TerritoryExtraction:
    field = propagate_labels(vessel_mask, skeleton, vessel_type_field)
    venular = venular_tree_mask(field)
    arteriolar = arteriolar_tree_mask(field)
    annulus = perivenular_annulus(venular, annulus_width_px) & ~arteriolar & ~venular
    nonvascular = ~(venular | annulus | arteriolar)
    masks = TerritoryMasks(
        venular=torch.from_numpy(np.ascontiguousarray(venular)),
        perivenular=torch.from_numpy(np.ascontiguousarray(annulus)),
        arteriolar=torch.from_numpy(np.ascontiguousarray(arteriolar)),
        nonvascular=torch.from_numpy(np.ascontiguousarray(nonvascular)),
        height=int(vessel_mask.shape[0]),
        width=int(vessel_mask.shape[1]),
    )
    return TerritoryExtraction(masks=masks, annulus_width_px=annulus_width_px, propagation_field=field)


def territory_coverage_error(masks: TerritoryMasks) -> float:
    return float((masks.coverage() - 1.0).abs().max().item())


def territory_overlap_pixels(masks: TerritoryMasks) -> int:
    stacked = torch.stack([mask.to(torch.int32) for mask in masks.ordered()], dim=0)
    return int((stacked.sum(dim=0) > 1).sum().item())


def territory_share(masks: TerritoryMasks) -> torch.Tensor:
    counts = masks.counts().to(torch.float32)
    return counts / counts.sum().clamp_min(1.0)


def matched_arteriolar_counterfactual(
    arteriolar_skeleton: NDArray[np.bool_],
    venular_area_px: int,
    venular_skeleton_length_px: int,
    maximum_radius_px: int = 24,
) -> MatchedCounterfactual:
    if venular_area_px <= 0 or venular_skeleton_length_px <= 0:
        raise ValueError("venular reference quantities must be positive")
    selected_skeleton = select_skeleton_subset(arteriolar_skeleton, venular_skeleton_length_px)
    masked = dilate_until_area(selected_skeleton, venular_area_px, maximum_radius_px)
    area = int(masked.sum())
    length = int((selected_skeleton & masked).sum())
    return MatchedCounterfactual(
        mask=torch.from_numpy(np.ascontiguousarray(masked)),
        dilation_radius_px=radius_used(masked, selected_skeleton),
        area_px=area,
        skeleton_length_px=length,
        at_least_venular_area=area >= venular_area_px,
    )


def dilate_once(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    return cast(
        NDArray[np.bool_], np.asarray(ndimage.binary_dilation(mask, structure=STRUCTURE_8), dtype=bool)
    )


def dilate_until_area(
    skeleton: NDArray[np.bool_],
    target_area: int,
    maximum_radius_px: int,
) -> NDArray[np.bool_]:
    support = dilate_once(skeleton)
    for radius in range(1, maximum_radius_px + 1):
        if int(support.sum()) >= target_area:
            return support
        support = ndimage.binary_dilation(skeleton, iterations=radius)
    return support


def select_skeleton_subset(skeleton: NDArray[np.bool_], target_length: int) -> NDArray[np.bool_]:
    labelled, count = ndimage.label(skeleton, structure=STRUCTURE_8)
    if count == 0:
        return skeleton
    sizes = np.array([int((labelled == index).sum()) for index in range(1, count + 1)], dtype=np.int64)
    selected = np.zeros_like(skeleton)
    accumulated = 0
    for index in np.argsort(-sizes):
        if accumulated >= target_length:
            break
        component = labelled == int(index) + 1
        selected |= component
        accumulated += int(component.sum())
    return selected if accumulated >= target_length else skeleton


def radius_used(mask: NDArray[np.bool_], skeleton: NDArray[np.bool_]) -> int:
    if not mask.any() or not skeleton.any():
        return 0
    distance = distance_transform_px(~skeleton)
    return int(np.ceil(float(distance[mask].max())))


def random_area_matched_mask(
    reference_mask: NDArray[np.bool_],
    rng: np.random.Generator,
    maximum_attempts: int = 400,
) -> NDArray[np.bool_]:
    target_area = int(reference_mask.sum())
    if target_area == 0:
        return np.zeros_like(reference_mask)
    rows, columns = np.nonzero(reference_mask)
    centre_row = float(rows.mean())
    centre_column = float(columns.mean())
    radius = int(np.ceil(np.sqrt(target_area / np.pi)))
    for _ in range(maximum_attempts):
        offset_row = int(rng.integers(-radius, radius + 1))
        offset_column = int(rng.integers(-radius, radius + 1))
        row_start = int(np.clip(centre_row + offset_row - radius, 0, reference_mask.shape[0]))
        row_stop = int(np.clip(centre_row + offset_row + radius, 0, reference_mask.shape[0]))
        column_start = int(np.clip(centre_column + offset_column - radius, 0, reference_mask.shape[1]))
        column_stop = int(np.clip(centre_column + offset_column + radius, 0, reference_mask.shape[1]))
        candidate = np.zeros_like(reference_mask)
        candidate[row_start:row_stop, column_start:column_stop] = True
        if int(candidate.sum()) >= target_area:
            return trim_to_area(candidate, target_area)
    return np.zeros_like(reference_mask)


def trim_to_area(candidate: NDArray[np.bool_], target_area: int) -> NDArray[np.bool_]:
    rows, columns = np.nonzero(candidate)
    order = np.argsort(rows * candidate.shape[1] + columns)
    selected = np.zeros_like(candidate)
    chosen = order[:target_area]
    selected[rows[chosen], columns[chosen]] = True
    return selected


def suppress_region(image: torch.Tensor, mask: torch.Tensor, fill_value: float = 0.0) -> torch.Tensor:
    if mask.shape[-2:] != image.shape[-2:]:
        raise ValueError("mask and image spatial shapes must agree")
    occluded = image.clone()
    occluded[..., mask] = fill_value
    return occluded
