from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from vascuimmune_bionet.data.schema import DescriptorSet, FundusSample, SegmentGraph, TerritoryMasks


@dataclass(frozen=True)
class PhotographRecord:
    participant_id: str
    centre: str
    visit: int
    right_eye_gradable: bool
    left_eye_gradable: bool
    right_eye_quality: tuple[float, float]
    left_eye_quality: tuple[float, float]
    field_code: str


@dataclass(frozen=True)
class EyeSelection:
    eye: Literal["right", "left"]
    both_gradable: bool


@dataclass(frozen=True)
class QualityGateResult:
    passed: bool
    failing_indicators: tuple[str, ...]


QUALITY_INDICATOR_NAMES = ("focus", "illumination")


def select_designated_eye(record: PhotographRecord) -> EyeSelection:
    if record.right_eye_gradable:
        return EyeSelection(eye="right", both_gradable=bool(record.left_eye_gradable))
    if record.left_eye_gradable:
        return EyeSelection(eye="left", both_gradable=False)
    raise ValueError("no gradable eye on record")


def apply_quality_gate(
    record: PhotographRecord,
    eye: Literal["right", "left"],
    minimum_focus: float = 0.60,
    minimum_illumination: float = 0.55,
) -> QualityGateResult:
    values = record.right_eye_quality if eye == "right" else record.left_eye_quality
    thresholds = (minimum_focus, minimum_illumination)
    failing = tuple(
        name
        for name, value, threshold in zip(QUALITY_INDICATOR_NAMES, values, thresholds, strict=True)
        if value < threshold
    )
    return QualityGateResult(passed=not failing, failing_indicators=failing)


def build_photograph_tensor(
    pixels: np.ndarray,
    image_size: int,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("fundus photographs arrive as height x width x 3")
    tensor = torch.from_numpy(np.ascontiguousarray(pixels)).permute(2, 0, 1).to(torch.float32)
    tensor = tensor / 255.0 if float(tensor.max()) > 1.5 else tensor
    resized = torch.nn.functional.interpolate(
        tensor.unsqueeze(0),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).squeeze(0)
    channel_mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    channel_std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (resized - channel_mean) / channel_std


def assemble_sample(
    image: torch.Tensor,
    graph: object,
    masks: object,
    descriptors: object,
    record: PhotographRecord,
) -> FundusSample:
    selection = select_designated_eye(record)
    gate = apply_quality_gate(record, selection.eye)
    if not gate.passed:
        raise ValueError(f"photograph failed the quality gate on {gate.failing_indicators}")
    quality = float(
        np.mean(record.right_eye_quality if selection.eye == "right" else record.left_eye_quality)
    )
    if not isinstance(graph, SegmentGraph) or not isinstance(masks, TerritoryMasks):
        raise TypeError("graph and masks must be the concrete schema records")
    if not isinstance(descriptors, DescriptorSet):
        raise TypeError("descriptors must be the concrete schema record")
    return FundusSample(
        image=image,
        graph=graph,
        masks=masks,
        descriptors=descriptors,
        participant_id=record.participant_id,
        centre=record.centre,
        visit=record.visit,
        eye=selection.eye,
        image_quality=quality,
    )
