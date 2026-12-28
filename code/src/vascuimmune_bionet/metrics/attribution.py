from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from vascuimmune_bionet.data.schema import (
    DESCRIPTOR_ORDER,
    TERRITORY_ORDER,
    TerritoryMasks,
)
from vascuimmune_bionet.metrics.agreement import between_method_kappa
from vascuimmune_bionet.metrics.discrimination import auroc


def integrated_gradients(
    forward: Callable[[torch.Tensor], torch.Tensor],
    images: torch.Tensor,
    baseline: torch.Tensor | None = None,
    steps: int = 32,
) -> torch.Tensor:
    if steps < 1:
        raise ValueError("the path integral needs at least one step")
    reference = torch.zeros_like(images) if baseline is None else baseline
    total = torch.zeros_like(images)
    for step in range(steps):
        alpha = (step + 0.5) / steps
        interpolated = (reference + alpha * (images - reference)).detach().requires_grad_(True)
        scores = forward(interpolated)
        gradient = torch.autograd.grad(scores.sum(), interpolated)[0]
        total = total + gradient
    return (images - reference) * total / steps


def occlusion_delta_auroc(
    labels: NDArray[np.int64],
    scores_full: NDArray[np.float64],
    scores_occluded: NDArray[np.float64],
) -> float:
    return float(auroc(labels, scores_occluded) - auroc(labels, scores_full))


def territory_attribution_shares(
    attributions: torch.Tensor,
    masks: TerritoryMasks,
) -> torch.Tensor:
    magnitude = attributions.abs().mean(dim=1) if attributions.dim() == 4 else attributions.abs()
    shares = []
    for mask in masks.ordered():
        shares.append(float(magnitude[..., mask].sum().item()))
    total = sum(shares)
    if total <= 0.0:
        raise ValueError("attribution mass is empty over every territory")
    return torch.tensor([value / total for value in shares], dtype=torch.float32)


def descriptor_attribution_shares(
    attributions: torch.Tensor,
    support_masks: Sequence[torch.Tensor],
) -> torch.Tensor:
    magnitude = attributions.abs().mean(dim=1) if attributions.dim() == 4 else attributions.abs()
    total = float(magnitude.sum().item())
    if total <= 0.0:
        raise ValueError("attribution mass is empty")
    return torch.tensor(
        [float(magnitude[..., mask].sum().item()) / total for mask in support_masks],
        dtype=torch.float32,
    )


def attribution_share_interval(
    attribution_maps: torch.Tensor,
    masks: TerritoryMasks,
    resamples: int = 1000,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    participant_count = attribution_maps.shape[0]
    draws = np.empty((resamples, len(TERRITORY_ORDER)), dtype=np.float64)
    for index in range(resamples):
        selection = rng.integers(0, participant_count, size=participant_count)
        sampled = attribution_maps[selection]
        draws[index] = territory_attribution_shares(sampled, masks).numpy()
    lower = np.quantile(draws, 0.025, axis=0)
    upper = np.quantile(draws, 0.975, axis=0)
    return torch.from_numpy(lower).to(torch.float32), torch.from_numpy(upper).to(torch.float32)


def agreement_between_methods(
    integrated_gradient_shares: NDArray[np.float64],
    occlusion_shares: NDArray[np.float64],
) -> float:
    return between_method_kappa(integrated_gradient_shares, occlusion_shares)


def allocation_share_from_model(allocation: torch.Tensor) -> NDArray[np.float64]:
    return allocation.mean(dim=0).numpy().astype(np.float64)


def territory_share_report(shares: torch.Tensor) -> dict[str, float]:
    return {name: float(shares[index].item()) for index, name in enumerate(TERRITORY_ORDER)}


def descriptor_share_report(shares: torch.Tensor) -> dict[str, float]:
    return {name: float(shares[index].item()) for index, name in enumerate(DESCRIPTOR_ORDER)}


def masking_cost_points(auroc_unmasked: float, auroc_masked: float) -> float:
    return float((auroc_unmasked - auroc_masked) * 100.0)


def occlusion_cost_points(delta_auroc: float) -> float:
    return float(-delta_auroc * 100.0)
