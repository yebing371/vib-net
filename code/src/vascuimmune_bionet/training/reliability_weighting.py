from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from vascuimmune_bionet.data.reliability import agreement_weight_matrix, participant_agreement

DEFAULT_POOLED_FALLBACK = 0.68


@dataclass(frozen=True)
class ReliabilityWeighting:
    weights: object
    used_participant_agreement: int
    used_pooled_fallback: int
    pooled_agreement: float
    mean_weight: float
    effective_sample_size: float


def build_reliability_weights(
    mononuclear_scores: np.ndarray,
    purified_scores: np.ndarray,
    has_both_preparations: np.ndarray,
    pooled_agreement: float = DEFAULT_POOLED_FALLBACK,
) -> ReliabilityWeighting:
    per_participant = participant_agreement(mononuclear_scores, purified_scores)
    weights = agreement_weight_matrix(per_participant, has_both_preparations, pooled_agreement)
    total = float(weights.sum().item())
    squared = float(weights.pow(2).sum().item())
    return ReliabilityWeighting(
        weights=weights,
        used_participant_agreement=int(has_both_preparations.sum()),
        used_pooled_fallback=int((~has_both_preparations).sum()),
        pooled_agreement=pooled_agreement,
        mean_weight=total / max(weights.numel(), 1),
        effective_sample_size=total**2 / max(squared, 1e-12),
    )


def equal_weighting(participant_count: int) -> torch.Tensor:
    return torch.ones(participant_count, dtype=torch.float32)


def weighting_contrast(
    weighting: ReliabilityWeighting,
    participant_count: int,
) -> dict[str, float]:
    equal = equal_weighting(participant_count)
    return {
        "weighted_effective_sample_size": weighting.effective_sample_size,
        "equal_effective_sample_size": float(equal.numel()),
        "shrinkage": 1.0 - weighting.effective_sample_size / max(float(equal.numel()), 1.0),
    }


def fallback_fraction(weighting: ReliabilityWeighting) -> float:
    total = weighting.used_participant_agreement + weighting.used_pooled_fallback
    if total == 0:
        return 0.0
    return weighting.used_pooled_fallback / total


def median_weight(weights: np.ndarray) -> float:
    return float(np.median(weights))
