from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

from vascuimmune_bionet.models.endpoint_heads import PenalizedLogisticHead


def logit(probabilities: NDArray[np.float64], epsilon: float = 1e-6) -> NDArray[np.float64]:
    clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return np.log(clipped / (1.0 - clipped))


def calibration_slope(labels: NDArray[np.int64], probabilities: NDArray[np.float64]) -> float:
    head = PenalizedLogisticHead(1, l2_penalty=0.0)
    head.fit(
        torch.from_numpy(logit(probabilities)).to(torch.float32).unsqueeze(-1),
        torch.from_numpy(labels).to(torch.float32),
    )
    return float(head.linear.weight.detach().reshape(-1)[0].item())


def expected_calibration_error(
    labels: NDArray[np.int64],
    probabilities: NDArray[np.float64],
    bin_count: int = 9,
) -> float:
    if bin_count <= 0:
        raise ValueError("bin count must be positive")
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    total = labels.shape[0]
    error = 0.0
    for index in range(bin_count):
        lower, upper = edges[index], edges[index + 1]
        selection = (probabilities >= lower) & (
            probabilities < upper if index < bin_count - 1 else probabilities <= upper
        )
        count = int(selection.sum())
        if count == 0:
            continue
        confidence = float(probabilities[selection].mean())
        accuracy = float(labels[selection].mean())
        error += count / total * abs(accuracy - confidence)
    return float(error)


def reliability_curve(
    labels: NDArray[np.int64],
    probabilities: NDArray[np.float64],
    bin_count: int = 9,
) -> dict[str, NDArray[np.float64]]:
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    observed: list[float] = []
    predicted: list[float] = []
    counts: list[int] = []
    for index in range(bin_count):
        lower, upper = edges[index], edges[index + 1]
        selection = (probabilities >= lower) & (
            probabilities < upper if index < bin_count - 1 else probabilities <= upper
        )
        if int(selection.sum()) == 0:
            continue
        observed.append(float(labels[selection].mean()))
        predicted.append(float(probabilities[selection].mean()))
        counts.append(int(selection.sum()))
    return {
        "observed": np.array(observed, dtype=np.float64),
        "predicted": np.array(predicted, dtype=np.float64),
        "counts": np.array(counts, dtype=np.int64),
    }


def brier_score(labels: NDArray[np.int64], probabilities: NDArray[np.float64]) -> float:
    return float(np.mean((probabilities - labels.astype(np.float64)) ** 2))


def expected_calibration_error_interval(
    labels: NDArray[np.int64],
    probabilities: NDArray[np.float64],
    bin_count: int = 9,
    resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, float, float]:
    point = expected_calibration_error(labels, probabilities, bin_count)
    rng = np.random.default_rng(seed)
    size = labels.shape[0]
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = rng.integers(0, size, size=size)
        draws[index] = expected_calibration_error(labels[selection], probabilities[selection], bin_count)
    low, high = np.quantile(draws, [0.025, 0.975])
    return point, float(low), float(high)
