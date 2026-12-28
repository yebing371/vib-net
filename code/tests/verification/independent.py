from __future__ import annotations

INDEPENDENCE_BASIS = (
    "every function here re-derives its quantity from first principles instead of calling the module "
    "under test, so agreement is evidence about the shipped implementation rather than self-consistency"
)


import math

import numpy as np
from numpy.typing import NDArray


def naive_auroc(labels: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if positive.size == 0 or negative.size == 0:
        raise ValueError("both classes must be present")
    concordant = 0.0
    ties = 0.0
    for positive_score in positive:
        concordant += float((positive_score > negative).sum())
        ties += float((positive_score == negative).sum())
    denominator = positive.size * negative.size
    return (concordant + 0.5 * ties) / denominator


def naive_average_precision(labels: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    positive_count = int((labels == 1).sum())
    if positive_count == 0:
        raise ValueError("at least one positive label is required")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    running_precision_sum = 0.0
    seen_positive = 0
    for rank, label in enumerate(sorted_labels, start=1):
        if label == 1:
            seen_positive += 1
            running_precision_sum += seen_positive / rank
    return running_precision_sum / positive_count


def naive_info_nce_loss(
    embeddings: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    temperature: float,
) -> float:
    similarity = embeddings @ targets.T / temperature
    total = 0.0
    for index in range(embeddings.shape[0]):
        logits = similarity[index]
        log_softmax = logits - _logsumexp(logits)
        total += weights[index] * log_softmax[index]
    return -total


def _logsumexp(values: NDArray[np.float64]) -> float:
    maximum = float(values.max())
    return maximum + math.log(float(np.exp(values - maximum).sum()))


def naive_icc_two_one(ratings: NDArray[np.float64]) -> float:
    subject_count, rater_count = ratings.shape
    grand_mean = float(ratings.mean())
    subject_means = ratings.mean(axis=1)
    rater_means = ratings.mean(axis=0)
    mean_square_subject = float(rater_count * ((subject_means - grand_mean) ** 2).sum() / (subject_count - 1))
    mean_square_rater = float(subject_count * ((rater_means - grand_mean) ** 2).sum() / (rater_count - 1))
    residual = ratings - subject_means[:, None] - rater_means[None, :] + grand_mean
    mean_square_error = float((residual**2).sum() / ((subject_count - 1) * (rater_count - 1)))
    numerator = mean_square_subject - mean_square_error
    denominator = (
        mean_square_subject
        + (rater_count - 1) * mean_square_error
        + rater_count * (mean_square_rater - mean_square_error) / subject_count
    )
    return numerator / denominator if denominator > 1e-12 else 0.0


def naive_harrell_c(
    times: NDArray[np.float64],
    events: NDArray[np.int64],
    scores: NDArray[np.float64],
) -> float:
    comparable = 0
    concordant = 0.0
    for first in range(times.shape[0]):
        if events[first] != 1:
            continue
        for second in range(times.shape[0]):
            if second == first or times[second] <= times[first]:
                continue
            comparable += 1
            if scores[first] > scores[second]:
                concordant += 1.0
            elif scores[first] == scores[second]:
                concordant += 0.5
    return concordant / comparable if comparable else float("nan")


def naive_disattenuated_ceiling(observed: float, reliability: float) -> float:
    return 0.5 + (observed - 0.5) / math.sqrt(reliability)


def naive_permutation_null_sd(positive_count: int, negative_count: int) -> float:
    total = positive_count + negative_count
    return math.sqrt((total + 1.0) / (12.0 * positive_count * negative_count))


def naive_e_value(risk_ratio: float) -> float:
    return risk_ratio + math.sqrt(risk_ratio * (risk_ratio - 1.0))


def naive_interaction_ratio(joint: float, separate: tuple[float, ...]) -> float:
    return joint / sum(separate)
