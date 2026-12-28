from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RankingStatistic:
    value: float
    n_positive: int
    n_negative: int
    ties: int


def midranks(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    index = 0
    while index < sorted_scores.shape[0]:
        stop = index
        while stop + 1 < sorted_scores.shape[0] and sorted_scores[stop + 1] == sorted_scores[index]:
            stop += 1
        average_rank = 0.5 * (index + stop) + 1.0
        ranks[order[index : stop + 1]] = average_rank
        index = stop + 1
    return ranks


def auroc(labels: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    if labels.shape != scores.shape:
        raise ValueError("labels and scores must be aligned")
    positive = labels == 1
    negative = labels == 0
    if not positive.any() or not negative.any():
        raise ValueError("both classes must be present to compute an area under the curve")
    ranks = midranks(scores)
    positive_count = int(positive.sum())
    negative_count = int(negative.sum())
    rank_sum = float(ranks[positive].sum())
    return float((rank_sum - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count))


def auroc_with_ties(labels: NDArray[np.int64], scores: NDArray[np.float64]) -> RankingStatistic:
    value = auroc(labels, scores)
    unique_tie_groups = 0
    _, counts = np.unique(scores, return_counts=True)
    unique_tie_groups = int((counts > 1).sum())
    return RankingStatistic(
        value=value,
        n_positive=int((labels == 1).sum()),
        n_negative=int((labels == 0).sum()),
        ties=unique_tie_groups,
    )


def average_precision(labels: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    if labels.shape != scores.shape:
        raise ValueError("labels and scores must be aligned")
    positive_count = int((labels == 1).sum())
    if positive_count == 0:
        raise ValueError("at least one positive label is required")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = scores[order]
    ranks = np.arange(1, sorted_labels.shape[0] + 1, dtype=np.float64)
    cumulative_positive = np.cumsum(sorted_labels)
    precision = cumulative_positive / ranks
    recall = cumulative_positive / positive_count
    same_score = np.zeros(sorted_scores.shape[0], dtype=bool)
    same_score[:-1] = sorted_scores[:-1] == sorted_scores[1:]
    keep = ~same_score
    precision_at_threshold = precision[keep]
    recall_at_threshold = recall[keep]
    previous_recall = np.concatenate([[0.0], recall_at_threshold[:-1]])
    return float(((recall_at_threshold - previous_recall) * precision_at_threshold).sum())


def sensitivity_at_specificity(
    labels: NDArray[np.int64],
    scores: NDArray[np.float64],
    target_specificity: float = 0.90,
) -> float:
    if not 0.0 < target_specificity < 1.0:
        raise ValueError("target specificity must lie strictly between zero and one")
    negative_scores = scores[labels == 0]
    positive_scores = scores[labels == 1]
    if negative_scores.size == 0 or positive_scores.size == 0:
        raise ValueError("both classes must be present")
    threshold = float(np.quantile(negative_scores, 1.0 - target_specificity))
    return float((positive_scores > threshold).mean())


def harrell_c_index(
    times: NDArray[np.float64],
    events: NDArray[np.int64],
    scores: NDArray[np.float64],
) -> float:
    comparable = 0
    concordant = 0.0
    for first in range(times.shape[0]):
        if events[first] != 1:
            continue
        later = times > times[first]
        if not later.any():
            continue
        comparable += int(later.sum())
        concordant += float((scores[later] < scores[first]).sum())
        concordant += 0.5 * float((scores[later] == scores[first]).sum())
    if comparable == 0:
        return float("nan")
    return concordant / comparable


def grouped_auroc(
    labels: NDArray[np.int64],
    scores: NDArray[np.float64],
    groups: NDArray[np.object_],
) -> dict[str, float]:
    results: dict[str, float] = {}
    for group in sorted({str(value) for value in groups}):
        selection = np.array([str(value) == group for value in groups])
        if labels[selection].min() == labels[selection].max():
            results[group] = float("nan")
            continue
        results[group] = auroc(labels[selection], scores[selection])
    return results


def pooled_from_group_counts(values: NDArray[np.float64], counts: NDArray[np.int64]) -> float:
    if counts.sum() == 0:
        raise ValueError("group counts must not be empty")
    return float((values * counts).sum() / counts.sum())
