from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from vascuimmune_bionet.utils.tensor import tensor_call


@dataclass(frozen=True)
class PenalizedLogisticFit:
    weights: torch.Tensor
    intercept: torch.Tensor
    iterations: int
    converged: bool
    negative_log_likelihood: float


class PenalizedLogisticHead(nn.Module):
    def __init__(self, feature_dim: int, l2_penalty: float = 1e-3) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)
        self.l2_penalty = l2_penalty

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return tensor_call(self.linear, features).squeeze(-1)

    def fit(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
        maximum_iterations: int = 400,
        tolerance: float = 1e-8,
    ) -> PenalizedLogisticFit:
        optimizer: torch.optim.Optimizer = torch.optim.LBFGS(
            self.parameters(),
            max_iter=maximum_iterations,
            tolerance_grad=tolerance,
            line_search_fn="strong_wolfe",
        )
        weights = (
            sample_weights if sample_weights is not None else torch.ones_like(labels, dtype=features.dtype)
        )
        iterations = 0

        def closure() -> float:
            nonlocal iterations
            optimizer.zero_grad()
            logits = self.forward(features)
            per_sample = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels, reduction="none"
            )
            penalty = self.l2_penalty * self.linear.weight.pow(2).sum()
            loss = (weights * per_sample).sum() / weights.sum().clamp_min(1e-8) + penalty
            torch.autograd.backward(loss)
            iterations += 1
            return float(loss.detach().item())

        optimizer.step(closure)
        with torch.no_grad():
            logits = self.forward(features)
            per_sample = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels, reduction="none"
            )
            final = float(((weights * per_sample).sum() / weights.sum().clamp_min(1e-8)).item())
        return PenalizedLogisticFit(
            weights=self.linear.weight.detach().clone(),
            intercept=self.linear.bias.detach().clone(),
            iterations=iterations,
            converged=iterations < maximum_iterations,
            negative_log_likelihood=final,
        )

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.forward(features))


class RetinalAgeGapHead(nn.Module):
    def __init__(self, feature_dim: int, l2_penalty: float = 1e-3) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)
        self.l2_penalty = l2_penalty

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return tensor_call(self.linear, features).squeeze(-1)

    def fit(
        self,
        features: torch.Tensor,
        ages: torch.Tensor,
        maximum_iterations: int = 400,
    ) -> PenalizedLogisticFit:
        optimizer: torch.optim.Optimizer = torch.optim.LBFGS(
            self.parameters(), max_iter=maximum_iterations, line_search_fn="strong_wolfe"
        )
        iterations = 0

        def closure() -> float:
            nonlocal iterations
            optimizer.zero_grad()
            residual = self.forward(features) - ages
            loss = residual.pow(2).mean() + self.l2_penalty * self.linear.weight.pow(2).sum()
            torch.autograd.backward(loss)
            iterations += 1
            return float(loss.detach().item())

        optimizer.step(closure)
        with torch.no_grad():
            final = float((self.forward(features) - ages).pow(2).mean().item())
        return PenalizedLogisticFit(
            weights=self.linear.weight.detach().clone(),
            intercept=self.linear.bias.detach().clone(),
            iterations=iterations,
            converged=iterations < maximum_iterations,
            negative_log_likelihood=final,
        )

    def age_gap(self, features: torch.Tensor, ages: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.forward(features) - ages


class CoxConcordanceHead(nn.Module):
    def __init__(self, feature_dim: int, l2_penalty: float = 1e-2) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)
        self.l2_penalty = l2_penalty

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return tensor_call(self.linear, features).squeeze(-1)

    def fit(
        self,
        features: torch.Tensor,
        event_times: torch.Tensor,
        events: torch.Tensor,
        maximum_iterations: int = 400,
    ) -> PenalizedLogisticFit:
        order = torch.argsort(event_times, descending=True)
        sorted_features = features[order]
        sorted_events = events[order]
        optimizer: torch.optim.Optimizer = torch.optim.LBFGS(
            self.parameters(), max_iter=maximum_iterations, line_search_fn="strong_wolfe"
        )
        iterations = 0

        def closure() -> float:
            nonlocal iterations
            optimizer.zero_grad()
            risk = self.forward(sorted_features)
            shifted = risk - risk.max()
            log_cumulative = torch.logcumsumexp(shifted, dim=0)
            contribution = shifted - log_cumulative
            loss = -(contribution * sorted_events).sum() / sorted_events.sum().clamp_min(1.0)
            loss = loss + self.l2_penalty * self.linear.weight.pow(2).sum()
            torch.autograd.backward(loss)
            iterations += 1
            return float(loss.detach().item())

        optimizer.step(closure)
        with torch.no_grad():
            final = closure()
        return PenalizedLogisticFit(
            weights=self.linear.weight.detach().clone(),
            intercept=self.linear.bias.detach().clone(),
            iterations=iterations,
            converged=iterations < maximum_iterations,
            negative_log_likelihood=final,
        )

    def risk_score(self, features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.forward(features)


class PoissonBurdenHead(nn.Module):
    def __init__(self, feature_dim: int, l2_penalty: float = 1e-2) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)
        self.l2_penalty = l2_penalty

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return tensor_call(self.linear, features).squeeze(-1)

    def fit(
        self,
        features: torch.Tensor,
        counts: torch.Tensor,
        exposure: torch.Tensor | None = None,
        maximum_iterations: int = 400,
    ) -> PenalizedLogisticFit:
        offset = torch.log(exposure.clamp_min(1e-8)) if exposure is not None else torch.zeros_like(counts)
        optimizer: torch.optim.Optimizer = torch.optim.LBFGS(
            self.parameters(), max_iter=maximum_iterations, line_search_fn="strong_wolfe"
        )
        iterations = 0

        def closure() -> float:
            nonlocal iterations
            optimizer.zero_grad()
            rate = torch.exp(self.forward(features) + offset).clamp_min(1e-8)
            loss = (rate - counts * torch.log(rate)).mean() + self.l2_penalty * self.linear.weight.pow(
                2
            ).sum()
            torch.autograd.backward(loss)
            iterations += 1
            return float(loss.detach().item())

        optimizer.step(closure)
        with torch.no_grad():
            final = closure()
        return PenalizedLogisticFit(
            weights=self.linear.weight.detach().clone(),
            intercept=self.linear.bias.detach().clone(),
            iterations=iterations,
            converged=iterations < maximum_iterations,
            negative_log_likelihood=final,
        )

    def rate_ratio_per_sd(self, feature_scale: float) -> float:
        coefficient = float(self.linear.weight.detach().reshape(-1)[0].item())
        return float(np.exp(coefficient * feature_scale))



def standardize_within_fold(
    features: NDArray[np.float64],
    reference: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    source = reference if reference is not None else features
    mean = source.mean(axis=0, keepdims=True)
    scale = source.std(axis=0, keepdims=True)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return (features - mean) / scale, mean.reshape(-1), scale.reshape(-1)


def withhold_target_matrix(
    program_scores: NDArray[np.float64],
    participant_index: NDArray[np.int64],
) -> NDArray[np.float64]:
    withheld = program_scores.copy()
    withheld[participant_index] = np.nan
    return withheld
