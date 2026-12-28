from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats


@dataclass(frozen=True)
class MediationEstimate:
    total_effect: float
    direct_effect: float
    indirect_effect: float
    proportion_mediated: float
    a_path: float
    b_path: float
    e_value: float
    e_value_from_lower_bound: float
    risk_ratio: float


def decompose_log_odds(total_effect: float, direct_effect: float) -> tuple[float, float]:
    indirect = total_effect - direct_effect
    proportion = indirect / total_effect if abs(total_effect) > 1e-12 else 0.0
    return indirect, proportion


def odds_ratio_from_log_odds(log_odds: float) -> float:
    return float(np.exp(log_odds))


def risk_ratio_from_odds_ratio(odds_ratio: float, prevalence: float) -> float:
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must lie strictly between zero and one")
    return float(odds_ratio / (1.0 - prevalence + prevalence * odds_ratio))


def risk_ratio_square_root_approximation(odds_ratio: float) -> float:
    return float(np.sqrt(odds_ratio))


def e_value_risk_ratio(risk_ratio: float) -> float:
    if risk_ratio < 1.0:
        risk_ratio = 1.0 / max(risk_ratio, 1e-12)
    return float(risk_ratio + np.sqrt(risk_ratio * (risk_ratio - 1.0)))


def e_value_from_indirect_effect(indirect_log_odds: float) -> float:
    odds_ratio = odds_ratio_from_log_odds(abs(indirect_log_odds))
    return e_value_risk_ratio(risk_ratio_square_root_approximation(odds_ratio))


def standardise(values: NDArray[np.float64]) -> NDArray[np.float64]:
    spread = float(values.std(ddof=1))
    return (values - float(values.mean())) / (spread if spread > 1e-12 else 1.0)


def logistic_coefficient(
    outcome: NDArray[np.int64],
    design: NDArray[np.float64],
    l2_penalty: float = 1e-6,
    maximum_iterations: int = 100,
    tolerance: float = 1e-10,
) -> NDArray[np.float64]:
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(maximum_iterations):
        linear = design @ coefficients
        probability = 1.0 / (1.0 + np.exp(-np.clip(linear, -30.0, 30.0)))
        weight = np.clip(probability * (1.0 - probability), 1e-8, None)
        gradient = design.T @ (outcome - probability) - l2_penalty * coefficients
        hessian = design.T @ (design * weight[:, None]) + l2_penalty * np.eye(design.shape[1])
        step = np.linalg.solve(hessian, gradient)
        coefficients = coefficients + step
        if float(np.max(np.abs(step))) < tolerance:
            break
    return coefficients


def mediation_decomposition(
    outcome: NDArray[np.int64],
    exposure: NDArray[np.float64],
    mediator: NDArray[np.float64],
    covariates: NDArray[np.float64],
    logistic_penalty: float = 1e-6,
) -> MediationEstimate:
    standardised_exposure = standardise(exposure)
    standardised_mediator = standardise(mediator)
    intercept = np.ones((exposure.shape[0], 1), dtype=np.float64)
    total_design = np.column_stack([intercept, standardised_exposure, covariates])
    total_coefficients = logistic_coefficient(outcome, total_design, logistic_penalty)
    direct_design = np.column_stack([intercept, standardised_exposure, standardised_mediator, covariates])
    direct_coefficients = logistic_coefficient(outcome, direct_design, logistic_penalty)
    mediator_design = np.column_stack([intercept, standardised_exposure, covariates])
    a_path = np.linalg.lstsq(mediator_design, standardised_mediator, rcond=None)[0][1]
    b_path = direct_coefficients[2]
    indirect, proportion = decompose_log_odds(total_coefficients[1], direct_coefficients[1])
    return MediationEstimate(
        total_effect=float(total_coefficients[1]),
        direct_effect=float(direct_coefficients[1]),
        indirect_effect=float(indirect),
        proportion_mediated=float(proportion),
        a_path=float(a_path),
        b_path=float(b_path),
        e_value=e_value_from_indirect_effect(indirect),
        e_value_from_lower_bound=0.0,
        risk_ratio=risk_ratio_square_root_approximation(odds_ratio_from_log_odds(abs(indirect))),
    )


def bootstrap_mediation(
    outcome: NDArray[np.int64],
    exposure: NDArray[np.float64],
    mediator: NDArray[np.float64],
    covariates: NDArray[np.float64],
    resamples: int = 1000,
    seed: int = 7,
) -> dict[str, tuple[float, float, float]]:
    point = mediation_decomposition(outcome, exposure, mediator, covariates)
    rng = np.random.default_rng(seed)
    total = np.empty(resamples, dtype=np.float64)
    direct = np.empty(resamples, dtype=np.float64)
    indirect = np.empty(resamples, dtype=np.float64)
    proportion = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = rng.integers(0, outcome.shape[0], size=outcome.shape[0])
        if outcome[selection].min() == outcome[selection].max():
            total[index] = direct[index] = indirect[index] = proportion[index] = np.nan
            continue
        estimate = mediation_decomposition(
            outcome[selection], exposure[selection], mediator[selection], covariates[selection]
        )
        total[index] = estimate.total_effect
        direct[index] = estimate.direct_effect
        indirect[index] = estimate.indirect_effect
        proportion[index] = estimate.proportion_mediated
    output: dict[str, tuple[float, float, float]] = {}
    for name, draws, value in (
        ("total", total, point.total_effect),
        ("direct", direct, point.direct_effect),
        ("indirect", indirect, point.indirect_effect),
        ("proportion", proportion, point.proportion_mediated),
    ):
        finite = draws[np.isfinite(draws)]
        low, high = np.quantile(finite, [0.025, 0.975])
        output[name] = (float(value), float(low), float(high))
    output["e_value"] = (
        point.e_value,
        e_value_from_indirect_effect(output["indirect"][1]),
        e_value_from_indirect_effect(output["indirect"][2]),
    )
    return output


def threshold_sensitivity(
    outcome: NDArray[np.int64],
    exposure: NDArray[np.float64],
    mediator: NDArray[np.float64],
    covariates: NDArray[np.float64],
    threshold_standard_deviation: float,
) -> tuple[float, float]:
    low = mediation_decomposition(
        outcome, exposure, mediator - threshold_standard_deviation, covariates
    ).proportion_mediated
    high = mediation_decomposition(
        outcome, exposure, mediator + threshold_standard_deviation, covariates
    ).proportion_mediated
    return float(min(low, high)), float(max(low, high))


def exposure_mediator_correlation(
    exposure: NDArray[np.float64],
    mediator: NDArray[np.float64],
) -> float:
    return float(stats.pearsonr(exposure, mediator).statistic)
