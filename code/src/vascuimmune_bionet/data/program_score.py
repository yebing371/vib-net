from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import stats

from vascuimmune_bionet.data.schema import (
    MODULE_GENE_COUNTS,
    MODULE_LOADINGS,
    MODULE_ORDER,
    loadings_tensor,
)

CutPointDefinition = Literal["top_tertile", "top_quartile", "above_median"]


@dataclass(frozen=True)
class ModuleScoreInput:
    participant_id: str
    age_years: float
    sex: int
    centre: str
    batch: str
    expression: torch.Tensor
    gene_index: dict[str, int]
    monocyte_proportion: float | None = None


@dataclass(frozen=True)
class ModuleScoreResult:
    participant_id: str
    module_scores: torch.Tensor
    composite: float
    covered_genes: int
    supports_full_vector: bool


@dataclass(frozen=True)
class CrossSampleStandardisation:
    gene_mean: torch.Tensor
    gene_std: torch.Tensor


@dataclass(frozen=True)
class ResidualizationResult:
    residuals: torch.Tensor
    coefficients: torch.Tensor
    design_rank: int
    removed_variance_fraction: float


@dataclass(frozen=True)
class CellCompositionModel:
    coefficients: NDArray[np.float64]

    def adjust(
        self,
        module_scores: NDArray[np.float64],
        monocyte_proportions: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float]:
        design = np.stack(
            [np.ones_like(monocyte_proportions), monocyte_proportions], axis=1
        ).astype(np.float64)
        fitted = design @ self.coefficients
        adjusted = module_scores - fitted
        residual_variance = float((adjusted**2).sum())
        total_variance = float(((module_scores - module_scores.mean(axis=0)) ** 2).sum())
        explained = 1.0 - residual_variance / max(total_variance, 1e-12)
        return adjusted, explained


@dataclass(frozen=True)
class FoldTargetPreprocessor:
    centre_levels: tuple[str, ...]
    batch_levels: tuple[str, ...]
    age_mean: float
    age_std: float
    coefficients: torch.Tensor
    cut_point: float | None

    def _design_matrix(
        self,
        ages: NDArray[np.float64],
        sexes: NDArray[np.int64],
        centres: NDArray[np.object_],
        batches: NDArray[np.object_],
    ) -> NDArray[np.float64]:
        columns: list[NDArray[np.float64]] = [
            np.ones_like(ages, dtype=np.float64),
            (ages - self.age_mean) / self.age_std,
            sexes.astype(np.float64),
        ]
        for level in self.centre_levels[1:]:
            columns.append(np.array([str(value) == level for value in centres], dtype=np.float64))
        for level in self.batch_levels[1:]:
            columns.append(np.array([str(value) == level for value in batches], dtype=np.float64))
        return np.stack(columns, axis=1)

    def residualize(
        self,
        composites: NDArray[np.float64],
        ages: NDArray[np.float64],
        sexes: NDArray[np.int64],
        centres: NDArray[np.object_],
        batches: NDArray[np.object_],
    ) -> ResidualizationResult:
        design = self._design_matrix(ages, sexes, centres, batches)
        solution = self.coefficients.numpy().astype(np.float64)
        target = composites.astype(np.float64)
        fitted = design @ solution
        residuals = target - fitted
        total = float(((target - target.mean()) ** 2).sum())
        explained = float(((fitted - target.mean()) ** 2).sum())
        removed = explained / total if total > 1e-12 else 0.0
        return ResidualizationResult(
            residuals=torch.from_numpy(residuals).to(torch.float32),
            coefficients=self.coefficients,
            design_rank=int(np.linalg.matrix_rank(design)),
            removed_variance_fraction=removed,
        )

    def binarize(self, residuals: NDArray[np.float64]) -> NDArray[np.bool_]:
        if self.cut_point is None:
            raise ValueError("the preprocessor was fitted without a cut point")
        return np.asarray(residuals >= self.cut_point, dtype=np.bool_)


def fit_cross_sample_standardisation(
    expression_matrix: torch.Tensor,
    minimum_std: float = 1e-8,
) -> CrossSampleStandardisation:
    if expression_matrix.dim() != 2:
        raise ValueError("the cohort expression matrix must be samples by genes")
    values = expression_matrix.to(torch.float64)
    gene_mean = values.mean(dim=0)
    gene_std = values.std(dim=0, unbiased=True).clamp_min(minimum_std)
    return CrossSampleStandardisation(
        gene_mean=gene_mean.to(torch.float32),
        gene_std=gene_std.to(torch.float32),
    )


def module_gene_sets(
    gene_order: tuple[str, ...],
    module_sizes: tuple[int, ...] = MODULE_GENE_COUNTS,
    offset: int = 0,
) -> tuple[tuple[int, ...], ...]:
    total = sum(module_sizes)
    if total > len(gene_order):
        raise ValueError("gene order is shorter than the declared module sizes")
    sets: list[tuple[int, ...]] = []
    cursor = offset
    for size in module_sizes:
        sets.append(tuple(range(cursor, cursor + size)))
        cursor += size
    return tuple(sets)


def compute_module_scores(
    record: ModuleScoreInput,
    gene_sets: tuple[tuple[int, ...], ...],
    minimum_coverage: float = 0.90,
    standardisation: CrossSampleStandardisation | None = None,
) -> ModuleScoreResult:
    expression = record.expression.to(torch.float64)
    if standardisation is not None:
        standardised = (expression - standardisation.gene_mean.to(torch.float64)) / (
            standardisation.gene_std.to(torch.float64)
        )
    else:
        standardised = expression
    scores: list[float] = []
    covered = 0
    total_genes = 0
    for gene_indices in gene_sets:
        present = [index for index in gene_indices if index < standardised.numel()]
        total_genes += len(gene_indices)
        covered += len(present)
        if not present:
            scores.append(0.0)
            continue
        values = standardised[torch.tensor(present, dtype=torch.long)]
        scores.append(float(values.mean().item()))
    module_scores = torch.tensor(scores, dtype=torch.float64)
    composite = float((module_scores * loadings_tensor(torch.float64)).sum().item())
    return ModuleScoreResult(
        participant_id=record.participant_id,
        module_scores=module_scores.to(torch.float32),
        composite=composite,
        covered_genes=covered,
        supports_full_vector=(covered / total_genes) >= minimum_coverage,
    )


def build_design_matrix(
    ages: NDArray[np.float64],
    sexes: NDArray[np.int64],
    centres: NDArray[np.object_],
    batches: NDArray[np.object_],
) -> NDArray[np.float64]:
    centre_levels = tuple(sorted({str(level) for level in centres}))
    batch_levels = tuple(sorted({str(level) for level in batches}))
    age_mean = float(ages.mean())
    age_std = max(float(ages.std()), 1e-8)
    columns: list[NDArray[np.float64]] = [
        np.ones_like(ages, dtype=np.float64),
        (ages - age_mean) / age_std,
        sexes.astype(np.float64),
    ]
    for level in centre_levels[1:]:
        columns.append(np.array([str(value) == level for value in centres], dtype=np.float64))
    for level in batch_levels[1:]:
        columns.append(np.array([str(value) == level for value in batches], dtype=np.float64))
    return np.stack(columns, axis=1)


def residualize_program_score(
    composites: NDArray[np.float64],
    ages: NDArray[np.float64],
    sexes: NDArray[np.int64],
    centres: NDArray[np.object_],
    batches: NDArray[np.object_],
    weights: NDArray[np.float64] | None = None,
) -> ResidualizationResult:
    design = build_design_matrix(ages, sexes, centres, batches)
    target = composites.astype(np.float64)
    if weights is not None:
        root = np.sqrt(weights)
        solution, _, rank, _ = np.linalg.lstsq(design * root[:, None], target * root, rcond=None)
    else:
        solution, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    fitted = design @ solution
    residuals = target - fitted
    total = float(((target - target.mean()) ** 2).sum())
    explained = float(((fitted - target.mean()) ** 2).sum())
    removed = explained / total if total > 1e-12 else 0.0
    return ResidualizationResult(
        residuals=torch.from_numpy(residuals).to(torch.float32),
        coefficients=torch.from_numpy(solution).to(torch.float32),
        design_rank=int(rank),
        removed_variance_fraction=removed,
    )


def fit_fold_target_preprocessor(
    composites: NDArray[np.float64],
    ages: NDArray[np.float64],
    sexes: NDArray[np.int64],
    centres: NDArray[np.object_],
    batches: NDArray[np.object_],
    definition: CutPointDefinition = "top_tertile",
    weights: NDArray[np.float64] | None = None,
) -> FoldTargetPreprocessor:
    design = build_design_matrix(ages, sexes, centres, batches)
    target = composites.astype(np.float64)
    if weights is not None:
        root = np.sqrt(weights)
        solution, _, _, _ = np.linalg.lstsq(design * root[:, None], target * root, rcond=None)
    else:
        solution, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    residuals = target - design @ solution
    quantile = {"top_tertile": 2.0 / 3.0, "top_quartile": 0.75, "above_median": 0.5}[definition]
    cut_point = float(np.quantile(residuals, quantile))
    return FoldTargetPreprocessor(
        centre_levels=tuple(sorted({str(level) for level in centres})),
        batch_levels=tuple(sorted({str(level) for level in batches})),
        age_mean=float(ages.mean()),
        age_std=max(float(ages.std()), 1e-8),
        coefficients=torch.from_numpy(solution).to(torch.float32),
        cut_point=cut_point,
    )


def fit_cell_composition_model(
    module_scores: NDArray[np.float64],
    monocyte_proportions: NDArray[np.float64],
) -> CellCompositionModel:
    design = np.stack([np.ones_like(monocyte_proportions), monocyte_proportions], axis=1).astype(np.float64)
    solution, _, _, _ = np.linalg.lstsq(design, module_scores, rcond=None)
    coefficients = np.asarray(solution, dtype=np.float64)
    return CellCompositionModel(coefficients=coefficients)


def assign_cut_point_label(
    values: NDArray[np.float64],
    definition: CutPointDefinition,
) -> tuple[NDArray[np.bool_], float]:
    fraction = {"top_tertile": 2.0 / 3.0, "top_quartile": 0.75, "above_median": 0.5}[definition]
    cut = float(np.quantile(values, fraction))
    return values >= cut, cut


def cell_composition_adjustment(
    module_scores: NDArray[np.float64],
    monocyte_proportions: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    return fit_cell_composition_model(module_scores, monocyte_proportions).adjust(
        module_scores, monocyte_proportions
    )


def composite_from_modules(module_scores: NDArray[np.float64]) -> NDArray[np.float64]:
    if module_scores.shape[1] != len(MODULE_LOADINGS):
        raise ValueError("module matrix must carry one column per declared module")
    return module_scores @ np.array(MODULE_LOADINGS, dtype=np.float64)


def spearman_with_interval(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, tuple[float, float]]:
    coefficient, _ = stats.spearmanr(first, second)
    rng = np.random.default_rng(seed)
    size = first.shape[0]
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = rng.integers(0, size, size=size)
        draws[index] = stats.spearmanr(first[selection], second[selection]).statistic
    draws = draws[np.isfinite(draws)]
    low, high = np.quantile(draws, [0.025, 0.975]) if draws.size else (float("nan"), float("nan"))
    return float(coefficient), (float(low), float(high))


def module_names() -> tuple[str, ...]:
    return MODULE_ORDER
