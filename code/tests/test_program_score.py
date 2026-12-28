from __future__ import annotations

import numpy as np
import pytest
import torch

from vascuimmune_bionet.data.program_score import (
    ModuleScoreInput,
    assign_cut_point_label,
    cell_composition_adjustment,
    composite_from_modules,
    compute_module_scores,
    fit_cell_composition_model,
    fit_cross_sample_standardisation,
    fit_fold_target_preprocessor,
    module_gene_sets,
    residualize_program_score,
)
from vascuimmune_bionet.data.schema import MODULE_LOADINGS


def test_module_gene_sets_are_contiguous_and_sized() -> None:
    genes = tuple(f"gene_{index}" for index in range(1521))
    sets = module_gene_sets(genes)
    assert len(sets) == 5
    assert [len(module) for module in sets] == [412, 368, 291, 247, 203]
    assert sets[0][0] == 0
    assert sets[1][0] == 412


def test_assign_cut_point_label_returns_the_declared_fraction() -> None:
    rng = np.random.default_rng(1)
    values = rng.normal(size=1000)
    label, cut = assign_cut_point_label(values, "top_tertile")
    assert label.sum() == pytest.approx(334, abs=5)
    assert cut == pytest.approx(np.quantile(values, 2.0 / 3.0))


def test_module_scores_are_not_identically_zero_after_cross_sample_z_scoring() -> None:
    rng = np.random.default_rng(5)
    count = 40
    genes = 1521
    matrix = torch.from_numpy(rng.normal(size=(count, genes)))
    standardisation = fit_cross_sample_standardisation(matrix)
    sets = module_gene_sets(tuple(f"gene_{index}" for index in range(genes)))
    scores = []
    for index in range(count):
        record = ModuleScoreInput(
            participant_id=f"p{index}",
            age_years=60.0,
            sex=0,
            centre="c0",
            batch="b0",
            expression=matrix[index],
            gene_index={f"gene_{gene}": gene for gene in range(genes)},
        )
        result = compute_module_scores(record, sets, standardisation=standardisation)
        scores.append(result.module_scores)
    stacked = torch.stack(scores)
    assert float(stacked.abs().max().item()) > 0.05
    assert float(stacked.std(dim=0).min().item()) > 0.02
    assert abs(float(standardisation.gene_std.mean().item()) - 1.0) < 0.2


def test_composite_from_modules_applies_the_loadings() -> None:
    module_scores = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    composite = composite_from_modules(module_scores)
    expected = float(np.dot([1.0, 2.0, 3.0, 4.0, 5.0], MODULE_LOADINGS))
    assert composite[0] == pytest.approx(expected)


def test_residualization_removes_the_modelled_variance() -> None:
    rng = np.random.default_rng(2)
    count = 400
    ages = rng.normal(60, 8, size=count)
    sexes = rng.integers(0, 2, size=count)
    centres = np.array(["c0", "c1", "c2", "c3"])[rng.integers(0, 4, size=count)]
    batches = np.array(["b0", "b1"])[rng.integers(0, 2, size=count)]
    composite = 2.0 * (ages - 60) + 1.0 * sexes
    result = residualize_program_score(composite, ages, sexes, centres, batches)
    assert result.design_rank > 1
    assert abs(float(result.residuals.mean().item())) < 1e-3
    assert result.removed_variance_fraction == pytest.approx(1.0, abs=1e-3)


def test_residualization_detaches_the_age_correlation() -> None:
    rng = np.random.default_rng(3)
    count = 300
    ages = rng.normal(55, 9, size=count)
    sexes = rng.integers(0, 2, size=count)
    centres = np.full(count, "c0", dtype=object)
    batches = np.full(count, "b0", dtype=object)
    composite = 0.6 * ages
    result = residualize_program_score(composite, ages, sexes, centres, batches)
    assert result.residuals.numpy().std() < 1e-6
    assert result.removed_variance_fraction == pytest.approx(1.0, abs=1e-3)


def test_fold_preprocessor_does_not_depend_on_held_out_labels() -> None:
    rng = np.random.default_rng(6)
    train_count = 300
    held_count = 120
    ages = rng.normal(60, 8, size=train_count + held_count)
    sexes = rng.integers(0, 2, size=train_count + held_count)
    centres = np.array(["c0", "c1", "c2", "c3"])[rng.integers(0, 4, size=train_count + held_count)]
    batches = np.array(["b0", "b1"])[rng.integers(0, 2, size=train_count + held_count)]
    composite = 0.05 * ages + 0.4 * sexes + rng.normal(0, 1, size=train_count + held_count)
    train = slice(0, train_count)
    held = slice(train_count, None)
    first = fit_fold_target_preprocessor(
        composite[train], ages[train], sexes[train], centres[train], batches[train]
    )
    shifted = composite.copy()
    shifted[held] = shifted[held] + 10.0
    second = fit_fold_target_preprocessor(
        shifted[train], ages[train], sexes[train], centres[train], batches[train]
    )
    assert first.cut_point == second.cut_point
    assert torch.equal(first.coefficients, second.coefficients)
    held_result = first.residualize(
        composite[held], ages[held], sexes[held], centres[held], batches[held]
    )
    labels = first.binarize(held_result.residuals.numpy().astype(np.float64))
    assert labels.shape == (held_count,)
    assert 0.05 < float(labels.mean()) < 0.95


def test_cell_composition_adjustment_reduces_variance() -> None:
    rng = np.random.default_rng(4)
    count = 200
    proportions = rng.uniform(0.02, 0.4, size=count)
    scores = np.column_stack([0.5 * proportions + rng.normal(0, 0.1, size=count) for _ in range(5)])
    model = fit_cell_composition_model(scores, proportions)
    adjusted, explained = model.adjust(scores, proportions)
    assert 0.0 <= explained <= 1.0
    assert adjusted.shape == scores.shape
    assert np.var(adjusted.sum(axis=1)) <= np.var(scores.sum(axis=1))
    same_adjusted, same_explained = cell_composition_adjustment(scores, proportions)
    assert np.allclose(adjusted, same_adjusted)
    assert explained == pytest.approx(same_explained)
