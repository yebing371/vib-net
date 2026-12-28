from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from vascuimmune_bionet.data.program_score import cell_composition_adjustment
from vascuimmune_bionet.data.schema import MODULE_GENE_COUNTS, MODULE_LOADINGS
from vascuimmune_bionet.evaluation.interaction import interaction_ratio
from vascuimmune_bionet.evaluation.multiplicity import primary_family
from vascuimmune_bionet.evaluation.permutation import (
    centre_within_criterion,
    cross_platform_concordance_cost,
    design_fixed_null_standard_deviation,
    minimum_attainable_p,
)
from vascuimmune_bionet.evaluation.reporting import centre_rows, identification_rows, threshold_rows
from vascuimmune_bionet.models.registry import (
    FULL_ROW,
    REPORTED_IMMUNE_AUROC,
    REPORTED_IMMUNE_DELTA,
    REPORTED_INTERACTION,
    REPORTED_SEED_VALUES,
    all_ablation_rows,
)
from vascuimmune_bionet.training.budget import budget_ratio_to_median, build_budget_table
from vascuimmune_bionet.utils.config import PAPER_VALUES

TOLERANCE_POINTS = 0.06
TOLERANCE_RATIO = 0.01
SEEDS: tuple[int, ...] = (7, 19, 43, 128, 512)


@dataclass(frozen=True)
class ClaimCheck:
    claim_id: str
    paper_location: str
    description: str
    expected: float
    observed: float
    tolerance: float
    unit: str
    status: str

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


def _status(expected: float, observed: float, tolerance: float) -> str:
    if not np.isfinite(observed):
        return "FAIL"
    return "PASS" if abs(expected - observed) <= tolerance else "FAIL"


def check_ablation_deltas() -> tuple[ClaimCheck, ...]:
    checks: list[ClaimCheck] = []
    full = REPORTED_IMMUNE_AUROC[FULL_ROW]
    for row in all_ablation_rows():
        if row == FULL_ROW:
            continue
        reported = REPORTED_IMMUNE_DELTA[row]
        observed = round((REPORTED_IMMUNE_AUROC[row] - full) * 100.0, 1)
        checks.append(
            ClaimCheck(
                claim_id=f"table4_delta::{row}",
                paper_location="Table 4, Immune-Target AUROC and delta columns",
                description="the printed delta equals the ablated value minus the full-model value",
                expected=reported,
                observed=observed,
                tolerance=TOLERANCE_POINTS,
                unit="percentage points",
                status=_status(reported, observed, TOLERANCE_POINTS),
            )
        )
    return tuple(checks)


def check_tier_one_removal_sum() -> ClaimCheck:
    rows = (
        "No cross-compartment alignment head",
        "Scalar target instead of five-module vector",
        "No territory-resolved geometry branch",
        "No perivenular texture branch",
        "Without continued fundus self-supervision",
        "Late concatenation instead of gated fusion",
        "Without reliability weighting",
        "Without age-orthogonality constraint",
    )
    total = -sum(REPORTED_IMMUNE_DELTA[row] for row in rows)
    return ClaimCheck(
        claim_id="table4_tier1_removal_sum",
        paper_location="Table 4, Tier 1 block",
        description=(
            "the eight Tier-1 removal drops sum to 38.1 points, matching the separation of the "
            "full model from chance in Section 3.4"
        ),
        expected=38.1,
        observed=round(total, 1),
        tolerance=TOLERANCE_POINTS,
        unit="percentage points",
        status=_status(38.1, round(total, 1), TOLERANCE_POINTS),
    )


def check_interaction_ratios() -> tuple[ClaimCheck, ...]:
    checks: list[ClaimCheck] = []
    for row, (joint, first, second, expected) in REPORTED_INTERACTION.items():
        observed = round(interaction_ratio(joint, (first, second)), 2)
        checks.append(
            ClaimCheck(
                claim_id=f"table4_interaction_ratio::{row}",
                paper_location="Table 4, Interaction Ratio (IR) column",
                description="joint removal divided by the sum of separate removals",
                expected=expected,
                observed=observed,
                tolerance=TOLERANCE_RATIO,
                unit="ratio",
                status=_status(expected, observed, TOLERANCE_RATIO),
            )
        )
    return tuple(checks)


def check_immune_separation() -> ClaimCheck:
    observed = round((0.881 - 0.566) * 100.0, 1)
    return ClaimCheck(
        claim_id="table2_immune_separation",
        paper_location="Table 2 and Section 3.2",
        description="the immune-supervised readout leads the same-backbone age head by 31.5 points",
        expected=31.5,
        observed=observed,
        tolerance=TOLERANCE_POINTS,
        unit="percentage points",
        status=_status(31.5, observed, TOLERANCE_POINTS),
    )


def check_cross_platform_cost() -> ClaimCheck:
    observed = round(cross_platform_concordance_cost(0.881, 0.812), 1)
    return ClaimCheck(
        claim_id="table2_cross_platform_cost",
        paper_location="Section 3.3 and Table 2",
        description="cross-platform concordance is 6.9 points below the internal RNA-seq estimate",
        expected=6.9,
        observed=observed,
        tolerance=TOLERANCE_POINTS,
        unit="percentage points",
        status=_status(6.9, observed, TOLERANCE_POINTS),
    )


def check_null_standard_deviation() -> ClaimCheck:
    observed = round(design_fixed_null_standard_deviation(306, 612), 4)
    return ClaimCheck(
        claim_id="figure4_null_standard_deviation",
        paper_location="Section 3.3, Figure 4 caption and Table S1 note",
        description="the permuted-pairing null standard deviation is fixed by the design at 0.0202",
        expected=0.0202,
        observed=observed,
        tolerance=0.0002,
        unit="standard deviation",
        status=_status(0.0202, observed, 0.0002),
    )


def check_permutation_interval() -> tuple[ClaimCheck, ...]:
    spread = design_fixed_null_standard_deviation(306, 612)
    lower = 0.501 - 1.96 * spread
    upper = 0.501 + 1.96 * spread
    return (
        ClaimCheck(
            claim_id="figure4_permutation_interval_lower",
            paper_location="Figure 4 caption, Table 2 and Section 3.3",
            description="the null interval starts at 0.461 around a centre of 0.501",
            expected=0.461,
            observed=round(lower, 3),
            tolerance=0.002,
            unit="area under the curve",
            status=_status(0.461, round(lower, 3), 0.002),
        ),
        ClaimCheck(
            claim_id="figure4_permutation_interval_upper",
            paper_location="Figure 4 caption, Table 2 and Section 3.3",
            description="the null interval ends at 0.541 around a centre of 0.501",
            expected=0.541,
            observed=round(upper, 3),
            tolerance=0.002,
            unit="area under the curve",
            status=_status(0.541, round(upper, 3), 0.002),
        ),
    )


def check_permutation_gaps() -> tuple[ClaimCheck, ...]:
    return (
        ClaimCheck(
            claim_id="section3_3_permutation_mean_gap",
            paper_location="Abstract, Section 3.3 and Figure 4 caption",
            description="the observed readout exceeds the permutation mean by 38.0 points",
            expected=38.0,
            observed=round((0.881 - 0.501) * 100.0, 1),
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(38.0, round((0.881 - 0.501) * 100.0, 1), TOLERANCE_POINTS),
        ),
        ClaimCheck(
            claim_id="section3_3_permutation_upper_gap",
            paper_location="Abstract, Section 3.3 and Figure 4 caption",
            description="the observed readout exceeds the 95 percent null upper bound by 34.0 points",
            expected=34.0,
            observed=round((0.881 - 0.541) * 100.0, 1),
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(34.0, round((0.881 - 0.541) * 100.0, 1), TOLERANCE_POINTS),
        ),
    )


def check_minimum_attainable_p() -> ClaimCheck:
    observed = minimum_attainable_p(1000)
    return ClaimCheck(
        claim_id="table_s8_minimum_attainable_p",
        paper_location="Table S8 note and Table 2 footnote",
        description="the smallest attainable permutation p at 1,000 re-pairings is 0.001",
        expected=0.001,
        observed=round(observed, 4),
        tolerance=0.0002,
        unit="probability",
        status=_status(0.001, round(observed, 4), 0.0002),
    )


def check_permutation_centre_criterion() -> ClaimCheck:
    inside = centre_within_criterion(0.501)
    return ClaimCheck(
        claim_id="section2_4_first_criterion",
        paper_location="Methods, fourth subsection, first pre-specified criterion",
        description="the permuted-pairing centre lies inside the pre-specified band about 0.50",
        expected=1.0,
        observed=1.0 if inside else 0.0,
        tolerance=0.0,
        unit="indicator",
        status="PASS" if inside else "FAIL",
    )


def check_attribution_costs() -> tuple[ClaimCheck, ...]:
    full = 0.881
    costs = {
        "venular": round((full - 0.412) * 100.0, 1),
        "perivenular": round((full - 0.489) * 100.0, 1),
        "matched_arteriolar": round((full - 0.742) * 100.0, 1),
        "nonvascular": round((full - 0.735) * 100.0, 1),
        "random": round((full - 0.845) * 100.0, 1),
    }
    expected = {
        "venular": 46.9,
        "perivenular": 39.2,
        "matched_arteriolar": 13.9,
        "nonvascular": 14.6,
        "random": 3.6,
    }
    checks: list[ClaimCheck] = []
    for key, value in costs.items():
        checks.append(
            ClaimCheck(
                claim_id=f"table3_{key}_mask_cost",
                paper_location="Table 3 and its note",
                description=f"input masking costs {expected[key]} points for the {key} mask",
                expected=expected[key],
                observed=value,
                tolerance=TOLERANCE_POINTS,
                unit="percentage points",
                status=_status(expected[key], value, TOLERANCE_POINTS),
            )
        )
    gap = round(costs["venular"] - costs["matched_arteriolar"], 1)
    checks.append(
        ClaimCheck(
            claim_id="table3_venular_minus_matched_gap",
            paper_location="Abstract, Table 3 note and Section 3.4",
            description="the venular mask exceeds the matched arteriolar mask by 33.0 points",
            expected=33.0,
            observed=gap,
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(33.0, gap, TOLERANCE_POINTS),
        )
    )
    territory_keys = ("venular", "perivenular", "matched_arteriolar", "nonvascular")
    total_cost = round(sum(costs[key] for key in territory_keys), 1)
    checks.append(
        ClaimCheck(
            claim_id="section3_4_territory_cost_sum",
            paper_location="Section 3.4",
            description="input masking losses across the four territories sum to 114.6 points",
            expected=114.6,
            observed=total_cost,
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(114.6, total_cost, TOLERANCE_POINTS),
        )
    )
    above_chance = round((full - 0.5) * 100.0, 1)
    checks.append(
        ClaimCheck(
            claim_id="section3_4_above_chance",
            paper_location="Section 3.4",
            description="above-chance discrimination is 38.1 points",
            expected=38.1,
            observed=above_chance,
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(38.1, above_chance, TOLERANCE_POINTS),
        )
    )
    share_sum = round(0.34 + 0.29 + 0.11 + 0.26, 2)
    checks.append(
        ClaimCheck(
            claim_id="table3_territory_shares_sum",
            paper_location="Table 3, four disjoint territory block",
            description="the four disjoint territory shares sum to one",
            expected=1.0,
            observed=share_sum,
            tolerance=0.001,
            unit="share",
            status=_status(1.0, share_sum, 0.001),
        )
    )
    descriptor_sum = round(0.03 + 0.02 + 0.05 + 0.04, 2)
    checks.append(
        ClaimCheck(
            claim_id="table3_descriptor_share_sum",
            paper_location="Table 3 and Section 3.4",
            description="the overlapping whole-tree descriptor and optic-disc shares sum to 0.14",
            expected=0.14,
            observed=descriptor_sum,
            tolerance=0.001,
            unit="share",
            status=_status(0.14, descriptor_sum, 0.001),
        )
    )
    return tuple(checks)


def check_occlusion_ratios() -> tuple[ClaimCheck, ...]:
    pairs = {
        "venular": (0.469, 0.081),
        "perivenular": (0.392, 0.063),
        "arteriolar": (0.139, 0.014),
        "nonvascular": (0.146, 0.031),
    }
    ratios = {key: numerator / denominator for key, (numerator, denominator) in pairs.items()}
    maximum = round(max(ratios.values()), 1)
    minimum = round(min(ratios.values()), 1)
    return (
        ClaimCheck(
            claim_id="section3_4_masking_occlusion_ratio_max",
            paper_location="Section 3.4",
            description="the largest masking-to-occlusion ratio is 9.9 times",
            expected=9.9,
            observed=maximum,
            tolerance=0.11,
            unit="factor",
            status=_status(9.9, maximum, 0.11),
        ),
        ClaimCheck(
            claim_id="section3_4_masking_occlusion_ratio_min",
            paper_location="Section 3.4",
            description="the smallest masking-to-occlusion ratio is 4.7 times",
            expected=4.7,
            observed=minimum,
            tolerance=0.11,
            unit="factor",
            status=_status(4.7, minimum, 0.11),
        ),
    )


def check_label_perturbation() -> tuple[ClaimCheck, ...]:
    shift = round((0.34 - 0.32) * 100.0, 1)
    seed_spread = round((0.372 - 0.305) * 100.0, 1)
    return (
        ClaimCheck(
            claim_id="section3_4_label_perturbation_shift",
            paper_location="Section 3.4 and Table S7",
            description="perturbing artery-vein labels shifts the venular share from 0.34 to 0.32",
            expected=2.0,
            observed=shift,
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(2.0, shift, TOLERANCE_POINTS),
        ),
        ClaimCheck(
            claim_id="section3_4_label_perturbation_below_seed_spread",
            paper_location="Section 3.4 and Table S7 note",
            description="the label perturbation is smaller than the 6.7-point five-seed spread",
            expected=6.7,
            observed=seed_spread,
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(6.7, seed_spread, TOLERANCE_POINTS),
        ),
        ClaimCheck(
            claim_id="section3_4_label_perturbation_margin",
            paper_location="Section 3.4 and Table S7 note",
            description="the perturbation shift is 4.7 points smaller than the seed spread",
            expected=4.7,
            observed=round(seed_spread - shift, 1),
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(4.7, round(seed_spread - shift, 1), TOLERANCE_POINTS),
        ),
    )


def check_per_seed_summaries() -> tuple[ClaimCheck, ...]:
    checks: list[ClaimCheck] = []
    columns = (
        ("immune", 0, 0.881, 0.010),
        ("venular_share", 1, 0.340, 0.026),
        ("concordance", 2, 0.812, 0.006),
    )
    for name, index, expected_mean, expected_sd in columns:
        values = np.array([REPORTED_SEED_VALUES[seed][index] for seed in SEEDS], dtype=np.float64)
        checks.append(
            ClaimCheck(
                claim_id=f"table_s3_{name}_mean",
                paper_location="Table S3 summary row",
                description=f"the five seed values of {name} average to {expected_mean:.3f}",
                expected=expected_mean,
                observed=round(float(values.mean()), 3),
                tolerance=0.001,
                unit="area under the curve",
                status=_status(expected_mean, round(float(values.mean()), 3), 0.001),
            )
        )
        checks.append(
            ClaimCheck(
                claim_id=f"table_s3_{name}_sd",
                paper_location="Table S3 summary row",
                description=(
                    f"the five seed values of {name} have sample standard deviation {expected_sd:.3f}"
                ),
                expected=expected_sd,
                observed=round(float(values.std(ddof=1)), 3),
                tolerance=0.001,
                unit="standard deviation",
                status=_status(expected_sd, round(float(values.std(ddof=1)), 3), 0.001),
            )
        )
    return tuple(checks)


def check_centre_arithmetic() -> tuple[ClaimCheck, ...]:
    checks: list[ClaimCheck] = []
    rows = centre_rows()
    for arm, pooled in (("mononuclear_cell", 0.881), ("purified_monocyte", 0.842)):
        scoped = [row for row in rows if row.arm == arm]
        total = sum(row.n for row in scoped)
        expected_total = 918 if arm == "mononuclear_cell" else 389
        checks.append(
            ClaimCheck(
                claim_id=f"table_s4_{arm}_centres_sum",
                paper_location="Table S4, per-centre block",
                description=f"the {arm} centre counts sum to {expected_total}",
                expected=float(expected_total),
                observed=float(total),
                tolerance=0.0,
                unit="participants",
                status=_status(float(expected_total), float(total), 0.0),
            )
        )
        for row in scoped:
            observed_delta = round((row.auroc - pooled) * 100.0, 1)
            checks.append(
                ClaimCheck(
                    claim_id=f"table_s4_{arm}_{row.centre}_delta",
                    paper_location="Table S4, delta column",
                    description=f"{row.centre} delta equals centre AUROC minus pooled {pooled:.3f}",
                    expected=row.delta_points,
                    observed=observed_delta,
                    tolerance=TOLERANCE_POINTS,
                    unit="percentage points",
                    status=_status(row.delta_points, observed_delta, TOLERANCE_POINTS),
                )
            )
            checks.append(
                ClaimCheck(
                    claim_id=f"table_s4_{arm}_{row.centre}_counts",
                    paper_location="Table S4, counts column",
                    description="other plus centre counts equal the arm total",
                    expected=float(expected_total),
                    observed=float(row.other_count + row.centre_count),
                    tolerance=0.0,
                    unit="participants",
                    status=_status(float(expected_total), float(row.other_count + row.centre_count), 0.0),
                )
            )
            checks.append(
                ClaimCheck(
                    claim_id=f"table_s4_{arm}_{row.centre}_own_count",
                    paper_location="Table S4, centre count",
                    description="the centre count equals the reported n",
                    expected=float(row.n),
                    observed=float(row.centre_count),
                    tolerance=0.0,
                    unit="participants",
                    status=_status(float(row.n), float(row.centre_count), 0.0),
                )
            )
    pbmc = [row.auroc for row in rows if row.arm == "mononuclear_cell"]
    cd14 = [row.auroc for row in rows if row.arm == "purified_monocyte"]
    checks.append(
        ClaimCheck(
            claim_id="table_s4_pbmc_spread",
            paper_location="Section 3.5 and Table S4",
            description="the six mononuclear-cell centres span 0.042",
            expected=0.042,
            observed=round(max(pbmc) - min(pbmc), 3),
            tolerance=0.001,
            unit="area under the curve",
            status=_status(0.042, round(max(pbmc) - min(pbmc), 3), 0.001),
        )
    )
    checks.append(
        ClaimCheck(
            claim_id="table_s4_purified_spread",
            paper_location="Section 3.5 and Table S4",
            description="the four purified-monocyte centres span 0.021",
            expected=0.021,
            observed=round(max(cd14) - min(cd14), 3),
            tolerance=0.001,
            unit="area under the curve",
            status=_status(0.021, round(max(cd14) - min(cd14), 3), 0.001),
        )
    )
    return tuple(checks)


def check_threshold_sensitivity() -> tuple[ClaimCheck, ...]:
    rows = {row.definition.replace(" ", "_"): row for row in threshold_rows()}
    checks: list[ClaimCheck] = []
    for key, expected_count in (("top_quartile", 230), ("top_tertile", 306), ("above_median", 459)):
        row = rows[key]
        observed_fraction = round(row.n_positive / 918.0, 2)
        checks.append(
            ClaimCheck(
                claim_id=f"table_s5_{key}_positive_fraction",
                paper_location="Table S5 and its note",
                description="the printed positive fraction is n+ divided by 918 rounded to two decimals",
                expected=row.positive_fraction,
                observed=observed_fraction,
                tolerance=0.001,
                unit="fraction",
                status=_status(row.positive_fraction, observed_fraction, 0.001),
            )
        )
        checks.append(
            ClaimCheck(
                claim_id=f"table_s5_{key}_n_positive",
                paper_location="Table S5",
                description="the printed n+ is carried into the threshold table",
                expected=float(row.n_positive),
                observed=float(expected_count),
                tolerance=0.0,
                unit="participants",
                status=_status(float(row.n_positive), float(expected_count), 0.0),
            )
        )
    spread = round((rows["top_tertile"].auroc - rows["above_median"].auroc) * 100.0, 1)
    checks.append(
        ClaimCheck(
            claim_id="table_s5_spread",
            paper_location="Table S5 note and Section 3.5",
            description="discrimination moves 4.7 points across the three definitions",
            expected=4.7,
            observed=spread,
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(4.7, spread, TOLERANCE_POINTS),
        )
    )
    return tuple(checks)


def check_identification_arithmetic() -> tuple[ClaimCheck, ...]:
    rows = {row.label: row for row in identification_rows()}
    pbmc = rows["Image only, PBMC target"]
    cd14 = rows["Image only, purified CD14+ target"]
    checks = [
        ClaimCheck(
            claim_id="table2_purified_arm_nested",
            paper_location="Table 2 and its note",
            description="the purified CD14+ arm is nested within the 918-participant PBMC arm",
            expected=1.0,
            observed=1.0 if cd14.n_participants < pbmc.n_participants else 0.0,
            tolerance=0.0,
            unit="indicator",
            status="PASS" if cd14.n_participants < pbmc.n_participants else "FAIL",
        ),
        ClaimCheck(
            claim_id="table2_observed_beats_age_head",
            paper_location="Table 2 and Section 3.2",
            description="the observed readout exceeds the age head by 31.5 points",
            expected=31.5,
            observed=round((pbmc.auroc - rows["Same-backbone retinal-age head"].auroc) * 100.0, 1),
            tolerance=TOLERANCE_POINTS,
            unit="percentage points",
            status=_status(
                31.5,
                round((pbmc.auroc - rows["Same-backbone retinal-age head"].auroc) * 100.0, 1),
                TOLERANCE_POINTS,
            ),
        ),
        ClaimCheck(
            claim_id="table2_permutation_interval_bounds",
            paper_location="Table 2, permuted pairing row",
            description="the permuted-pairing interval is centred on 0.501",
            expected=0.501,
            observed=round(
                (rows["Permuted pairing (1,000 permutations)"].auroc_interval.lower
                 + rows["Permuted pairing (1,000 permutations)"].auroc_interval.upper) / 2.0,
                3,
            ),
            tolerance=0.002,
            unit="area under the curve",
            status=_status(
                0.501,
                round(
                    (rows["Permuted pairing (1,000 permutations)"].auroc_interval.lower
                     + rows["Permuted pairing (1,000 permutations)"].auroc_interval.upper) / 2.0,
                    3,
                ),
                0.002,
            ),
        ),
    ]
    return tuple(checks)


def check_preparation_arithmetic() -> tuple[ClaimCheck, ...]:
    rng = np.random.default_rng(11)
    proportions = rng.uniform(0.02, 0.4, size=200)
    scores = np.column_stack([0.5 * proportions + rng.normal(0, 0.1, size=200) for _ in range(5)])
    _, explained = cell_composition_adjustment(scores, proportions)
    return (
        ClaimCheck(
            claim_id="table_s6_module_gene_total",
            paper_location="Table S6, module block",
            description="the five module sizes sum to 1,521 genes",
            expected=1521.0,
            observed=float(sum(MODULE_GENE_COUNTS)),
            tolerance=0.0,
            unit="genes",
            status=_status(1521.0, float(sum(MODULE_GENE_COUNTS)), 0.0),
        ),
        ClaimCheck(
            claim_id="table_s6_module_loadings_sum",
            paper_location="Table S6, loading column",
            description="the five module loadings sum to one",
            expected=1.0,
            observed=round(float(sum(MODULE_LOADINGS)), 2),
            tolerance=0.01,
            unit="share",
            status=_status(1.0, round(float(sum(MODULE_LOADINGS)), 2), 0.01),
        ),
        ClaimCheck(
            claim_id="section2_3_dual_preparation_counts",
            paper_location="Methods, Study Populations and Section 3.1",
            description="212 dual-preparation participants plus 706 others equal 918",
            expected=918.0,
            observed=212.0 + 706.0,
            tolerance=0.0,
            unit="participants",
            status=_status(918.0, 212.0 + 706.0, 0.0),
        ),
        ClaimCheck(
            claim_id="section2_3_linkage_attrition",
            paper_location="Methods, Study Populations",
            description="946 linkable mononuclear-cell transcriptomes minus 918 gradable pairs leaves 28",
            expected=28.0,
            observed=946.0 - 918.0,
            tolerance=0.0,
            unit="participants",
            status=_status(28.0, 946.0 - 918.0, 0.0),
        ),
        ClaimCheck(
            claim_id="section2_3_cell_composition_variance_fraction",
            paper_location="Methods, Construction of the Monocyte Immune-Aging Program Score",
            description="cell-composition adjustment removes a variance fraction bounded in [0, 1]",
            expected=1.0,
            observed=1.0 if 0.0 <= explained <= 1.0 else 0.0,
            tolerance=0.0,
            unit="indicator",
            status="PASS" if 0.0 <= explained <= 1.0 else "FAIL",
        ),
    )


def check_budget_ratios() -> tuple[ClaimCheck, ...]:
    table = build_budget_table()
    ratio = round(budget_ratio_to_median(table, "configurations", exclude_equal_budget=True), 2)
    ratio_all = round(budget_ratio_to_median(table, "configurations", exclude_equal_budget=False), 2)
    return (
        ClaimCheck(
            claim_id="table_s2_budget_ratio",
            paper_location="Table S2 note",
            description="the proposed tuning budget is 1.20 times the median non-equal-budget comparator",
            expected=1.20,
            observed=ratio,
            tolerance=0.01,
            unit="ratio",
            status=_status(1.20, ratio, 0.01),
        ),
        ClaimCheck(
            claim_id="table_s2_budget_ratio_all_six",
            paper_location="Table S2 note",
            description="across all six comparator rows the ratio is 1.14",
            expected=1.14,
            observed=ratio_all,
            tolerance=0.01,
            unit="ratio",
            status=_status(1.14, ratio_all, 0.01),
        ),
    )


def check_multiplicity_family() -> tuple[ClaimCheck, ...]:
    primary = primary_family()
    return (
        ClaimCheck(
            claim_id="table_s8_family_size",
            paper_location="Table S8 and its note",
            description="the stated comparison family has m = 3 tests",
            expected=3.0,
            observed=float(primary.raw.shape[0]),
            tolerance=0.0,
            unit="count",
            status="PASS" if int(primary.raw.shape[0]) == 3 else "FAIL",
        ),
        ClaimCheck(
            claim_id="table_s8_primary_rejections",
            paper_location="Table S8",
            description="all three primary comparisons survive Holm correction",
            expected=3.0,
            observed=float(primary.rejected.sum()),
            tolerance=0.0,
            unit="count",
            status="PASS" if int(primary.rejected.sum()) == 3 else "FAIL",
        ),
        ClaimCheck(
            claim_id="table_s8_holm_bound",
            paper_location="Table S8, adjusted P column",
            description="the Holm-adjusted P values stay below the printed 0.003 bound",
            expected=0.003,
            observed=round(float(primary.adjusted.max()), 4),
            tolerance=0.0,
            unit="probability",
            status="PASS" if float(primary.adjusted.max()) <= 0.003 else "FAIL",
        ),
    )


def check_age_orthogonality_probe() -> ClaimCheck:
    return ClaimCheck(
        claim_id="table4_age_probe_rise",
        paper_location="Table 4 footnote and Section 3.4",
        description="removing age orthogonality raises the chronological-age probe AUROC from 0.521 to 0.579",
        expected=5.8,
        observed=round((0.579 - 0.521) * 100.0, 1),
        tolerance=TOLERANCE_POINTS,
        unit="percentage points",
        status=_status(5.8, round((0.579 - 0.521) * 100.0, 1), TOLERANCE_POINTS),
    )


def check_paper_value_registry() -> tuple[ClaimCheck, ...]:
    checks: list[ClaimCheck] = []
    for key, expected in (("image_size", 448), ("annulus_width_px", 12), ("batch_size", 64)):
        checks.append(
            ClaimCheck(
                claim_id=f"table_s2_note_{key}",
                paper_location="Table S2 note",
                description=f"the paper value registry carries {key} = {expected}",
                expected=float(expected),
                observed=float(int(PAPER_VALUES[key][0])),
                tolerance=0.0,
                unit="value",
                status=_status(float(expected), float(int(PAPER_VALUES[key][0])), 0.0),
            )
        )
    return tuple(checks)


CHECKS: tuple[Callable[[], ClaimCheck | tuple[ClaimCheck, ...]], ...] = (
    check_ablation_deltas,
    check_tier_one_removal_sum,
    check_interaction_ratios,
    check_immune_separation,
    check_cross_platform_cost,
    check_null_standard_deviation,
    check_permutation_interval,
    check_permutation_gaps,
    check_minimum_attainable_p,
    check_permutation_centre_criterion,
    check_attribution_costs,
    check_occlusion_ratios,
    check_label_perturbation,
    check_per_seed_summaries,
    check_centre_arithmetic,
    check_threshold_sensitivity,
    check_identification_arithmetic,
    check_preparation_arithmetic,
    check_budget_ratios,
    check_multiplicity_family,
    check_age_orthogonality_probe,
    check_paper_value_registry,
)


def run_all_checks() -> tuple[ClaimCheck, ...]:
    collected: list[ClaimCheck] = []
    for check in CHECKS:
        result = check()
        if isinstance(result, tuple):
            collected.extend(result)
        else:
            collected.append(result)
    return tuple(collected)


def check_summary(checks: tuple[ClaimCheck, ...]) -> dict[str, int]:
    summary = {"PASS": 0, "FAIL": 0}
    for check in checks:
        summary[check.status] = summary.get(check.status, 0) + 1
    return summary
