from __future__ import annotations

from collections.abc import Callable

from vascuimmune_bionet.models.encoder import (
    AblationSpec,
    EncoderConfig,
    VascuImmuneBioNet,
    equal_budget_graph_attention,
    full_model,
    joint_removal,
    late_concatenation_fusion,
    plain_trunk,
    random_initialized_encoder,
    scalar_target_instead_of_program_vector,
    shuffled_label_control,
    trunk_swap_spec,
    without_age_orthogonality,
    without_alignment_head,
    without_continued_self_supervision,
    without_reliability_weighting,
    without_territory_resolved_geometry,
    without_texture_branch,
)

TIER0_ROWS: tuple[str, ...] = (
    "Random-initialized encoder",
    "Shuffled-label control",
)

TIER1_ROWS: tuple[str, ...] = (
    "No cross-compartment alignment head",
    "Scalar target instead of five-module vector",
    "No territory-resolved geometry branch",
    "No perivenular texture branch",
    "Without continued fundus self-supervision",
    "Late concatenation instead of gated fusion",
    "Without reliability weighting",
    "Without age-orthogonality constraint",
)

TIER2_ROWS: tuple[str, ...] = (
    "Equal-budget graph-attention fusion",
    "Retina-specialist trunk swap (identical branches)",
    "Plain trunk (no branches, no alignment head)",
)

FULL_ROW = "Full VascuImmune-BioNet (reference)"

JOINT_ROWS: tuple[str, ...] = (
    "Alignment head and geometry branch removed",
    "Texture branch and continued self-supervision removed",
    "Fusion gating and reliability weighting removed",
)

ENCODER_VARIANTS: dict[str, Callable[[], AblationSpec]] = {
    FULL_ROW: full_model,
    "Random-initialized encoder": random_initialized_encoder,
    "Shuffled-label control": shuffled_label_control,
    "No cross-compartment alignment head": without_alignment_head,
    "Scalar target instead of five-module vector": scalar_target_instead_of_program_vector,
    "No territory-resolved geometry branch": without_territory_resolved_geometry,
    "No perivenular texture branch": without_texture_branch,
    "Without continued fundus self-supervision": without_continued_self_supervision,
    "Late concatenation instead of gated fusion": late_concatenation_fusion,
    "Without reliability weighting": without_reliability_weighting,
    "Without age-orthogonality constraint": without_age_orthogonality,
    "Equal-budget graph-attention fusion": equal_budget_graph_attention,
    "Retina-specialist trunk swap (identical branches)": trunk_swap_spec,
    "Plain trunk (no branches, no alignment head)": plain_trunk,
}

JOINT_VARIANTS: dict[str, AblationSpec] = {
    "Alignment head and geometry branch removed": joint_removal(
        (without_alignment_head(), without_territory_resolved_geometry())
    ),
    "Texture branch and continued self-supervision removed": joint_removal(
        (without_texture_branch(), without_continued_self_supervision())
    ),
    "Fusion gating and reliability weighting removed": joint_removal(
        (late_concatenation_fusion(), without_reliability_weighting())
    ),
}

REPORTED_IMMUNE_AUROC: dict[str, float] = {
    "Random-initialized encoder": 0.509,
    "Shuffled-label control": 0.497,
    "No cross-compartment alignment head": 0.724,
    "Scalar target instead of five-module vector": 0.801,
    "No territory-resolved geometry branch": 0.836,
    "No perivenular texture branch": 0.845,
    "Without continued fundus self-supervision": 0.858,
    "Late concatenation instead of gated fusion": 0.861,
    "Without reliability weighting": 0.868,
    "Without age-orthogonality constraint": 0.874,
    "Equal-budget graph-attention fusion": 0.833,
    "Retina-specialist trunk swap (identical branches)": 0.869,
    "Plain trunk (no branches, no alignment head)": 0.741,
    FULL_ROW: 0.881,
    "Alignment head and geometry branch removed": 0.709,
    "Texture branch and continued self-supervision removed": 0.828,
    "Fusion gating and reliability weighting removed": 0.856,
}

REPORTED_IMMUNE_SD: dict[str, float] = {
    "Random-initialized encoder": 0.021,
    "Shuffled-label control": 0.018,
    "No cross-compartment alignment head": 0.014,
    "Scalar target instead of five-module vector": 0.012,
    "No territory-resolved geometry branch": 0.013,
    "No perivenular texture branch": 0.015,
    "Without continued fundus self-supervision": 0.011,
    "Late concatenation instead of gated fusion": 0.010,
    "Without reliability weighting": 0.012,
    "Without age-orthogonality constraint": 0.016,
    "Equal-budget graph-attention fusion": 0.012,
    "Retina-specialist trunk swap (identical branches)": 0.013,
    "Plain trunk (no branches, no alignment head)": 0.015,
    FULL_ROW: 0.010,
    "Alignment head and geometry branch removed": 0.019,
    "Texture branch and continued self-supervision removed": 0.014,
    "Fusion gating and reliability weighting removed": 0.011,
}

REPORTED_IMMUNE_DELTA: dict[str, float] = {
    "Random-initialized encoder": -37.2,
    "Shuffled-label control": -38.4,
    "No cross-compartment alignment head": -15.7,
    "Scalar target instead of five-module vector": -8.0,
    "No territory-resolved geometry branch": -4.5,
    "No perivenular texture branch": -3.6,
    "Without continued fundus self-supervision": -2.3,
    "Late concatenation instead of gated fusion": -2.0,
    "Without reliability weighting": -1.3,
    "Without age-orthogonality constraint": -0.7,
    "Equal-budget graph-attention fusion": -4.8,
    "Retina-specialist trunk swap (identical branches)": -1.2,
    "Plain trunk (no branches, no alignment head)": -14.0,
    "Alignment head and geometry branch removed": -17.2,
    "Texture branch and continued self-supervision removed": -5.3,
    "Fusion gating and reliability weighting removed": -2.5,
}

REPORTED_INTERACTION: dict[str, tuple[float, float, float, float]] = {
    "Alignment head and geometry branch removed": (-17.2, -15.7, -4.5, 0.85),
    "Texture branch and continued self-supervision removed": (-5.3, -3.6, -2.3, 0.90),
    "Fusion gating and reliability weighting removed": (-2.5, -2.0, -1.3, 0.76),
}

REPORTED_SEED_VALUES: dict[int, tuple[float, float, float]] = {
    7: (0.869, 0.305, 0.804),
    19: (0.890, 0.372, 0.818),
    43: (0.885, 0.338, 0.812),
    128: (0.872, 0.358, 0.808),
    512: (0.889, 0.327, 0.818),
}


def reported_delta(row: str) -> float:
    return REPORTED_IMMUNE_DELTA[row]


def reported_interaction(row: str) -> tuple[float, float, float, float]:
    return REPORTED_INTERACTION[row]


def ablation_spec(row: str) -> AblationSpec:
    if row in ENCODER_VARIANTS:
        return ENCODER_VARIANTS[row]()
    if row in JOINT_VARIANTS:
        return JOINT_VARIANTS[row]
    raise KeyError(row)


def build_encoder(config: EncoderConfig) -> VascuImmuneBioNet:
    return VascuImmuneBioNet(config)


def all_ablation_rows() -> tuple[str, ...]:
    return TIER0_ROWS + TIER1_ROWS + TIER2_ROWS + JOINT_ROWS + (FULL_ROW,)


def reported_auroc(row: str) -> float:
    return REPORTED_IMMUNE_AUROC[row]


def reported_standard_deviation(row: str) -> float:
    return REPORTED_IMMUNE_SD[row]
