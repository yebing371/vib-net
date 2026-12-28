from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

PAPER_VALUES: dict[str, tuple[Any, str]] = {
    "seeds": ((7, 19, 43, 128, 512), "Methods, Training protocol and Table S2 note"),
    "epochs_proposed": (40, "Table S2, VascuImmune-BioNet row"),
    "epochs_linear_probe": (30, "Table S2, foundation model linear probe row"),
    "epochs_compute_light": (30, "Table S2, compute-light foundation model row"),
    "optimizer": ("AdamW", "Table S2, optimizer column"),
    "schedule_proposed": ("cosine", "Table S2, schedule column"),
    "schedule_linear_probe": ("constant", "Table S2, schedule column"),
    "tuning_configurations_proposed": (24, "Table S2, VascuImmune-BioNet row"),
    "tuning_configuration_bounds": ((18, 24), "Methods and Table S2"),
    "folds_image_program": (6, "Table S1, MESA fifth examination row"),
    "folds_purified_arm": (4, "Table S1, purified-monocyte arm row"),
    "folds_second_platform": (4, "Table S1, GSE56045 row"),
    "module_gene_counts": ((412, 368, 291, 247, 203), "Table S6, module block"),
    "module_loadings": ((0.31, 0.28, 0.19, 0.14, 0.08), "Table S6, loading column"),
    "permutation_resamples": (1000, "Methods, Pre-Specified Evaluation Criteria and Section 3.3"),
    "calibration_bins": (9, "Methods, calibration analysis"),
    "criterion_permutation_centre_band": ((0.48, 0.52), "Methods, first pre-specified criterion"),
    "criterion_cross_platform_minimum": (0.66, "Methods, second pre-specified criterion"),
    "minimum_effect_size_points": (1.0, "Methods, third pre-specified criterion and Table 4 footnote"),
    "image_size": (448, "Table S2 note"),
    "annulus_width_px": (12, "Table S2 note"),
    "batch_size": (64, "Table S2 note"),
    "learning_rate": (1e-4, "Table S2 note"),
    "weight_decay": (0.05, "Table S2 note"),
    "gradient_clip_norm": (1.0, "Table S2 note"),
    "precision": ("bf16", "Table S2 note"),
    "gpu_hours_proposed": (38.0, "Table S2, GPU-h per run column"),
    "inference_latency_ms": (41.0, "Section 2.1 and Discussion"),
}

ENGINEERING_DEFAULTS: dict[str, tuple[Any, str]] = {
    "patch_size": (
        16,
        "patch grid is not reported; a 16-pixel patch over 448 pixels gives a 28x28 token grid",
    ),
    "embed_dim": (384, "trunk width is not reported"),
    "depth": (8, "trunk depth is not reported"),
    "num_heads": (6, "attention head count is not reported"),
    "gradient_accumulation": (1, "the paper reports an effective batch only through GPU-hours"),
    "warmup_epochs": (0, "no warmup is reported; the cosine schedule is applied from the first epoch"),
    "minimum_learning_rate": (0.0, "no floor is reported for the cosine schedule"),
    "temperature": (0.07, "the alignment temperature tau appears only as a symbol"),
    "age_penalty_weight": (0.05, "the penalty weight lambda_age appears only as a symbol"),
    "world_size": (
        8,
        "the accelerator count is not reported; inference latency is quoted for a single accelerator",
    ),
    "module_coverage_minimum": (
        0.90,
        "the coverage threshold behind unusable libraries is not reported",
    ),
    "artery_vein_decision_threshold": (0.5, "the labelling decision rule is not reported"),
    "segmentation_sensitivity": (1.35, "the vessel-segmentation threshold is not reported"),
    "l2_penalty_logistic": (
        1e-2,
        "regularization strength is not reported for penalized-likelihood comparators",
    ),
    "self_supervision_output_dim": (4096, "the self-distillation projection width is not reported"),
    "teacher_momentum": (0.996, "the teacher update momentum is not reported"),
}

VARIANTS: tuple[str, ...] = (
    "main",
    "ablation_component_necessity",
    "ablation_capacity_and_architecture",
    "supplementary_cross_platform",
    "supplementary_threshold_sensitivity",
    "supplementary_attribution",
    "supplementary_compute_light",
)


@dataclass(frozen=True)
class ModelSettings:
    image_size: int = 448
    patch_size: int = 16
    embed_dim: int = 384
    depth: int = 8
    num_heads: int = 6
    texture_dim: int = 256
    graph_dim: int = 192
    fusion_dim: int = 384
    program_dim: int = 5
    temperature: float = 0.07
    age_penalty_weight: float = 0.05
    self_supervision_output_dim: int = 4096
    program_vector_target: bool = True


@dataclass(frozen=True)
class DataSettings:
    annulus_width_px: int = 12
    segmentation_sensitivity: float = 1.35
    module_coverage_minimum: float = 0.90
    arteries_veins_decision_threshold: float = 0.5


@dataclass(frozen=True)
class TrainSettings:
    batch_size: int = 64
    gradient_accumulation: int = 1
    world_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 0
    minimum_learning_rate: float = 0.0
    gradient_clip_norm: float = 1.0
    epochs: int = 40
    precision: str = "bf16"
    schedule: str = "cosine"
    teacher_momentum: float = 0.996
    global_crops: int = 2
    local_crops: int = 4


@dataclass(frozen=True)
class ExperimentSettings:
    name: str = "main"
    seeds: tuple[int, ...] = (7, 19, 43, 128, 512)
    configuration_budget: int = 24
    bootstrap_resamples: int = 1000
    permutation_resamples: int = 1000
    calibration_bins: int = 9
    minimum_effect_size_points: float = 1.0
    model: ModelSettings = field(default_factory=ModelSettings)
    data: DataSettings = field(default_factory=DataSettings)
    train: TrainSettings = field(default_factory=TrainSettings)


def config_root() -> Path:
    return Path(__file__).resolve().parents[3] / "configs"


def load_yaml(path: Path) -> DictConfig:
    if not path.is_file():
        raise FileNotFoundError(path)
    loaded = OmegaConf.load(path)
    if not isinstance(loaded, DictConfig):
        raise TypeError(f"{path} must resolve to a mapping")
    return loaded


def load_experiment(name: str, root: Path | None = None) -> DictConfig:
    base = load_yaml((root or config_root()) / "model" / "default.yaml")
    data = load_yaml((root or config_root()) / "data" / "default.yaml")
    train = load_yaml((root or config_root()) / "train" / "default.yaml")
    experiment = load_yaml((root or config_root()) / "experiment" / f"{name}.yaml")
    merged = OmegaConf.merge(base, data, train, experiment)
    if isinstance(merged, ListConfig):
        raise TypeError(f"{name} must resolve to a mapping")
    return merged


def engineering_default_report(keys: tuple[str, ...] | None = None) -> Mapping[str, Mapping[str, Any]]:
    selected = keys if keys is not None else tuple(ENGINEERING_DEFAULTS)
    return {
        key: {"value": ENGINEERING_DEFAULTS[key][0], "reason": ENGINEERING_DEFAULTS[key][1]}
        for key in selected
    }


def paper_value_report() -> Mapping[str, Mapping[str, Any]]:
    return {key: {"value": PAPER_VALUES[key][0], "location": PAPER_VALUES[key][1]} for key in PAPER_VALUES}


def flatten_config(config: DictConfig, prefix: str = "") -> dict[str, Any]:
    flat = OmegaConf.to_container(config, resolve=True)
    if not isinstance(flat, dict):
        raise TypeError("the configuration must resolve to a mapping")
    output: dict[str, Any] = {}
    stack: list[tuple[str, Any]] = [(prefix, flat)]
    while stack:
        path, value = stack.pop()
        if isinstance(value, dict):
            for key, item in value.items():
                stack.append((f"{path}.{key}" if path else str(key), item))
        else:
            output[path] = value
    return output


def settings_from_config(config: DictConfig) -> ExperimentSettings:
    model = ModelSettings(
        **{key: config["model"][key] for key in ModelSettings.__dataclass_fields__ if key in config["model"]}
    )
    data = DataSettings(
        **{key: config["data"][key] for key in DataSettings.__dataclass_fields__ if key in config["data"]}
    )
    train = TrainSettings(
        **{key: config["train"][key] for key in TrainSettings.__dataclass_fields__ if key in config["train"]}
    )
    experiment_keys = {
        key: config[key]
        for key in ExperimentSettings.__dataclass_fields__
        if key in config and key not in {"model", "data", "train"}
    }
    if "seeds" in experiment_keys:
        experiment_keys["seeds"] = tuple(int(value) for value in experiment_keys["seeds"])
    return ExperimentSettings(model=model, data=data, train=train, **experiment_keys)
