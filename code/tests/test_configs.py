from __future__ import annotations

from vascuimmune_bionet.training.builders import to_encoder_config
from vascuimmune_bionet.utils.config import (
    VARIANTS,
    config_root,
    load_experiment,
    settings_from_config,
)


def test_every_experiment_variant_loads() -> None:
    for variant in VARIANTS:
        config = load_experiment(variant, config_root())
        assert config["name"] == variant


def test_main_config_matches_the_paper_defaults() -> None:
    config = load_experiment("main", config_root())
    assert config["train"]["epochs"] == 40
    assert config["train"]["schedule"] == "cosine"
    assert config["train"]["optimizer"] == "AdamW"
    assert config["seeds"] == [7, 19, 43, 128, 512]


def test_settings_from_config_round_trips() -> None:
    config = load_experiment("main", config_root())
    settings = settings_from_config(config)
    assert settings.train.epochs == 40
    assert settings.seeds == (7, 19, 43, 128, 512)
    encoder_config = to_encoder_config(settings)
    assert encoder_config.trunk.image_size == 448
    assert encoder_config.program_dim == 5


def test_ablation_configs_list_the_reported_rows() -> None:
    config = load_experiment("ablation_component_necessity", config_root())
    rows = config["ablation_rows"]
    assert "No cross-compartment alignment head" in rows
    assert len(rows) == 8
