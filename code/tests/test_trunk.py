from __future__ import annotations

import torch

from vascuimmune_bionet.models.trunk import (
    TrunkConfig,
    VisionTransformerTrunk,
    parameter_count,
    trunk_capacity_report,
)


def test_trunk_returns_tokens_and_class_token() -> None:
    config = TrunkConfig(image_size=64, patch_size=16, embed_dim=32, depth=2, num_heads=4)
    trunk = VisionTransformerTrunk(config)
    images = torch.randn(2, 3, 64, 64)
    tokens, cls_token = trunk(images)
    assert tokens.shape == (2, 16, 32)
    assert cls_token.shape == (2, 32)


def test_trunk_grid_matches_the_patch_layout() -> None:
    config = TrunkConfig(image_size=64, patch_size=16)
    trunk = VisionTransformerTrunk(config)
    assert trunk.grid == (4, 4)


def test_trunk_is_deterministic_under_a_fixed_seed() -> None:
    torch.manual_seed(7)
    first = VisionTransformerTrunk(
        TrunkConfig(image_size=32, patch_size=16, embed_dim=16, depth=1, num_heads=2)
    )
    torch.manual_seed(7)
    second = VisionTransformerTrunk(
        TrunkConfig(image_size=32, patch_size=16, embed_dim=16, depth=1, num_heads=2)
    )
    images = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        _, first_cls = first(images)
        _, second_cls = second(images)
    assert torch.equal(first_cls, second_cls)


def test_trunk_capacity_report_is_positive() -> None:
    trunk = VisionTransformerTrunk(
        TrunkConfig(image_size=32, patch_size=16, embed_dim=16, depth=1, num_heads=2)
    )
    report = trunk_capacity_report(trunk)
    assert report["trainable_parameters"] > 0
    assert report["token_count"] == 4


def test_parameter_count_counts_trainable_parameters() -> None:
    trunk = VisionTransformerTrunk(
        TrunkConfig(image_size=32, patch_size=16, embed_dim=16, depth=1, num_heads=2)
    )
    assert parameter_count(trunk) == sum(p.numel() for p in trunk.parameters() if p.requires_grad)
