from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from vascuimmune_bionet.models.trunk import TrunkConfig, VisionTransformerTrunk
from vascuimmune_bionet.training.checkpoint import (
    build_metadata,
    load_checkpoint,
    restore_into,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from vascuimmune_bionet.training.seed import set_seed


def _trunk() -> VisionTransformerTrunk:
    return VisionTransformerTrunk(
        TrunkConfig(image_size=32, patch_size=16, embed_dim=16, depth=1, num_heads=2)
    )


def test_checkpoint_round_trip_restores_the_weights() -> None:
    set_seed(7)
    trunk = _trunk()
    reference = {name: value.detach().clone() for name, value in trunk.state_dict().items()}
    metadata = build_metadata(7, "alignment", 0, "baltimore", {"lr": 1e-4}, epoch=1, step=2, module=trunk)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "epoch_001.pt"
        save_checkpoint(path, trunk, metadata, seed=7)
        assert path.is_file()
        assert verify_checkpoint_integrity(path)
        trunk.zero_grad()
        for value in trunk.parameters():
            value.data.fill_(0.0)
        restored = restore_into(load_checkpoint(path), trunk)
        assert restored.seed == 7
        assert restored.stage == "alignment"
        for name, value in trunk.state_dict().items():
            assert torch.allclose(value, reference[name])


def test_checkpoint_is_atomic_and_does_not_leave_temporary_files() -> None:
    trunk = _trunk()
    metadata = build_metadata(7, "alignment", 0, "baltimore", {}, epoch=0, step=0, module=trunk)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "epoch_000.pt"
        save_checkpoint(path, trunk, metadata, seed=7)
        assert [p.name for p in Path(directory).iterdir()] == ["epoch_000.pt"]


def test_checkpoint_content_hash_detects_tampering() -> None:
    trunk = _trunk()
    metadata = build_metadata(7, "alignment", 0, "baltimore", {}, epoch=0, step=0, module=trunk)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "epoch_000.pt"
        save_checkpoint(path, trunk, metadata, seed=7)
        payload = load_checkpoint(path)
        payload["model_state"][next(iter(payload["model_state"]))].add_(1.0)
        torch.save(payload, path)
        assert not verify_checkpoint_integrity(path)


def test_checkpoint_restores_the_seed_state() -> None:
    trunk = _trunk()
    metadata = build_metadata(7, "alignment", 0, "baltimore", {}, epoch=0, step=0, module=trunk)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "epoch_000.pt"
        save_checkpoint(path, trunk, metadata, seed=7)
        state_at_save = torch.get_rng_state()
        torch.manual_seed(999)
        torch.rand(10)
        restore_into(load_checkpoint(path), trunk)
        assert torch.equal(torch.get_rng_state(), state_at_save)
