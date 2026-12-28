from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.amp.grad_scaler import GradScaler
from torch.optim.lr_scheduler import LRScheduler

from vascuimmune_bionet.training.seed import SeedState, capture_seed_state, restore_seed_state, set_seed

CHECKPOINT_FORMAT_VERSION = 1


@dataclass(frozen=True)
class CheckpointMetadata:
    format_version: int
    seed: int
    stage: str
    fold_index: int
    held_out_centre: str
    configuration: Mapping[str, Any]
    epoch: int
    step: int
    trainable_parameters: int
    content_hash: str = ""


@dataclass
class CheckpointPayload:
    model_state: dict[str, torch.Tensor]
    optimizer_state: dict[str, Any] | None
    scheduler_state: dict[str, Any] | None
    scaler_state: dict[str, Any] | None
    scaler_enabled: bool
    metadata: CheckpointMetadata
    seed_state: SeedState = field(repr=False)


def content_hash(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().to(torch.float64).cpu().numpy().tobytes())
    return digest.hexdigest()


def build_metadata(
    seed: int,
    stage: str,
    fold_index: int,
    held_out_centre: str,
    configuration: Mapping[str, Any],
    epoch: int,
    step: int,
    module: nn.Module,
) -> CheckpointMetadata:
    return CheckpointMetadata(
        format_version=CHECKPOINT_FORMAT_VERSION,
        seed=seed,
        stage=stage,
        fold_index=fold_index,
        held_out_centre=held_out_centre,
        configuration=dict(configuration),
        epoch=epoch,
        step=step,
        trainable_parameters=int(
            sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
        ),
        content_hash="",
    )


def save_checkpoint(
    path: str | Path,
    module: nn.Module,
    metadata: CheckpointMetadata,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    scaler: GradScaler | None = None,
    seed: int = 0,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = {name: parameter.detach().cpu() for name, parameter in module.state_dict().items()}
    metadata_with_hash = CheckpointMetadata(
        format_version=metadata.format_version,
        seed=metadata.seed,
        stage=metadata.stage,
        fold_index=metadata.fold_index,
        held_out_centre=metadata.held_out_centre,
        configuration=metadata.configuration,
        epoch=metadata.epoch,
        step=metadata.step,
        trainable_parameters=metadata.trainable_parameters,
        content_hash=content_hash(state),
    )
    payload = {
        "model_state": state,
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "scaler_enabled": bool(getattr(scaler, "is_enabled", lambda: False)()),
        "metadata": asdict(metadata_with_hash),
        "seed_state": {
            "seed": seed,
            "python_state": capture_seed_state(seed).python_state,
            "numpy_state": capture_seed_state(seed).numpy_state,
            "torch_state": capture_seed_state(seed).torch_state,
        },
    }
    descriptor, temporary = tempfile.mkstemp(dir=str(destination.parent), suffix=".tmp")
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(destination)
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink()
        raise
    return destination


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError("checkpoint payload is not a dictionary with model_state")
    return payload


def restore_into(
    payload: Mapping[str, Any],
    module: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LRScheduler | None = None,
) -> CheckpointMetadata:
    module.load_state_dict(payload["model_state"])
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and payload.get("scheduler_state") is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    seed_state = payload.get("seed_state")
    if seed_state is not None:
        restore_seed_state(
            SeedState(
                seed=int(seed_state["seed"]),
                python_state=seed_state["python_state"],
                numpy_state=seed_state["numpy_state"],
                torch_state=seed_state["torch_state"],
            )
        )
    else:
        set_seed(int(payload["metadata"]["seed"]))
    raw = payload["metadata"]
    return CheckpointMetadata(
        format_version=int(raw["format_version"]),
        seed=int(raw["seed"]),
        stage=str(raw["stage"]),
        fold_index=int(raw["fold_index"]),
        held_out_centre=str(raw["held_out_centre"]),
        configuration=dict(raw["configuration"]),
        epoch=int(raw["epoch"]),
        step=int(raw["step"]),
        trainable_parameters=int(raw["trainable_parameters"]),
        content_hash=str(raw.get("content_hash", "")),
    )


def verify_checkpoint_integrity(path: str | Path) -> bool:
    payload = load_checkpoint(path)
    metadata = payload["metadata"]
    recomputed = content_hash(payload["model_state"])
    return bool(recomputed == metadata["content_hash"])


def checkpoint_manifest(path: str | Path) -> dict[str, Any]:
    payload = load_checkpoint(path)
    metadata = dict(payload["metadata"])
    metadata["size_bytes"] = Path(path).stat().st_size
    metadata["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return metadata
