from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

PAPER_SEEDS: tuple[int, ...] = (7, 19, 43, 128, 512)


@dataclass(frozen=True)
class SeedState:
    seed: int
    python_state: Any
    numpy_state: Any
    torch_state: Any


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def capture_seed_state(seed: int) -> SeedState:
    return SeedState(
        seed=seed,
        python_state=random.getstate(),
        numpy_state=np.random.get_state(),
        torch_state=torch.get_rng_state(),
    )


def restore_seed_state(state: SeedState) -> None:
    random.setstate(state.python_state)
    np.random.set_state(state.numpy_state)
    torch.set_rng_state(state.torch_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(state.seed)


def seed_generator(seed: int, offset: int = 0) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed + offset)
    return generator


def paper_seed_report() -> dict[int, int]:
    return {seed: index for index, seed in enumerate(PAPER_SEEDS)}


def derive_seed(base_seed: int, purpose: str) -> int:
    digest = 0
    for character in purpose:
        digest = (digest * 131 + ord(character)) % (2**31 - 1)
    return (base_seed + digest) % (2**31 - 1)


def resolve_device(requested: str | None = None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
