from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from vascuimmune_bionet.data.schema import MODULE_COUNT, FundusSample


@dataclass(frozen=True)
class PreparedEntry:
    sample: FundusSample
    target: torch.Tensor
    weight: float
    age_years: float


@dataclass(frozen=True)
class PreparedCohort:
    manifest_path: Path
    entries: tuple[PreparedEntry, ...]

    def centres(self) -> tuple[str, ...]:
        return tuple(sorted({entry.sample.centre for entry in self.entries}))

    def train_and_held_out(
        self,
        fold_index: int,
    ) -> tuple[tuple[PreparedEntry, ...], tuple[PreparedEntry, ...]]:
        centres = self.centres()
        if fold_index < 0 or fold_index >= len(centres):
            raise ValueError(f"fold {fold_index} is outside the {len(centres)} leave-one-centre-out folds")
        held_out = centres[fold_index]
        train = tuple(entry for entry in self.entries if entry.sample.centre != held_out)
        held = tuple(entry for entry in self.entries if entry.sample.centre == held_out)
        if not train or not held:
            raise ValueError("the manifest must contain samples inside and outside the held-out centre")
        return train, held


def load_prepared_sample(path: Path) -> FundusSample:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, FundusSample):
        return payload
    if isinstance(payload, dict):
        keys = (
            "image",
            "graph",
            "masks",
            "descriptors",
            "participant_id",
            "centre",
            "visit",
            "eye",
            "image_quality",
        )
        if all(key in payload for key in keys):
            return FundusSample(**{key: payload[key] for key in keys})
    raise TypeError(f"{path} does not contain a FundusSample instance or a convertible payload")


def load_prepared_cohort(manifest_path: Path) -> PreparedCohort:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = raw.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{manifest_path} carries no samples list")
    entries: list[PreparedEntry] = []
    base = manifest_path.parent
    for row in rows:
        if not isinstance(row, dict) or "sample" not in row:
            raise ValueError(f"{manifest_path} has a malformed sample row")
        sample = load_prepared_sample(base / str(row["sample"]))
        raw_target = row.get("target", [0.0] * MODULE_COUNT)
        target = torch.tensor(raw_target, dtype=torch.float32).reshape(-1)
        if target.numel() != MODULE_COUNT:
            raise ValueError("each target must carry one value per module")
        weight = float(row.get("weight", 1.0))
        age = float(row.get("age_years", 0.0))
        entries.append(PreparedEntry(sample=sample, target=target, weight=weight, age_years=age))
    return PreparedCohort(manifest_path=manifest_path, entries=tuple(entries))


def write_prepared_sample(path: Path, sample: FundusSample) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sample, path)


def self_supervision_views(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if images.dim() != 4:
        raise ValueError("images must be a four-dimensional batch")
    flipped = torch.flip(images, dims=(-1,))
    return images, flipped
