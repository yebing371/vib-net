from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT_ENVIRONMENT_KEY = "VIB_DATA_ROOT"
OUTPUT_ROOT_ENVIRONMENT_KEY = "VIB_OUTPUT_ROOT"
CACHE_ROOT_ENVIRONMENT_KEY = "VIB_CACHE_ROOT"


class PathResolutionError(RuntimeError):
    pass


def resolve_root(environment_key: str, default_relative: str) -> Path:
    value = os.environ.get(environment_key)
    if value:
        return Path(value).expanduser().resolve()
    return (Path.cwd() / default_relative).resolve()


def data_root() -> Path:
    return resolve_root(DATA_ROOT_ENVIRONMENT_KEY, "data")


def output_root() -> Path:
    return resolve_root(OUTPUT_ROOT_ENVIRONMENT_KEY, "runs")


def cache_root() -> Path:
    return resolve_root(CACHE_ROOT_ENVIRONMENT_KEY, "cache")


def require_within(root: Path, candidate: Path) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    if not str(resolved_candidate).startswith(str(resolved_root)):
        raise PathResolutionError(
            f"resolved path {resolved_candidate} escapes the configured root {resolved_root}"
        )
    return resolved_candidate


def resource_path(name: str) -> Path:
    return require_within(data_root(), data_root() / name)


def run_directory(stage: str, fold_index: int, seed: int) -> Path:
    return output_root() / stage / f"fold_{fold_index:02d}" / f"seed_{seed}"


def checkpoint_path(stage: str, fold_index: int, seed: int, epoch: int) -> Path:
    return run_directory(stage, fold_index, seed) / f"epoch_{epoch:03d}.pt"


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def manifest_path(name: str, extension: str = "json") -> Path:
    return output_root() / f"{name}.{extension}"


def relative_to_root(path: Path) -> str:
    root = output_root()
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return path.name


def environment_report() -> dict[str, str]:
    return {
        "data_root": str(data_root()),
        "output_root": str(output_root()),
        "cache_root": str(cache_root()),
        "working_directory": str(Path.cwd()),
    }
