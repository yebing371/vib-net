from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from omegaconf import OmegaConf

from vascuimmune_bionet.data.registry import build_resource_cards, describe_resources, verified_dataset_urls
from vascuimmune_bionet.utils.config import config_root, load_experiment
from vascuimmune_bionet.utils.logging_utils import configure_logging, get_logger
from vascuimmune_bionet.utils.paths import data_root, ensure_directory, output_root

LOGGER = get_logger("vascuimmune_bionet.cli.common")

REQUIRED_MANIFESTS: dict[str, str] = {
    "image_program": "mesa_image_program_manifest.json",
    "purified_arm": "mesa_purified_arm_manifest.json",
    "self_supervision": "mesa_second_examination_manifest.json",
    "second_platform": "monocyte_array_platform_manifest.json",
}


class MissingResourceError(RuntimeError):
    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = tuple(missing)
        super().__init__(
            "resource manifests are absent under the configured data root: " + ", ".join(self.missing)
        )


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--experiment", required=True, help="name of a file under configs/experiment")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--overrides", nargs="*", default=[])
    return parser


def resolve_output_root(override: Path | None) -> Path:
    root = override if override is not None else output_root()
    return ensure_directory(root)


def require_resources(keys: Sequence[str]) -> dict[str, Path]:
    available: dict[str, Path] = {}
    missing: list[str] = []
    for key in keys:
        candidate = data_root() / REQUIRED_MANIFESTS[key]
        if candidate.is_file():
            available[key] = candidate
        else:
            missing.append(REQUIRED_MANIFESTS[key])
    if missing:
        raise MissingResourceError(missing)
    return available


def load_experiment_configuration(name: str) -> dict[str, object]:
    config = load_experiment(name, config_root())
    resolved = OmegaConf.to_container(config, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("the experiment configuration must resolve to a mapping")
    return {str(key): value for key, value in resolved.items()}


def write_manifest(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def resource_summary() -> dict[str, object]:
    cards = build_resource_cards()
    return {
        "resources": list(describe_resources()),
        "verified_dataset_urls": list(verified_dataset_urls(cards)),
        "publicly_downloadable": [card.name for card in cards if card.is_publicly_downloadable],
        "blocked": [card.name for card in cards if not card.is_publicly_downloadable],
    }


def report_missing(exc: MissingResourceError, stage: str) -> int:
    LOGGER.error("%s cannot run: %s", stage, exc)
    LOGGER.error("required resource manifests are not present in this environment")
    return 3


def main_options(argv: Sequence[str] | None) -> tuple[argparse.Namespace, dict[str, object]]:
    args = build_parser(sys.argv[0]).parse_args(argv)
    configure_logging()
    return args, load_experiment_configuration(args.experiment)
