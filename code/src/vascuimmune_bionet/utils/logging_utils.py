from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import TextIO

DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


@dataclass(frozen=True)
class LoggingConfig:
    level: int = logging.INFO
    stream: TextIO | None = None
    format: str = DEFAULT_FORMAT


def configure_logging(config: LoggingConfig | None = None) -> None:
    active = config if config is not None else LoggingConfig()
    handlers: list[logging.Handler] = [logging.StreamHandler(active.stream or sys.stderr)]
    logging.basicConfig(level=active.level, format=active.format, handlers=handlers, force=True)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_metrics(logger: logging.Logger, prefix: str, metrics: dict[str, float]) -> None:
    rendered = " ".join(f"{key}={value:.6f}" for key, value in sorted(metrics.items()))
    logger.info("%s %s", prefix, rendered)


def log_configuration(logger: logging.Logger, stage: str, entries: dict[str, object]) -> None:
    for key in sorted(entries):
        logger.info("%s %s=%s", stage, key, entries[key])
