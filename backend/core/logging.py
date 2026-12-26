"""Logging configuration loader backed by config/logging.yaml."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path

import yaml

from .settings import get_settings


def configure_logging(config_path: str | Path | None = None) -> None:
    """Configure Python logging from YAML dictConfig, falling back to basicConfig."""
    path = Path(config_path) if config_path is not None else get_settings().resolved_logging_config_path
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if isinstance(cfg, dict):
            logging.config.dictConfig(cfg)
            return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
