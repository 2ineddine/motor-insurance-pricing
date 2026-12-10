"""Configuration, paths and logging shared by every step."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Read the YAML configuration."""
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f)


def get_paths(cfg: dict) -> dict[str, Path]:
    """Absolute folders of the config, created if missing."""
    paths = {}
    for name, rel in cfg["paths"].items():
        path = ROOT / rel
        path.mkdir(parents=True, exist_ok=True)
        paths[name] = path
    return paths


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S"
    )
