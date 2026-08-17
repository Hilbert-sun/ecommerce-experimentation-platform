"""Configuration loading and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the project YAML configuration."""
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "project.yaml"
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def project_path(*parts: str) -> Path:
    """Return an absolute path anchored at the repository root."""
    return PROJECT_ROOT.joinpath(*parts)
