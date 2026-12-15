"""Configuration loading and repository paths."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("DROWSINESS_ROOT", Path(__file__).resolve().parents[2]))
ARTIFACTS = ROOT / "artifacts"
RESULTS = ARTIFACTS / "results"
MODELS = ARTIFACTS / "models"
EXPLANATIONS = ARTIFACTS / "explanations"

Config = dict[str, Any]


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def config_hash(config: Config) -> str:
    """Short, order-independent fingerprint stored with every result."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
