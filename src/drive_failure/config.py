"""Load pipeline.yaml, source.yaml and credentials from .env."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_YAML = PROJECT_ROOT / "config" / "pipeline.yaml"
MODELING_YAML = PROJECT_ROOT / "config" / "modeling.yaml"


@dataclass(frozen=True)
class Credentials:
    key_id: str
    application_key: str


def load_pipeline_config(path: Path = PIPELINE_YAML) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def load_modeling_config(path: Path = MODELING_YAML) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_yaml_path(cfg: dict[str, Any]) -> Path:
    return PROJECT_ROOT / cfg["source"]["pinned"]


def load_source_pin(cfg: dict[str, Any]) -> dict[str, Any]:
    """The pinned Iceberg metadata file. The pipeline refuses to run without it."""
    path = source_yaml_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `dfp check-source` to pin a snapshot.")
    with open(path) as f:
        pin = yaml.safe_load(f)
    if not pin or not pin.get("metadata_path"):
        raise ValueError(f"{path} has no metadata_path")
    return pin


def save_source_pin(cfg: dict[str, Any], pin: dict[str, Any]) -> Path:
    path = source_yaml_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Pinned Backblaze Drive Stats Iceberg snapshot. Written by `dfp check-source`.\n"
        "# Every pipeline run reads exactly this metadata file.\n"
    )
    with open(path, "w") as f:
        f.write(header)
        yaml.safe_dump(pin, f, sort_keys=False)
    return path


def load_credentials() -> Credentials:
    """Read the Backblaze read-only key from .env (never hard-coded)."""
    load_dotenv(PROJECT_ROOT / ".env")
    key_id = os.environ.get("B2_KEY_ID", "")
    app_key = os.environ.get("B2_APPLICATION_KEY", "")
    if not key_id or not app_key or key_id.startswith("<"):
        raise RuntimeError("B2_KEY_ID / B2_APPLICATION_KEY missing: copy .env.example to .env")
    return Credentials(key_id=key_id, application_key=app_key)
