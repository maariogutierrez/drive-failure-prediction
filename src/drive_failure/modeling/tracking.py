"""Lineage (runs/<timestamp>.json) and MLflow glue for `dfp model ...` (D18)."""

from __future__ import annotations

import datetime as dt
from typing import Any

from drive_failure.config import MODELING_YAML, PROJECT_ROOT, file_sha256, load_source_pin
from drive_failure.lineage import ModelLineage, current_cost_table, gold_manifest_commits
from drive_failure.pipeline import paths


def start_lineage(command: str, cfg: dict[str, Any], mcfg: dict[str, Any]) -> ModelLineage:
    pin = load_source_pin(cfg)
    p = paths(cfg)
    return ModelLineage(
        command, p["runs"],
        source={k: pin.get(k) for k in ("metadata_path", "snapshot_id", "snapshot_timestamp")},
        gold_commits=gold_manifest_commits(p["gold_daily"]),
        cost_table=current_cost_table(p["costs"], dt.date.today()),
        modeling_config={"file": str(MODELING_YAML.relative_to(PROJECT_ROOT)),
                         "sha256": file_sha256(MODELING_YAML)},
    )
