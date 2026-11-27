"""Orchestration of the `dfp model ...` commands: sample, compare, select, test, report."""

from __future__ import annotations

from typing import Any

import typer

from drive_failure.db import connect
from drive_failure.lineage import ModelLineage
from drive_failure.modeling import data
from drive_failure.modeling.features import feature_set


def run_sample(cfg: dict[str, Any], mcfg: dict[str, Any], lin: ModelLineage) -> None:
    con = connect(cfg, remote=False)
    stats = data.build_training_sample(con, cfg, mcfg)
    con.close()
    lin.data["modeling"]["sample"] = stats
    lin.data["modeling"]["feature_sets"] = {
        name: feature_set(mcfg, name) for name in ("model_b", "model_a")}

    typer.echo(f"training sample: {stats['rows']:,} rows = {stats['positives']:,} positives "
               f"+ {stats['negatives']:,} negatives from {stats['drives']:,} drives")
    typer.echo(f"beta: target {stats['beta_target']}, realized {stats['beta_realized']:.5f} "
               f"({stats['negatives']:,} / {stats['train_negatives_total']:,} train negatives)")
    typer.echo(f"early-stopping holdout: {stats['es_holdout_rows']:,} rows "
               f"({stats['es_holdout_pct']}% of drives)")
    typer.echo(f"encoder stats: {stats['afr_models']} models, {stats['afr_failures']:,} train "
               f"failures, {stats['afr_drive_days']:,} drive-days")
    for name, cols in lin.data["modeling"]["feature_sets"].items():
        typer.echo(f"{name} ({len(cols)}): {', '.join(cols)}")
