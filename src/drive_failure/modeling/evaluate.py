"""Orchestration of the `dfp model ...` commands: sample, compare, select, test, report."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import typer

from drive_failure.db import connect
from drive_failure.lineage import ModelLineage
from drive_failure.modeling import data
from drive_failure.modeling.features import feature_set
from drive_failure.modeling.replay import Costs, Window, replay
from drive_failure.pipeline import paths


class ConsistencyError(RuntimeError):
    pass


def load_window(con, cfg: dict[str, Any], mcfg: dict[str, Any], split: str) -> Window:
    start, end = data.split_range(cfg, split)
    return Window.from_frame(data.window_facts(con, cfg, mcfg, split), start, end)


def never_alert_check(con, cfg: dict[str, Any], mcfg: dict[str, Any],
                      costs: Costs) -> dict[str, Any]:
    """Run-to-failure replay on val and test must reproduce the Gold summary exactly:
    failures in W = summary failure_events; for test, cost = baseline.json (D5, D14)."""
    gold = paths(cfg)["gold"]
    summary = pd.read_csv(gold / "summary" / "summary.csv").set_index("split")
    baseline = json.loads((gold / "summary" / "baseline.json").read_text())
    rp = mcfg["replay"]
    out = {}
    for split in ("val", "test"):
        w = load_window(con, cfg, mcfg, split)
        s, *_ = replay(w, None, 2.0, costs, int(rp["min_lead_days"]), int(rp["horizon_days"]))
        expected_failures = int(summary.loc[split, "failure_events"])
        expected_cost = expected_failures * costs.failure
        if split == "test":
            year = str(pd.Timestamp(data.split_range(cfg, split)[0]).year)
            expected_cost = float(baseline["run_to_failure_cost_usd"][year])
        ok = s["failures_in_window"] == expected_failures and s["cost"] == expected_cost
        out[split] = {"drives": w.n_drives, "failures_in_window": s["failures_in_window"],
                      "expected_failures": expected_failures, "never_alert_cost": s["cost"],
                      "expected_cost": expected_cost, "ok": ok}
        if not ok:
            raise ConsistencyError(f"never-alert replay on {split} does not match: {out[split]}")
    return out


def run_sample(cfg: dict[str, Any], mcfg: dict[str, Any], lin: ModelLineage) -> None:
    con = connect(cfg, remote=False)
    stats = data.build_training_sample(con, cfg, mcfg)
    checks = never_alert_check(con, cfg, mcfg, Costs.from_table(lin.data["cost_table"]))
    con.close()
    lin.data["modeling"]["never_alert_check"] = checks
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
    for split, c in checks.items():
        typer.echo(f"never-alert {split}: {c['drives']:,} drives, {c['failures_in_window']:,} "
                   f"failures (summary {c['expected_failures']:,}), cost "
                   f"${c['never_alert_cost']:,.0f} (expected ${c['expected_cost']:,.0f}) "
                   f"-> {'OK' if c['ok'] else 'MISMATCH'}")
