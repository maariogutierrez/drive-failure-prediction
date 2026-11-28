"""`dfp model explain --part ...`: orchestration of the explainability parts.

Every part reads the frozen selection and caches its results in
models/<run_id>/explain/ and data/explanations/<run_id>/; re-running a part skips
cached work unless --force. Nothing here writes to selection.json, test_runs.json or
test_results.json (checked by explain.frozen_files).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import typer

from drive_failure.config import PROJECT_ROOT
from drive_failure.lineage import ModelLineage
from drive_failure.modeling import data
from drive_failure.modeling import explain as ex
from drive_failure.modeling.features import feature_projection, gold_columns
from drive_failure.modeling.replay import Costs
from drive_failure.pipeline import parquet_relation
from drive_failure.sql_runner import query, str_lit

EMPTY_KEYS = "(SELECT NULL::VARCHAR AS serial_number, NULL::DATE AS date WHERE false)"


# ===================================================================== context
@dataclass
class Ctx:
    cfg: dict[str, Any]
    mcfg: dict[str, Any]
    lin: ModelLineage
    sel: dict[str, Any]
    model: Any
    enc: Any
    cal: Any
    expl: ex.LinearExplainer
    t_star: float
    costs: Costs
    out: Path          # models/<run_id>/explain
    data_out: Path     # data/explanations/<run_id>
    force: bool

    @property
    def rid(self) -> str:
        return self.sel["run_id"]

    @property
    def fam(self) -> list[str]:
        return self.expl.family_keys

    def label(self, fam: str) -> str:
        return self.mcfg["explain"]["families"][fam]["label"]


def frozen_paths(mcfg) -> list[Path]:
    m = data.model_paths(mcfg)["models"]
    return [m / "selection.json", m / "test_runs.json", m / "test_results.json"]


def load_ctx(cfg, mcfg, lin: ModelLineage, force: bool) -> Ctx:
    from drive_failure.modeling.evaluate import selection_path

    sel = json.loads(selection_path(mcfg).read_text())
    ex.check_frozen_config(sel, mcfg)
    ex.check_families(mcfg)
    folder = data.model_paths(mcfg)["models"] / sel["run_id"]
    model = joblib.load(folder / "model.joblib")
    if list(model.columns) != list(sel["columns"]):
        raise ex.FrozenSelectionError("model columns differ from selection.json")
    expl = ex.LinearExplainer.from_model(model, mcfg)
    cal = joblib.load(folder / "calibrator.joblib")
    t_star, _ = ex.logit_threshold(cal, sel["beta"], sel["tau"])
    out = folder / "explain"
    data_out = PROJECT_ROOT / "data" / "explanations" / sel["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)
    return Ctx(cfg, mcfg, lin, sel, model, joblib.load(folder / "encoders.joblib"), cal, expl,
               t_star, Costs.from_table(lin.data["cost_table"]), out, data_out, force)


def gold_rel(cfg, split: str, month=None) -> str:
    start, end = data.split_range(cfg, split)
    if month is not None:
        start = month
        end = min(end, (pd.Timestamp(month) + pd.offsets.MonthEnd(0)).date())
    return parquet_relation(data.gold_files(cfg, start, end))


def explain_rows(con, ctx: Ctx, split: str, statuses: list[str], rate: float,
                 keys: str = EMPTY_KEYS) -> pd.DataFrame:
    """Hash-sampled (and/or keyed) Gold rows with every Model A gold column."""
    cols = gold_columns(ctx.mcfg)
    return query(con, "model/37_explain_rows.sql", {
        "gold": gold_rel(ctx.cfg, split), "split": str_lit(split),
        "statuses": ", ".join(str_lit(s) for s in statuses),
        "rate_ppm": int(round(rate * 1_000_000)),
        "salt": str_lit(ctx.mcfg["explain"]["sample"]["hash_salt"]), "keys": keys,
        "feature_projection": feature_projection(cols, ctx.mcfg["features"]["categorical"]),
    }).df()


def matrix(ctx: Ctx, df: pd.DataFrame) -> np.ndarray:
    X = ctx.enc.transform(df, list(ctx.model.columns), ctx.mcfg, oof=False)
    return ex.LinearExplainer.transform(ctx.model, X)


# ======================================================================= setup
def setup(con, ctx: Ctx) -> dict[str, Any]:
    """families.json, logit_threshold.json, reference.json (D27, D28)."""
    fam_file, thr_file, ref_file = (ctx.out / "families.json", ctx.out / "logit_threshold.json",
                                    ctx.out / "reference.json")
    fams = ex.families(ctx.mcfg)
    ex.write_json({"families": {k: {**v, "transformed_columns":
                                    [n for n, f in zip(ctx.expl.names, ctx.expl.family_of,
                                                       strict=True) if f == k]}
                                for k, v in fams.items()},
                   "secondary_families": ctx.mcfg["explain"]["secondary_families"],
                   "labels": ctx.mcfg["explain"]["labels"]}, fam_file)

    t_star, info = ex.logit_threshold(ctx.cal, ctx.sel["beta"], ctx.sel["tau"])
    grid = np.linspace(t_star - 1.0, t_star + 1.0, 400_001)
    fs = ex.final_score(grid, ctx.cal, ctx.sel["beta"])
    info["grid_check"] = {"points": len(grid), "range": [grid[0], grid[-1]],
                          "equivalent": bool(np.all((fs >= ctx.sel["tau"])
                                                    == (grid >= t_star)))}
    info["final_score_at_t_star"] = float(ex.final_score([t_star], ctx.cal,
                                                         ctx.sel["beta"])[0])
    if not info["grid_check"]["equivalent"]:
        raise RuntimeError(f"t* inversion failed the grid check: {info}")
    ex.write_json(info, thr_file)

    if ref_file.exists() and not ctx.force:
        ref = json.loads(ref_file.read_text())
    else:
        r = ctx.mcfg["explain"]["reference"]
        df = explain_rows(con, ctx, r["split"], ["negative"], float(r["sample_rate"]))
        Z = matrix(ctx, df)
        gold_cols = [c for c in gold_columns(ctx.mcfg)
                     if c not in ctx.mcfg["features"]["categorical"]]
        ref = {
            "split": r["split"], "label_status": "negative", "rows": len(df),
            "drives": int(df["serial_number"].nunique()),
            "sample_rate": float(r["sample_rate"]), "hash_salt": r["hash_salt"],
            "z_ref": dict(zip(ctx.expl.names, Z.mean(axis=0).tolist(), strict=True)),
            "raw_median": {c: (None if pd.isna(v) else float(v))
                           for c, v in df[gold_cols].median().items()},
            "raw_mean": {c: (None if pd.isna(v) else float(v))
                         for c, v in df[gold_cols].mean().items()},
            "missing_share": {c: float(df[c].isna().mean()) for c in gold_cols},
        }
        ctx.expl.z_ref = np.array([ref["z_ref"][n] for n in ctx.expl.names])
        ref["logit_ref"] = ctx.expl.logit_ref
        ref["final_score_ref"] = float(ex.final_score([ref["logit_ref"]], ctx.cal,
                                                      ctx.sel["beta"])[0])
        ex.write_json(ref, ref_file)
    ctx.expl.z_ref = np.array([ref["z_ref"][n] for n in ctx.expl.names])
    return {"t_star": t_star, "logit_ref": ref["logit_ref"], "reference_rows": ref["rows"]}


# ====================================================================== entry
def run_explain(cfg, mcfg, lin: ModelLineage, part: str, force: bool) -> None:
    with ex.frozen_files(frozen_paths(mcfg)):
        con = data.model_connect(cfg)
        ctx = load_ctx(cfg, mcfg, lin, force)
        lin.data["modeling"]["explain"] = {"run_id": ctx.rid, "part": part,
                                           "setup": setup(con, ctx)}
        typer.echo(f"t* = {ctx.t_star:.6f}, logit_ref = {ctx.expl.logit_ref:.4f}")
        con.close()
