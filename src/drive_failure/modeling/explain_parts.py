"""`dfp model explain --part ...`: orchestration of the explainability parts.

Every part reads the frozen selection and caches its results in
models/<run_id>/explain/ and data/explanations/<run_id>/; re-running a part skips
cached work unless --force. Nothing here writes to selection.json, test_runs.json or
test_results.json (checked by explain.frozen_files).
"""

from __future__ import annotations

import json
import time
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
from drive_failure.modeling.replay import NO_ALERT, Costs, Window, day_number, outcomes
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


# ====================================================== val contributions (cache)
CONTRIB_COLS = ["serial_number", "date", "label_status", "days_to_failure", "manufacturer",
                "model_clean", "is_missing_smart_187", "is_missing_smart_188"]


def val_contributions(con, ctx: Ctx) -> Path:
    """Per-row family contributions for every eligible val row (cached parquet)."""
    root = ctx.data_out / "val_contrib"
    missing_cols = np.array([s.startswith("is_missing_") for s in ctx.expl.source])
    for month in data.split_months(ctx.cfg, "val"):
        f = root / f"month={month:%Y-%m}" / "part-0.parquet"
        if f.exists() and not ctx.force:
            continue
        parts = []
        for b in data.iter_eligible_batches(con, ctx.cfg, ctx.mcfg, "val", month):
            Z = matrix(ctx, b)
            colc = ctx.expl.column_contributions(Z)
            C = colc @ ctx.expl.membership
            part = b[CONTRIB_COLS].copy()
            part["logit"] = ctx.expl.logit(Z)
            for k, fam in enumerate(ctx.fam):
                part[f"c_{fam}"] = C[:, k].astype(np.float32)
            part["c_missing_flags"] = colc[:, missing_cols].sum(axis=1).astype(np.float32)
            parts.append(part)
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(f, index=False, compression="zstd")
    return root


@dataclass
class ValArrays:
    """All eligible val rows, sorted by (drive, day), for vectorized replays."""

    window: Window
    drive: np.ndarray
    day: np.ndarray
    month: np.ndarray
    logit: np.ndarray
    contrib: np.ndarray          # (n, n_families) float32
    missing: np.ndarray          # c_missing_flags
    y: np.ndarray                # 1 positive, 0 negative, -1 other eligible
    manufacturer: np.ndarray
    model_clean: np.ndarray
    missing_187: np.ndarray
    missing_188: np.ndarray


def load_val_arrays(con, ctx: Ctx) -> ValArrays:
    from drive_failure.modeling.evaluate import load_window

    df = pd.read_parquet(ctx.data_out / "val_contrib")
    window = load_window(con, ctx.cfg, ctx.mcfg, "val")
    drive = window.drive_index(df["serial_number"])
    day = day_number(df["date"])
    order = np.lexsort((day, drive))
    df = df.iloc[order].reset_index(drop=True)
    y = np.where(df["label_status"] == "positive", 1,
                 np.where(df["label_status"] == "negative", 0, -1)).astype(np.int8)
    return ValArrays(window, drive[order], day[order],
                     pd.to_datetime(df["date"]).dt.month.to_numpy(),
                     df["logit"].to_numpy(np.float64),
                     df[[f"c_{f}" for f in ctx.fam]].to_numpy(np.float32),
                     df["c_missing_flags"].to_numpy(np.float32), y,
                     df["manufacturer"].astype(str).to_numpy(),
                     df["model_clean"].astype(str).to_numpy(),
                     df["is_missing_smart_187"].to_numpy() > 0.5,
                     df["is_missing_smart_188"].to_numpy() > 0.5)


def first_alert_days(drive: np.ndarray, day: np.ndarray, logit: np.ndarray, t_star: float,
                     n_drives: int) -> np.ndarray:
    """Alert day per drive at a fixed threshold: the first row (sorted by drive, day)
    with logit >= t*. Equivalent to the replay's running-max records for one tau."""
    alert = np.full(n_drives, NO_ALERT, dtype=np.int64)
    hit = np.flatnonzero(logit >= t_star)
    if len(hit):
        d, first = np.unique(drive[hit], return_index=True)
        alert[d] = day[hit[first]]
    return alert


def replay_cost(ctx: Ctx, v: ValArrays, logit: np.ndarray) -> tuple[float, np.ndarray]:
    L, H = int(ctx.mcfg["replay"]["min_lead_days"]), int(ctx.mcfg["replay"]["horizon_days"])
    alert = first_alert_days(v.drive, v.day, logit, ctx.t_star, v.window.n_drives)
    code, cost, _ = outcomes(v.window, alert, ctx.costs, L, H)
    return float(cost.sum()), code


def pr_auc(ctx: Ctx, v: ValArrays, logit: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    lab = v.y >= 0
    return float(average_precision_score(
        v.y[lab], ex.final_score(logit[lab], ctx.cal, ctx.sel["beta"])))


# ================================================================== permutation
def permutation_importance(ctx: Ctx, v: ValArrays, base_cost: float,
                           base_prauc: float) -> dict[str, Any]:
    """D30 (b, c): shuffle one family's columns jointly across drives within each month.
    The model is linear, so this equals shuffling the family's per-row contribution:
    logit' = logit − c_F + c_F[perm]. Re-replayed at the frozen t*."""
    p = ctx.mcfg["explain"]["permutation"]
    rng = np.random.default_rng(int(p["seed"]))
    month_idx = [np.flatnonzero(v.month == m) for m in np.unique(v.month)]
    out = {}
    for k, fam in enumerate(ctx.fam):
        c = v.contrib[:, k].astype(np.float64)
        d_cost, d_auc = [], []
        for _ in range(int(p["repeats"])):
            shuffled = c.copy()
            for idx in month_idx:
                shuffled[idx] = c[rng.permutation(idx)]
            logit = v.logit - c + shuffled
            d_cost.append(replay_cost(ctx, v, logit)[0] - base_cost)
            d_auc.append(base_prauc - pr_auc(ctx, v, logit))
        out[fam] = {"delta_cost": d_cost, "delta_cost_mean": float(np.mean(d_cost)),
                    "delta_pr_auc": d_auc, "delta_pr_auc_mean": float(np.mean(d_auc))}
        typer.echo(f"  permutation {fam:14s} Δcost ${np.mean(d_cost):>11,.0f}  "
                   f"ΔPR-AUC {np.mean(d_auc):.4f}")
    return out


# ================================================================ effect curves
def scenario_frame(ctx: Ctx, n: int) -> pd.DataFrame:
    """n Gold-shaped rows with every numeric column NaN and valid categories."""
    cols = gold_columns(ctx.mcfg)
    df = pd.DataFrame({c: np.full(n, np.nan, dtype=np.float32) for c in cols})
    df["model_clean"] = ctx.enc.categories["model_clean"][0]
    df["manufacturer"] = ctx.enc.categories["manufacturer"][0]
    return df


def smart_scenario(attr: int, v: np.ndarray, kind: str) -> dict[str, np.ndarray]:
    """Coherent values of one SMART family at level v (D33):
    steady - the counter has been at v for 30+ days (no recent change);
    jump   - the counter rose from 0 to v today."""
    pos = v > 0
    s = {f"smart_{attr}_raw": v, f"smart_{attr}_log1p": np.log1p(v),
         f"smart_{attr}_max_7d": v, f"is_missing_smart_{attr}": np.zeros_like(v)}
    if kind == "steady":
        s.update({f"smart_{attr}_delta_{k}": np.zeros_like(v) for k in ("1d", "7d", "30d")})
        s[f"smart_{attr}_n_increase_days_30d"] = np.zeros_like(v)
        s[f"smart_{attr}_days_since_first_nonzero"] = np.where(pos, 30.0, np.nan)
    else:
        s.update({f"smart_{attr}_delta_{k}": v for k in ("1d", "7d", "30d")})
        s[f"smart_{attr}_n_increase_days_30d"] = pos.astype(float)
        s[f"smart_{attr}_days_since_first_nonzero"] = np.where(pos, 0.0, np.nan)
    return s


def family_effect(ctx: Ctx, fam: str, values: dict[str, np.ndarray]) -> np.ndarray:
    """Contribution of one family (log-odds vs the healthy reference) for scenario rows;
    every other family stays at the reference (contribution 0)."""
    n = len(next(iter(values.values())))
    df = scenario_frame(ctx, n)
    for col, val in values.items():
        df[col] = np.asarray(val, dtype=np.float32)
    Z = matrix(ctx, df)
    cols = ctx.expl.family_columns(fam)
    return ((Z[:, cols] - ctx.expl.z_ref[cols]) * ctx.expl.w[cols]).sum(axis=1)


def effect_curves(ctx: Ctx, alerts: pd.DataFrame) -> dict[str, Any]:
    """Effect of each SMART family and of age, from the healthy reference to the p99
    of val alerts; monotonicity check (D33)."""
    ec = ctx.mcfg["explain"]["effect_curves"]
    q, n = float(ec["quantile"]), int(ec["points"])
    out = {}
    for attr in (5, 187, 188, 197, 198):
        fam = f"smart_{attr}"
        vals = alerts[f"smart_{attr}_raw"].dropna()
        top = max(float(vals.quantile(q)) if len(vals) else 1.0, 1.0)
        grid = np.unique(np.r_[0.0, np.geomspace(1, top, n - 1).round()])
        curves = {k: ctx.expl.logit_ref + family_effect(ctx, fam, smart_scenario(attr, grid, k))
                  for k in ("steady", "jump")}
        out[fam] = _curve_summary(ctx, grid, curves, vals)
    ages = alerts["age_years"].dropna()
    # age has no "healthy zero": the curve spans the observed range of alerted drives
    grid = np.linspace(float(ages.quantile(1 - q)), float(ages.quantile(q)), n)
    age_vals = {"age_years": grid, "power_on_hours": grid * 8760,
                "is_missing_smart_9": np.zeros_like(grid), "flag_poh_invalid": np.zeros_like(grid)}
    out["age"] = _curve_summary(ctx, grid, {"steady": ctx.expl.logit_ref
                                            + family_effect(ctx, "age", age_vals)}, ages)
    return out


def _curve_summary(ctx: Ctx, grid, curves: dict[str, np.ndarray], rug) -> dict[str, Any]:
    res = {"x": grid.tolist(), "rug": np.asarray(rug, dtype=float).round(3).tolist()}
    for k, y in curves.items():
        drops = np.minimum(np.diff(y), 0)
        res[k] = {"logit": y.tolist(), "monotone": bool((drops >= -1e-9).all()),
                  "largest_drop": float(-drops.min()) if len(drops) else 0.0,
                  "largest_drop_at": float(grid[int(np.argmin(drops)) + 1])
                  if len(drops) and drops.min() < -1e-9 else None,
                  "crosses_t_star_at": (float(grid[int(np.argmax(y >= ctx.t_star))])
                                        if (y >= ctx.t_star).any() else None)}
    return res


# ============================================================ missingness proxy
def reported_zero_shift(ctx: Ctx, attr: int) -> float:
    """Contribution change of a SMART family when a drive that does NOT report it is
    treated as reporting 0 (counter at 0, never above 0)."""
    fam = f"smart_{attr}"
    missing = {f"smart_{attr}_{s}": np.array([np.nan]) for s in
               ("raw", "log1p", "delta_1d", "delta_7d", "delta_30d", "max_7d",
                "days_since_first_nonzero")}
    missing[f"smart_{attr}_n_increase_days_30d"] = np.array([0.0])   # Gold: 0 when missing
    missing[f"is_missing_smart_{attr}"] = np.array([1.0])
    zero = smart_scenario(attr, np.array([0.0]), "steady")
    return float(family_effect(ctx, fam, zero)[0] - family_effect(ctx, fam, missing)[0])


def manufacturer_profile(ctx: Ctx, v: ValArrays, base_code: np.ndarray) -> dict[str, Any]:
    from drive_failure.modeling.replay import TP

    out = {}
    drive_manuf = pd.Series(v.manufacturer).groupby(v.drive).first()
    in_w = v.window.fails_in_window
    for m in sorted(np.unique(v.manufacturer)):
        rows = v.manufacturer == m
        c = v.contrib[rows].astype(np.float64)
        dmask = np.zeros(v.window.n_drives, dtype=bool)
        dmask[drive_manuf.index[drive_manuf == m].to_numpy()] = True
        fails = int((in_w & dmask).sum())
        out[m] = {
            "rows": int(rows.sum()),
            "mean_contribution": dict(zip(ctx.fam, c.mean(axis=0).tolist(), strict=True)),
            "mean_missing_flags": float(v.missing[rows].mean()),
            "mean_abs_total": float(np.abs(c).sum(axis=1).mean()),
            "missing_share_of_abs": float(np.abs(v.missing[rows]).mean()
                                          / np.abs(c).sum(axis=1).mean()),
            "mean_logit": float(v.logit[rows].mean()),
            "share_rows_above_t_star": float((v.logit[rows] >= ctx.t_star).mean()),
            "val_failures": fails,
            "val_recall": (int(((base_code == TP) & dmask).sum()) / fails) if fails else None,
        }
    return out


def missing_counterfactual_val(ctx: Ctx, v: ValArrays, shifts: dict[int, float],
                               raw_missing: dict[int, np.ndarray]) -> dict[str, Any]:
    """Val replay with SMART 187/188 'treated as reported zero' for drives missing them."""
    from drive_failure.modeling.replay import TP

    logit = v.logit.copy()
    for attr, shift in shifts.items():
        logit[raw_missing[attr]] += shift
    cost, code = replay_cost(ctx, v, logit)
    drive_manuf = pd.Series(v.manufacturer).groupby(v.drive).first()
    by = {}
    for m in sorted(np.unique(v.manufacturer)):
        dmask = np.zeros(v.window.n_drives, dtype=bool)
        dmask[drive_manuf.index[drive_manuf == m].to_numpy()] = True
        fails = int((v.window.fails_in_window & dmask).sum())
        by[m] = {"failures": fails,
                 "recall": (int(((code == TP) & dmask).sum()) / fails) if fails else None}
    return {"cost": cost, "by_manufacturer": by}


def missing_counterfactual_test(con, ctx: Ctx, shifts: dict[int, float]) -> dict[str, Any]:
    """Test 2025 replay with 187/188 treated as reported zero (D33). Uses the stored
    test predictions (score_raw = σ(logit)) and the Gold missing flags; t* is frozen."""
    from drive_failure.modeling.evaluate import load_window
    from drive_failure.modeling.replay import TP

    window = load_window(con, ctx.cfg, ctx.mcfg, "test")
    preds = data.predictions_relation(ctx.mcfg, ctx.rid, "test")
    # logit + shift >= t*  <=>  score_raw >= σ(t* − shift): no logs of 0 or 1 needed.
    shift_sql = " + ".join(f"CASE WHEN g.is_missing_smart_{a} THEN {s!r} ELSE 0 END"
                           for a, s in shifts.items())
    first, first_base = {}, {}
    for month in data.split_months(ctx.cfg, "test"):
        rows = con.execute(f"""
            SELECT p.serial_number,
                   min(p.date) FILTER (WHERE p.score_raw >= 1 / (1 + exp(-({ctx.t_star!r}
                                        - ({shift_sql}))))) AS cf_alert,
                   min(p.date) FILTER (WHERE p.score_raw >= 1 / (1 + exp(-{ctx.t_star!r})))
                                                                   AS base_alert
            FROM {preds} p
            JOIN {gold_rel(ctx.cfg, 'test', month)} g USING (serial_number, date)
            GROUP BY p.serial_number""").fetchall()
        for s, cf, b in rows:
            if cf is not None:
                first.setdefault(s, cf)
            if b is not None:
                first_base.setdefault(s, b)

    def to_alert(d: dict) -> np.ndarray:
        a = np.full(window.n_drives, NO_ALERT, dtype=np.int64)
        if d:
            a[window.drive_index(list(d))] = day_number(list(d.values()))
        return a

    alert, base_alert = to_alert(first), to_alert(first_base)
    stored = pd.read_parquet(data.model_paths(ctx.mcfg)["models"] / ctx.rid
                             / "test_outcomes.parquet")
    if not (stored["alert_day"].to_numpy() == base_alert).all():
        raise RuntimeError("score_raw >= σ(t*) does not reproduce the frozen 2025 alerts")
    L, H = int(ctx.mcfg["replay"]["min_lead_days"]), int(ctx.mcfg["replay"]["horizon_days"])
    code, cost, base = outcomes(window, alert, ctx.costs, L, H)
    from drive_failure.modeling.evaluate import _drive_attributes

    attrs = _drive_attributes(ctx.cfg, window)
    by = {}
    for m in sorted(attrs["manufacturer"].dropna().unique()):
        dmask = (attrs["manufacturer"] == m).to_numpy()
        fails = int((window.fails_in_window & dmask).sum())
        by[m] = {"failures": fails,
                 "recall": (int(((code == TP) & dmask).sum()) / fails) if fails else None,
                 "cost": float(cost[dmask].sum()), "baseline": float(base[dmask].sum())}
    return {"cost": float(cost.sum()), "baseline": float(base.sum()), "by_manufacturer": by}


# ======================================================================== global
def run_global(con, ctx: Ctx) -> dict[str, Any]:
    t0 = time.perf_counter()
    val_contributions(con, ctx)
    v = load_val_arrays(con, ctx)
    typer.echo(f"val rows {len(v.logit):,}, drives {v.window.n_drives:,}")

    # consistency with the frozen evaluation (t* reproduces the val alerts and cost)
    base_cost, base_code = replay_cost(ctx, v, v.logit)
    base_alert = first_alert_days(v.drive, v.day, v.logit, ctx.t_star, v.window.n_drives)
    run_dir = data.model_paths(ctx.mcfg)["models"] / ctx.rid
    stored = pd.read_parquet(run_dir / "val_outcomes.parquet")
    same_alerts = bool((stored["alert_day"].to_numpy() == base_alert).all())
    meta = json.loads((run_dir / "meta.json").read_text())
    base_prauc = pr_auc(ctx, v, v.logit)
    check = {"val_cost": base_cost, "val_cost_frozen": meta["val"]["cost"],
             "alerts_identical_to_frozen": same_alerts,
             "pr_auc": base_prauc, "pr_auc_frozen": meta["val_row_metrics"]["pr_auc"]}
    if not same_alerts or abs(base_cost - meta["val"]["cost"]) > 1e-6:
        raise RuntimeError(f"logit replay at t* does not reproduce the frozen val run: {check}")
    typer.echo(f"check: val cost ${base_cost:,.0f} = frozen; alerts identical; PR-AUC "
               f"{base_prauc:.6f} vs {meta['val_row_metrics']['pr_auc']:.6f}")

    # (a) mean |family contribution|: all rows and alert rows
    alert_rows = np.zeros(len(v.logit), dtype=bool)
    hit = np.flatnonzero(v.logit >= ctx.t_star)
    _, first = np.unique(v.drive[hit], return_index=True)
    alert_rows[hit[first]] = True
    view_a = {
        "all_rows": dict(zip(ctx.fam, np.abs(v.contrib).mean(axis=0).tolist(), strict=True)),
        "alert_rows": dict(zip(ctx.fam, np.abs(v.contrib[alert_rows]).mean(axis=0).tolist(),
                               strict=True)),
        "alert_rows_signed": dict(zip(ctx.fam, v.contrib[alert_rows].mean(axis=0).tolist(),
                                      strict=True)),
        "n_alert_rows": int(alert_rows.sum()),
    }
    perm = permutation_importance(ctx, v, base_cost, base_prauc)

    # effect curves on val alert rows (raw values)
    keys = pd.DataFrame({"serial_number": v.window.serials[v.drive[alert_rows]],
                         "date": pd.to_datetime(v.day[alert_rows], unit="D")})
    con.register("alert_keys", keys)
    alerts = explain_rows(con, ctx, "val", ["positive", "negative", "censored_removed",
                                            "censored_period_end"], 0.0, "alert_keys")
    curves = effect_curves(ctx, alerts)

    # missingness proxy
    shifts = {a: reported_zero_shift(ctx, a) for a in (187, 188)}
    v_missing = {187: v.missing_187, 188: v.missing_188}
    manuf = manufacturer_profile(ctx, v, base_code)
    cf_val = missing_counterfactual_val(ctx, v, shifts, v_missing)
    cf_test = missing_counterfactual_test(con, ctx, shifts)
    res = {
        "t_star": ctx.t_star, "check": check, "view_a": view_a, "permutation": perm,
        "effect_curves": curves, "reported_zero_shift": shifts,
        "manufacturer_profile_val": manuf,
        "missing_counterfactual": {"val": cf_val, "test": cf_test},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    res["ranks"] = ranks(ctx, res)
    ex.write_json(res, ctx.out / "global.json")
    return res


def ranks(ctx: Ctx, res: dict[str, Any]) -> dict[str, dict[str, int]]:
    def rank(scores: dict[str, float]) -> dict[str, int]:
        order = sorted(scores, key=lambda f: -scores[f])
        return {f: order.index(f) + 1 for f in scores}

    return {"abs_contribution_all": rank(res["view_a"]["all_rows"]),
            "abs_contribution_alerts": rank(res["view_a"]["alert_rows"]),
            "permutation_cost": rank({f: v["delta_cost_mean"]
                                      for f, v in res["permutation"].items()}),
            "permutation_pr_auc": rank({f: v["delta_pr_auc_mean"]
                                        for f, v in res["permutation"].items()})}


# ======================================================================== local
OUTCOME_KEYS = {1: "tp", 2: "early", 3: "fp", 4: "fn", 5: "too_late", 6: "neutral"}


def explain_frame(ctx: Ctx, df: pd.DataFrame) -> pd.DataFrame:
    """Per row: logit, final score, margin, family contributions, top-5 text lines,
    counterfactuals per actionable family (D32) and the card text."""
    ref = json.loads((ctx.out / "reference.json").read_text())
    X = ctx.enc.transform(df, list(ctx.model.columns), ctx.mcfg, oof=False)
    Z = ex.LinearExplainer.transform(ctx.model, X)
    logit = ctx.expl.logit(Z)
    C = ctx.expl.contributions(Z)
    fams = ex.families(ctx.mcfg)
    actionable = ctx.mcfg["explain"]["actionable"]
    top_n = int(ctx.mcfg["explain"]["top_families_in_card"])
    seen = set(ctx.enc.categories["model_clean"])
    rows = []
    for i in range(len(df)):
        r = df.iloc[i].to_dict()
        afr = float(X["model_train_afr"].iloc[i])
        order = np.argsort(-np.abs(C[i]))[:top_n]
        lines = [(ex.family_text(ctx.fam[k], fams[ctx.fam[k]], r, ref, afr,
                                 r.get("model_clean") in seen), float(C[i, k])) for k in order]
        cf, best = {}, None
        for fam in actionable:
            k = ctx.fam.index(fam)
            lam = ex.counterfactual_fraction(logit[i], ctx.t_star, C[i, k])
            if lam is None or logit[i] < ctx.t_star:
                cf[fam] = None
                continue
            head = fams[fam]["headline"]
            j = ctx.expl.names.index(head)
            z_new = Z[i, j] - lam * (Z[i, j] - ctx.expl.z_ref[j])
            value = ex.headline_value(ctx.model, head, z_new)
            cf[fam] = {"fraction": lam, "headline": head, "value": value}
            if best is None or lam < cf[best]["fraction"]:
                best = fam
        cf_text = (None if logit[i] < ctx.t_star else
                   ex.counterfactual_text(best, cf.get(best) if best else None,
                                          fams.get(best)))
        missing = [fams[f"smart_{a}"]["label"].split("(")[1].rstrip(")")
                   for a in (5, 187, 188, 197, 198) if r.get(f"is_missing_smart_{a}")]
        if r.get("is_missing_smart_9"):
            missing.append("SMART 9 (age)")
        rows.append({"logit": float(logit[i]), "lines": lines, "cf": cf, "cf_best": best,
                     "cf_text": cf_text, "not_available": missing,
                     **{f"c_{f}": float(C[i, k]) for k, f in enumerate(ctx.fam)}})
    out = pd.DataFrame(rows, index=df.index)
    out["score"] = ex.final_score(out["logit"], ctx.cal, ctx.sel["beta"])
    out["margin"] = out["logit"] - ctx.t_star
    return out


def card_dict(ctx: Ctx, r: pd.Series, kind: str) -> dict[str, Any]:
    return {"serial": r["serial_number"], "model": r["model_clean"],
            "age_years": None if pd.isna(r["age_years"]) else float(r["age_years"]),
            "date": pd.Timestamp(r["date"]).date().isoformat(), "kind": kind,
            "score": float(r["score"]), "tau": float(ctx.sel["tau"]), "outcome": r["outcome"],
            "days_to_failure": None if pd.isna(r["days_to_failure_outcome"])
            else int(r["days_to_failure_outcome"]),
            "lines": [tuple(x) for x in r["lines"]], "counterfactual": r["cf_text"],
            "not_available": list(r["not_available"]), "margin": float(r["margin"])}


def worked_case(df: pd.DataFrame, by: str, seed: int) -> pd.Series:
    """The median case by `by`; ties broken with a seeded shuffle (no cherry-picking)."""
    d = df.sample(frac=1.0, random_state=seed).sort_values(by, kind="stable")
    return d.iloc[(len(d) - 1) // 2]


def run_local(con, ctx: Ctx) -> dict[str, Any]:
    """Cards and counterfactuals for every 2025 alert and every missed failure. The
    explanations are cached; cards and worked cases are re-rendered from the cache."""
    t0 = time.perf_counter()
    files = [ctx.data_out / "test_alerts.parquet", ctx.data_out / "test_missed.parquet"]
    if not ctx.force and all(f.exists() for f in files):
        return render_local(ctx, *(pd.read_parquet(f) for f in files),
                            json.loads((ctx.out / "local.json").read_text())
                            ["missed_without_eligible_row"], t0)
    run_dir = data.model_paths(ctx.mcfg)["models"] / ctx.rid
    oc = pd.read_parquet(run_dir / "test_outcomes.parquet")
    oc["outcome_key"] = oc["outcome"].map(OUTCOME_KEYS)
    oc["date"] = pd.to_datetime(oc["alert_day"], unit="D")
    eligible = ", ".join(str_lit(s) for s in ctx.mcfg["replay"]["eligible_status"])

    # alerts: the row of the alert day
    alerts = oc[oc["alert_day"] >= 0][["serial_number", "date", "outcome_key",
                                       "first_failure_day", "alert_day"]]
    con.register("alert_keys", alerts[["serial_number", "date"]])
    a_rows = explain_rows(con, ctx, "test", ctx.mcfg["replay"]["eligible_status"], 0.0,
                          "alert_keys")
    a_rows["date"] = pd.to_datetime(a_rows["date"])
    a = a_rows.merge(alerts, on=["serial_number", "date"], how="inner")
    if len(a) != len(alerts):
        raise RuntimeError(f"{len(alerts)} alerts but {len(a)} Gold rows found")

    # missed failures: their last eligible day in 2025
    fn = oc[oc["outcome_key"] == "fn"][["serial_number", "outcome_key", "first_failure_day"]]
    con.register("fn_keys", fn[["serial_number"]])
    last = query(con, "model/38_last_eligible_day.sql", {
        "gold": gold_rel(ctx.cfg, "test"), "split": str_lit("test"), "statuses": eligible,
        "keys": "fn_keys"}).df()
    last["date"] = pd.to_datetime(last["date"])
    con.register("fn_day_keys", last)
    f_rows = explain_rows(con, ctx, "test", ctx.mcfg["replay"]["eligible_status"], 0.0,
                          "fn_day_keys")
    f_rows["date"] = pd.to_datetime(f_rows["date"])
    m = f_rows.merge(last, on=["serial_number", "date"]).merge(fn, on="serial_number")
    no_row = len(fn) - len(m)

    results = {}
    for name, df, kind, day_col in (("test_alerts", a, "alert", "alert_day"),
                                    ("test_missed", m, "missed", None)):
        e = explain_frame(ctx, df)
        df = pd.concat([df.reset_index(drop=True), e.reset_index(drop=True)], axis=1)
        df["outcome"] = df["outcome_key"]
        ref_day = (df[day_col] if day_col else day_number(df["date"]))
        df["days_to_failure_outcome"] = np.where(df["first_failure_day"] < 10**6,
                                                 df["first_failure_day"] - ref_day, np.nan)
        if kind == "alert" and (df["logit"] < ctx.t_star - 1e-9).any():
            raise RuntimeError("an alert row is below t*: the logit threshold is wrong")
        if kind == "missed" and (df["logit"] >= ctx.t_star).any():
            raise RuntimeError("a missed failure is above t* on its last day")
        keep = ["serial_number", "date", "outcome", "days_to_failure_outcome", "model_clean",
                "manufacturer", "age_years", "score", "logit", "margin",
                *[f"c_{f}" for f in ctx.fam], "cf_best"]
        out = df[keep].rename(columns={"days_to_failure_outcome": "days_to_failure"}).copy()
        out["t_star"] = ctx.t_star
        out["top_families"] = [json.dumps(x) for x in df["lines"]]
        out["counterfactuals"] = [json.dumps(x) for x in df["cf"]]
        out["not_available"] = [", ".join(x) for x in df["not_available"]]
        results[name] = out
    return render_local(ctx, results["test_alerts"], results["test_missed"], no_row, t0)


def render_local(ctx: Ctx, al: pd.DataFrame, missed: pd.DataFrame, no_row: int,
                 t0: float) -> dict[str, Any]:
    """Counterfactual text, cards and worked cases from the cached explanations."""
    fams = ex.families(ctx.mcfg)
    for df, kind in ((al, "alert"), (missed, "missed")):
        cfs = [json.loads(x) for x in df["counterfactuals"]]
        df["cf_text"] = [None if kind == "missed" else
                         ex.counterfactual_text(b if isinstance(b, str) else None,
                                                cf.get(b) if isinstance(b, str) else None,
                                                fams.get(b) if isinstance(b, str) else None)
                         for b, cf in zip(df["cf_best"], cfs, strict=True)]
        df["card"] = [ex.render_card({
            "serial": r["serial_number"], "model": r["model_clean"],
            "age_years": None if pd.isna(r["age_years"]) else float(r["age_years"]),
            "date": pd.Timestamp(r["date"]).date().isoformat(), "kind": kind,
            "score": float(r["score"]), "tau": float(ctx.sel["tau"]), "outcome": r["outcome"],
            "days_to_failure": None if pd.isna(r["days_to_failure"])
            else int(r["days_to_failure"]),
            "lines": [tuple(x) for x in json.loads(r["top_families"])],
            "counterfactual": r["cf_text"],
            "not_available": [x for x in r["not_available"].split(", ") if x],
            "margin": float(r["margin"])}) for _, r in df.iterrows()]
    al.to_parquet(ctx.data_out / "test_alerts.parquet", index=False)
    missed.to_parquet(ctx.data_out / "test_missed.parquet", index=False)

    seed = int(ctx.mcfg["explain"]["worked_cases"]["seed"])
    cases = {}
    for key in ("tp", "early", "fp"):
        r = worked_case(al[al["outcome"] == key], "score", seed)
        cases[key] = {"serial": r["serial_number"], "card": r["card"], "logit": r["logit"],
                      "contributions": {f: r[f"c_{f}"] for f in ctx.fam}}
    r = worked_case(missed, "margin", seed)
    cases["fn"] = {"serial": r["serial_number"], "card": r["card"], "logit": r["logit"],
                   "contributions": {f: r[f"c_{f}"] for f in ctx.fam}}

    def no_187_188(x: str) -> bool:
        return "SMART 187" in x or "SMART 188" in x

    summary = {
        "alerts": len(al), "alerts_by_outcome": al["outcome"].value_counts().to_dict(),
        "missed": len(missed), "missed_without_eligible_row": no_row,
        "cf_best_family": al["cf_best"].fillna("none").value_counts().to_dict(),
        "no_single_family_share": float(al["cf_best"].isna().mean()),
        "alert_margin_median": float(al["margin"].median()),
        "missed_margin_median": float(missed["margin"].median()),
        "missed_not_reporting_187_188": float(missed["not_available"].map(no_187_188).mean()),
        "alerts_not_reporting_187_188": float(al["not_available"].map(no_187_188).mean()),
        "worked_cases": cases, "logit_ref": ctx.expl.logit_ref, "t_star": ctx.t_star,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    ex.write_json(summary, ctx.out / "local.json")
    return summary

# ============================================== explanation sample (D29, D31)
def val_sample(con, ctx: Ctx) -> pd.DataFrame:
    """Fixed val sample for TreeSHAP and the stability refits: an md5 hash sample of
    eligible rows plus every val alert row of the frozen model (cached)."""
    f = ctx.data_out / "val_sample.parquet"
    if f.exists() and not ctx.force:
        return pd.read_parquet(f)
    run_dir = data.model_paths(ctx.mcfg)["models"] / ctx.rid
    oc = pd.read_parquet(run_dir / "val_outcomes.parquet")
    keys = oc[oc["alert_day"] >= 0][["serial_number"]].copy()
    keys["date"] = pd.to_datetime(oc.loc[oc["alert_day"] >= 0, "alert_day"], unit="D")
    con.register("val_alert_keys", keys)
    df = explain_rows(con, ctx, "val", ctx.mcfg["replay"]["eligible_status"],
                      float(ctx.mcfg["explain"]["sample"]["rate"]), "val_alert_keys")
    df["date"] = pd.to_datetime(df["date"])
    df["is_alert_row"] = df.set_index(["serial_number", "date"]).index.isin(
        keys.set_index(["serial_number", "date"]).index)
    df.to_parquet(f, index=False)
    return df


def rank_of(scores: dict[str, float]) -> dict[str, int]:
    order = sorted(scores, key=lambda f: -scores[f])
    return {f: order.index(f) + 1 for f in scores}


def spearman(a: dict[str, int], b: dict[str, int]) -> float:
    keys = sorted(set(a) & set(b))
    x = pd.Series([a[k] for k in keys]).rank().to_numpy()
    y = pd.Series([b[k] for k in keys]).rank().to_numpy()
    return float(np.corrcoef(x, y)[0, 1])


# ================================================================= stability (D31)
def _refit(model_spec: tuple, X: pd.DataFrame, y: np.ndarray, idx: np.ndarray):
    """One drive-level bootstrap refit of the selected LR (same features, C,
    preprocessing and encoders). Diagnostics only: never saved as a candidate."""
    from drive_failure.modeling.models import make_candidate

    candidate, params, mcfg, columns, enc = model_spec
    m = make_candidate(candidate, params, mcfg, columns, enc)
    return m.fit(X.iloc[idx], y[idx])


def high_value_effects(ctx: Ctx, curves: dict[str, Any]) -> dict[str, float]:
    """Net family effect at high values: the steady-scenario effect at the p99 of val
    alerts (end of the effect curve), relative to the healthy reference."""
    out = {}
    for attr in (5, 187, 188, 197, 198):
        top = np.array([curves[f"smart_{attr}"]["x"][-1]])
        out[f"smart_{attr}"] = float(family_effect(ctx, f"smart_{attr}",
                                                   smart_scenario(attr, top, "steady"))[0])
    age = curves["age"]["x"][-1]
    out["age"] = float(family_effect(ctx, "age", {
        "age_years": np.array([age]), "power_on_hours": np.array([age * 8760]),
        "is_missing_smart_9": np.zeros(1), "flag_poh_invalid": np.zeros(1)})[0])
    out["any_critical"] = float(family_effect(ctx, "any_critical", {
        "any_critical_gt0": np.ones(1), "n_critical_gt0": np.array([2.0])})[0])
    return out


def run_stability(con, ctx: Ctx) -> dict[str, Any]:
    from dataclasses import replace

    from joblib import Parallel, delayed

    t0 = time.perf_counter()
    st = ctx.mcfg["explain"]["stability"]
    g = json.loads((ctx.out / "global.json").read_text())
    S = val_sample(con, ctx)
    sample, _ = data.load_training_sample(ctx.mcfg)
    hold = sample["drive_bucket"].to_numpy() < int(ctx.mcfg["sample"]["es_holdout_pct"])
    sample = sample[~hold].reset_index(drop=True)
    cols = list(ctx.model.columns)
    X = ctx.enc.transform(sample, cols, ctx.mcfg, oof=True)
    y = sample["label_fail_30d"].to_numpy(dtype=np.int8)
    groups = sample.groupby("serial_number").indices
    serials = np.array(sorted(groups))
    rng = np.random.default_rng(int(st["seed"]))
    draws = [rng.choice(len(serials), size=len(serials), replace=True)
             for _ in range(int(st["resamples"]))]
    idx = [np.concatenate([groups[serials[d]] for d in draw]) for draw in draws]
    spec = (ctx.sel["candidate"], ctx.sel["params"], ctx.mcfg, cols, ctx.enc)
    typer.echo(f"stability: {len(idx)} refits on {len(serials):,} drives, "
               f"n_jobs={st['n_jobs']}")
    refits = Parallel(n_jobs=int(st["n_jobs"]), verbose=0)(
        delayed(_refit)(spec, X, y, i) for i in idx)
    del X

    def profile(model) -> tuple[dict[str, float], dict[str, float]]:
        expl = ex.LinearExplainer.from_model(model, ctx.mcfg)
        Z = ex.LinearExplainer.transform(model, ctx.enc.transform(S, cols, ctx.mcfg))
        expl.z_ref = Z[(S["label_status"] == "negative").to_numpy()].mean(axis=0)
        C = expl.contributions(Z)
        sub = replace(ctx, model=model, expl=expl)
        return (dict(zip(expl.family_keys, np.abs(C).mean(axis=0).tolist(), strict=True)),
                high_value_effects(sub, g["effect_curves"]))

    point_abs, point_high = profile(ctx.model)
    boot = [profile(m) for m in refits]
    fams = ctx.fam
    out = {"resamples": len(refits), "drives": len(serials), "sample_rows": len(S),
           "families": {}}
    point_rank = rank_of(point_abs)
    boot_ranks = [rank_of(a) for a, _ in boot]
    for f in fams:
        vals = np.array([a[f] for a, _ in boot])
        rks = np.array([r[f] for r in boot_ranks])
        entry = {"mean_abs_contribution": point_abs[f],
                 "mean_abs_ci": [float(np.quantile(vals, 0.025)),
                                 float(np.quantile(vals, 0.975))],
                 "rank": point_rank[f],
                 "rank_ci": [int(np.quantile(rks, 0.025)), int(np.quantile(rks, 0.975))]}
        if f in point_high:
            hv = np.array([h[f] for _, h in boot])
            sign = np.sign(point_high[f])
            entry.update(high_value_effect=point_high[f],
                         high_value_ci=[float(np.quantile(hv, 0.025)),
                                        float(np.quantile(hv, 0.975))],
                         sign_flip_share=float(np.mean(np.sign(hv) != sign)))
        span = entry["rank_ci"][1] - entry["rank_ci"][0]
        entry["unstable"] = bool(span > int(st["unstable_rank_span"])
                                 or entry.get("sign_flip_share", 0.0)
                                 > float(st["unstable_sign_flip_share"]))
        out["families"][f] = entry
    out["seconds"] = round(time.perf_counter() - t0, 1)
    ex.write_json(out, ctx.out / "stability.json")
    return out


# ========================================================== second opinion (D29)
def run_agreement(con, ctx: Ctx) -> dict[str, Any]:
    """LightGBM (A) TreeSHAP (booster.predict(pred_contrib=True)) vs the LR, by family."""
    from drive_failure.modeling.evaluate import best_run

    t0 = time.perf_counter()
    S = val_sample(con, ctx)
    m = best_run(ctx.mcfg, "lgbm_a")
    run_dir = data.model_paths(ctx.mcfg)["models"] / m["run_id"]
    lgbm = joblib.load(run_dir / "model.joblib")
    enc = joblib.load(run_dir / "encoders.joblib")
    XA = enc.transform(S, m["columns"], ctx.mcfg, oof=False)
    booster = lgbm.booster
    contrib = booster.predict(XA, pred_contrib=True, num_iteration=booster.best_iteration)
    raw = booster.predict(XA, raw_score=True, num_iteration=booster.best_iteration)
    sum_err = float(np.abs(contrib.sum(axis=1) - raw).max())
    fam_of = ex.column_family(ctx.mcfg, secondary=True)
    keys = list(ex.families(ctx.mcfg, secondary=True))
    M = np.zeros((len(m["columns"]), len(keys)))
    for j, c in enumerate(m["columns"]):
        M[j, keys.index(fam_of[c])] = 1.0
    G = contrib[:, :-1] @ M
    group_err = float(np.abs(G.sum(axis=1) + contrib[:, -1] - raw).max())
    alerts = S["is_alert_row"].to_numpy()

    # the LR on the same rows, against its healthy reference
    Z = ex.LinearExplainer.transform(ctx.model, ctx.enc.transform(S, list(ctx.model.columns),
                                                                  ctx.mcfg))
    C = ctx.expl.contributions(Z)
    lr_all = dict(zip(ctx.fam, np.abs(C).mean(axis=0).tolist(), strict=True))
    lr_alert = dict(zip(ctx.fam, np.abs(C[alerts]).mean(axis=0).tolist(), strict=True))
    gb_all = dict(zip(keys, np.abs(G).mean(axis=0).tolist(), strict=True))
    gb_alert = dict(zip(keys, np.abs(G[alerts]).mean(axis=0).tolist(), strict=True))
    common = ctx.fam
    r_lr, r_gb = rank_of(lr_all), rank_of({k: gb_all[k] for k in common})
    r_lr_a, r_gb_a = rank_of(lr_alert), rank_of({k: gb_alert[k] for k in common})
    disagree = sorted(common, key=lambda f: -abs(r_lr[f] - r_gb[f]))
    out = {
        "lgbm_run": m["run_id"], "rows": len(S), "alert_rows": int(alerts.sum()),
        "pred_contrib_sum_max_error": sum_err, "grouped_sum_max_error": group_err,
        "lr_mean_abs": lr_all, "lgbm_mean_abs": gb_all,
        "lr_mean_abs_alerts": lr_alert, "lgbm_mean_abs_alerts": gb_alert,
        "rank_lr": r_lr, "rank_lgbm": r_gb, "spearman_all_rows": spearman(r_lr, r_gb),
        "rank_lr_alerts": r_lr_a, "rank_lgbm_alerts": r_gb_a,
        "spearman_alert_rows": spearman(r_lr_a, r_gb_a),
        "disagreements": [{"family": f, "rank_lr": r_lr[f], "rank_lgbm": r_gb[f]}
                          for f in disagree if abs(r_lr[f] - r_gb[f]) >= 2],
        "secondary_rank_overall": rank_of(gb_all),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    ex.write_json(out, ctx.out / "agreement.json")
    return out


# ====================================================================== entry
def run_explain(cfg, mcfg, lin: ModelLineage, part: str, force: bool) -> None:
    with ex.frozen_files(frozen_paths(mcfg)):
        con = data.model_connect(cfg)
        ctx = load_ctx(cfg, mcfg, lin, force)
        lin.data["modeling"]["explain"] = {"run_id": ctx.rid, "part": part,
                                           "setup": setup(con, ctx)}
        typer.echo(f"t* = {ctx.t_star:.6f}, logit_ref = {ctx.expl.logit_ref:.4f}")
        if part in ("global", "all"):
            g = run_global(con, ctx)
            lin.data["modeling"]["explain"]["global"] = {"ranks": g["ranks"],
                                                         "check": g["check"]}
        if part in ("stability", "all"):
            st = run_stability(con, ctx)
            ag = run_agreement(con, ctx)
            lin.data["modeling"]["explain"]["stability"] = {
                f: {k: v[k] for k in ("rank", "rank_ci", "unstable")}
                for f, v in st["families"].items()}
            lin.data["modeling"]["explain"]["agreement"] = {
                k: ag[k] for k in ("spearman_all_rows", "spearman_alert_rows")}
        if part in ("local", "all"):
            loc = run_local(con, ctx)
            lin.data["modeling"]["explain"]["local"] = {
                k: loc[k] for k in ("alerts", "alerts_by_outcome", "missed")}
        con.close()
