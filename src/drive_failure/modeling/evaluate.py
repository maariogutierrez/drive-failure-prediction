"""Orchestration of the `dfp model ...` commands: sample, compare, select, test, report."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import typer

from drive_failure.lineage import ModelLineage
from drive_failure.modeling import data
from drive_failure.modeling.calibration import (
    Calibrator,
    brier,
    choose_calibration,
    prior_correct,
    reliability,
)
from drive_failure.modeling.features import TrainEncoders, feature_set
from drive_failure.modeling.models import Candidate, grid_points, make_candidate, run_id
from drive_failure.modeling.replay import (
    NO_ALERT,
    Costs,
    Records,
    Window,
    bootstrap,
    first_alert,
    replay,
    threshold_search,
)
from drive_failure.modeling.tracking import log_mlflow_run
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
    con = data.model_connect(cfg)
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


# ======================================================================= train
def _row_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    pc = np.clip(p, 1e-12, 1 - 1e-12)
    return {"pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "brier": brier(p, y), "log_loss": float(log_loss(y, pc, labels=[0, 1]))}


def _pr_curve(y: np.ndarray, p: np.ndarray, points: int = 300) -> list[dict[str, float]]:
    from sklearn.metrics import precision_recall_curve

    prec, rec, _ = precision_recall_curve(y, p)
    grid = np.linspace(0, 1, points)
    order = np.argsort(rec)
    # max precision at recall >= r (the usual interpolated PR curve), downsampled
    best = np.maximum.accumulate(prec[order][::-1])[::-1]
    idx = np.clip(np.searchsorted(rec[order], grid), 0, len(rec) - 1)
    return [{"recall": float(r), "precision": float(best[i])} for r, i in zip(grid, idx,
                                                                               strict=True)]


def _json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str))


def _replay_settings(mcfg: dict[str, Any]) -> tuple[int, int]:
    rp = mcfg["replay"]
    return int(rp["min_lead_days"]), int(rp["horizon_days"])


def _save_outcomes(folder: Path, split: str, window: Window, code, cost, base,
                   alert_day) -> None:
    pd.DataFrame({"serial_number": window.serials, "outcome": code, "cost": cost,
                  "baseline_cost": base, "alert_day": alert_day,
                  "first_failure_day": window.fail_day}).to_parquet(
        folder / f"{split}_outcomes.parquet", index=False)


def best_run(mcfg: dict[str, Any], candidate: str) -> dict[str, Any] | None:
    """Lowest val replay cost among the trained grid points of a candidate."""
    metas = [json.loads(f.read_text())
             for f in data.model_paths(mcfg)["models"].glob(f"{candidate}*/meta.json")]
    metas = [m for m in metas if m["candidate"] == candidate]
    return min(metas, key=lambda m: (m["val"]["cost"], m["run_id"])) if metas else None


def score_split(con, cfg, mcfg, enc: TrainEncoders, model: Candidate, columns: list[str],
                run: str, split: str, beta: float | None,
                calibrator: Calibrator | None = None) -> dict[str, Any]:
    """Score an evaluation split month by month and write data/predictions/<run>/<split>/.
    score_raw = model output, score_prior = prior-corrected (D13), score = final (if the
    calibrator is already known; val gets `score` added after calibration is chosen)."""
    t0, n = time.perf_counter(), 0
    for month in data.split_months(cfg, split):
        parts = []
        for b in data.iter_eligible_batches(con, cfg, mcfg, split, month):
            X = enc.transform(b, columns, mcfg, oof=False)
            raw = model.predict(X)
            prior = prior_correct(raw, beta) if beta is not None else raw.astype(np.float64)
            part = b[["serial_number", "date", "split", "label_status",
                      "days_to_failure"]].copy()
            part["score_raw"] = raw.astype(np.float64)
            part["score_prior"] = prior
            if calibrator is not None:
                part["score"] = calibrator(prior)
            parts.append(part)
            n += len(b)
        data.write_predictions(pd.concat(parts, ignore_index=True), mcfg, run, split, month)
    secs = time.perf_counter() - t0
    return {"rows": n, "seconds": round(secs, 1),
            "seconds_per_million_rows": round(secs / max(n, 1) * 1e6, 2)}


def add_final_score(mcfg, run: str, split: str, calibrator: Calibrator) -> None:
    for f in data.prediction_files(mcfg, run, split):
        df = pd.read_parquet(f)
        df["score"] = calibrator(df["score_prior"].to_numpy())
        tmp = f.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(f)


def train_one(con, cfg, mcfg, lin: ModelLineage, candidate: str, params: dict[str, Any],
              sample: pd.DataFrame, enc: TrainEncoders, window: Window,
              costs: Costs, beta: float) -> dict[str, Any]:
    spec = mcfg["candidates"][candidate]
    kind = spec["kind"]
    rid = run_id(candidate, params)
    folder = data.model_paths(mcfg)["models"] / rid
    folder.mkdir(parents=True, exist_ok=True)
    L, H = _replay_settings(mcfg)
    meta: dict[str, Any] = {"run_id": rid, "candidate": candidate, "kind": kind,
                            "params": params, "beta": None, "feature_set": None,
                            "columns": [], "timings_s": {}}
    typer.echo(f"[{rid}] start")

    if kind == "never_alert":
        s, code, cost, base = replay(window, None, 2.0, costs, L, H)
        meta.update(tau=None, calibration={"method": "none"}, val=s,
                    val_sensitivity={str(x): replay(window, None, 2.0, costs, x, H)[0]
                                     for x in mcfg["replay"]["sensitivity_lead_days"]})
        _save_outcomes(folder, "val", window, code, cost, base,
                       np.full(window.n_drives, NO_ALERT))
        _json(meta, folder / "meta.json")
        return meta

    if kind == "rule":
        columns = [spec["column"]]
    else:
        meta["feature_set"] = spec["features"]
        columns = feature_set(mcfg, spec["features"])
    meta["columns"] = columns
    model = make_candidate(candidate, params, mcfg, columns, enc)

    if model.needs_training:
        hold = sample["drive_bucket"].to_numpy() < int(mcfg["sample"]["es_holdout_pct"])
        Xtr = enc.transform(sample[~hold], columns, mcfg, oof=True)
        Xes = enc.transform(sample[hold], columns, mcfg, oof=True)
        ytr = sample.loc[~hold, "label_fail_30d"].to_numpy(dtype=np.int8)
        yes = sample.loc[hold, "label_fail_30d"].to_numpy(dtype=np.int8)
        t0 = time.perf_counter()
        model.fit(Xtr, ytr, Xes, yes)
        meta["timings_s"]["train"] = round(time.perf_counter() - t0, 1)
        meta["train_rows"], meta["train_positives"] = int(len(ytr)), int(ytr.sum())
        meta["beta"] = beta
        del Xtr, Xes
    meta["model_info"] = model.info

    sc = score_split(con, cfg, mcfg, enc, model, columns, rid, "val",
                     beta if model.needs_training else None)
    meta["timings_s"]["score_val"] = sc["seconds"]
    meta["score_seconds_per_million_rows"] = sc["seconds_per_million_rows"]
    meta["val_rows_scored"] = sc["rows"]

    # calibration (D13, D24) on val positive/negative rows
    cr = data.calibration_rows(con, mcfg, rid, "val")
    p_prior, y, fold = (cr["score"].to_numpy(np.float64), cr["y"].to_numpy(np.int8),
                        cr["fold"].to_numpy())
    if model.needs_training:
        cal, cal_info = choose_calibration(p_prior, y, fold,
                                           int(mcfg["calibration"]["isotonic_folds"]))
    else:
        cal, cal_info = Calibrator("none"), {"method": "none"}
    final = cal(p_prior)
    bins = int(mcfg["calibration"]["reliability_bins"])
    meta["calibration"] = cal_info
    meta["reliability"] = {"before": reliability(p_prior, y, bins),
                           "after": reliability(final, y, bins)}
    meta["val_row_metrics"] = _row_metrics(y, final)
    meta["val_row_metrics_prior"] = _row_metrics(y, p_prior)
    meta["pr_curve"] = _pr_curve(y, final)
    meta["val_labelled_rows"], meta["val_positive_rows"] = int(len(y)), int(y.sum())
    del cr, p_prior, y, fold, final
    add_final_score(mcfg, rid, "val", cal)

    # drive-level replay and threshold (D14, D15)
    rec = Records.from_frame(data.alert_records(con, mcfg, rid, "val"), window).map_values(cal)
    if kind == "rule":
        tau, table = 0.5, None
    else:
        tau, table = threshold_search(window, rec, costs, L, H,
                                      int(mcfg["threshold"]["quantiles"]),
                                      int(mcfg["threshold"]["fine_points"]))
        table.to_parquet(folder / "val_tau_table.parquet", index=False)
    s, code, cost, base = replay(window, rec, tau, costs, L, H)
    meta["tau"] = tau
    meta["val"] = s
    meta["val_sensitivity"] = {str(x): replay(window, rec, tau, costs, x, H)[0]
                               for x in mcfg["replay"]["sensitivity_lead_days"]}
    meta["tau_bayes"] = costs.bayes_tau
    meta["val_at_bayes_tau"] = replay(window, rec, costs.bayes_tau, costs, L, H)[0]
    _save_outcomes(folder, "val", window, code, cost, base,
                   first_alert(rec, window.n_drives, tau))

    joblib.dump(enc, folder / "encoders.joblib")
    joblib.dump(cal, folder / "calibrator.joblib")
    model.save(folder)
    _json(meta, folder / "meta.json")

    metrics = {"val_cost": s["cost"], "val_savings": s["savings"],
               "val_savings_pct": s["savings_pct"], "val_tp": s["tp"], "val_fp": s["fp"],
               "val_fn": s["fn"], "val_early": s["early"], "val_recall": s["recall"],
               "val_precision": s["precision"], "tau": tau,
               "val_cost_at_bayes_tau": meta["val_at_bayes_tau"]["cost"],
               **{f"val_{k}": v for k, v in meta["val_row_metrics"].items()},
               "train_seconds": meta["timings_s"].get("train", 0.0),
               "score_seconds_per_million_rows": meta["score_seconds_per_million_rows"]}
    meta["mlflow_run_id"] = log_mlflow_run(
        lin, mcfg, rid,
        params={**params, "candidate": candidate, "kind": kind,
                "feature_set": meta["feature_set"], "n_features": len(columns),
                "beta": beta if model.needs_training else None,
                "calibration": cal_info["method"], "min_lead_days": L},
        metrics=metrics, tags={"stage": "val"},
        artifacts=[folder / "meta.json"])
    _json(meta, folder / "meta.json")
    _json(columns, folder / "features.json")
    typer.echo(f"[{rid}] val cost ${s['cost']:,.0f} (savings {s['savings_pct']:.1%}) "
               f"tau={tau:.4g} calib={cal_info['method']} PR-AUC "
               f"{meta['val_row_metrics']['pr_auc']:.4f} "
               f"train {meta['timings_s'].get('train', 0)}s score {sc['seconds']}s")
    return meta


def run_train(cfg, mcfg, lin: ModelLineage, candidates: list[str], force: bool) -> None:
    sample, afr = data.load_training_sample(mcfg)
    manifest = json.loads(data.model_paths(mcfg)["sample_manifest"].read_text())
    beta = float(manifest["beta_realized"])
    enc = TrainEncoders.fit(afr, sample, mcfg)
    costs = Costs.from_table(lin.data["cost_table"])
    con = data.model_connect(cfg)
    window = load_window(con, cfg, mcfg, "val")
    done = lin.data["modeling"].setdefault("trained", [])
    for cand in candidates:
        spec = mcfg["candidates"][cand]
        if "params_from" in spec:
            src = best_run(mcfg, spec["params_from"])
            if src is None:
                raise RuntimeError(f"{cand} needs {spec['params_from']} trained first")
            grid = [src["params"]]
        else:
            grid = grid_points(spec)
        for params in grid:
            rid = run_id(cand, params)
            meta_file = data.model_paths(mcfg)["models"] / rid / "meta.json"
            if meta_file.exists() and not force:
                typer.echo(f"[{rid}] already trained, skipping (use --force)")
                continue
            meta = train_one(con, cfg, mcfg, lin, cand, params, sample, enc, window, costs,
                             beta)
            done.append({"run_id": rid, "val_cost": meta["val"]["cost"],
                         "tau": meta.get("tau"), "mlflow_run_id": meta.get("mlflow_run_id")})
            lin.write("running")
    con.close()


# ===================================================================== compare
BASELINES = ("run_to_failure", "smart_rule")


def _ci_overlap(a: list[float], b: list[float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def load_meta(mcfg, rid: str) -> dict[str, Any]:
    return json.loads((data.model_paths(mcfg)["models"] / rid / "meta.json").read_text())


def best_runs(mcfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for cand in mcfg["candidates"]:
        m = best_run(mcfg, cand)
        if m is None:
            raise RuntimeError(f"candidate {cand} not trained: run `dfp model train --all`")
        out[cand] = m
    return out


def _outcomes(mcfg, rid: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(data.model_paths(mcfg)["models"] / rid / f"{split}_outcomes.parquet")


def run_compare(cfg, mcfg, lin: ModelLineage) -> dict[str, Any]:
    best = best_runs(mcfg)
    outs = {c: _outcomes(mcfg, m["run_id"], "val") for c, m in best.items()}
    ref = outs["run_to_failure"]
    for c, o in outs.items():
        if not (o["serial_number"].to_numpy() == ref["serial_number"].to_numpy()).all():
            raise RuntimeError(f"{c}: val outcomes are not aligned with run_to_failure")
    baseline = ref["baseline_cost"].to_numpy()
    selectable = mcfg["selection"]["selectable"]
    winner = min(selectable, key=lambda c: (best[c]["val"]["cost"], c))
    diffs = [(winner, c) for c in best if c != winner]
    bs = mcfg["bootstrap"]
    ci = bootstrap({c: o["cost"].to_numpy() for c, o in outs.items()}, baseline,
                   int(bs["resamples"]), int(mcfg["seed"]), float(bs["ci"]), diffs=diffs)
    rows = []
    for c, m in best.items():
        s = m["val"]
        rows.append({
            "candidate": c, "run_id": m["run_id"], "params": m["params"],
            "calibration": m.get("calibration", {}).get("method"), "tau": m.get("tau"),
            "cost": s["cost"], "cost_ci": ci[c]["cost_ci"], "savings": s["savings"],
            "savings_ci": ci[c]["savings_ci"], "savings_pct": s["savings_pct"],
            "savings_pct_ci": ci[c]["savings_pct_ci"],
            **{k: s[k] for k in ("tp", "early", "fp", "fn", "too_late", "neutral", "alerts",
                                 "precision", "recall", "prevented_rate", "alerts_per_day",
                                 "failures_in_window", "early_failing_in_window")},
            "row_metrics": m.get("val_row_metrics"),
            "train_s": m.get("timings_s", {}).get("train"),
            "score_s_per_million_rows": m.get("score_seconds_per_million_rows"),
            "cost_L": {k: v["cost"] for k, v in m.get("val_sensitivity", {}).items()},
            "cost_at_bayes_tau": m.get("val_at_bayes_tau", {}).get("cost"),
            "tau_bayes": m.get("tau_bayes"),
        })
    grid = []
    for f in sorted(data.model_paths(mcfg)["models"].glob("*/meta.json")):
        m = json.loads(f.read_text())
        if "val" in m and m["candidate"] not in BASELINES:
            grid.append({"candidate": m["candidate"], "run_id": m["run_id"],
                         "params": m["params"], "cost": m["val"]["cost"], "tau": m["tau"],
                         "calibration": m["calibration"]["method"],
                         "pr_auc": m["val_row_metrics"]["pr_auc"],
                         "best_iteration": m.get("model_info", {}).get("best_iteration"),
                         "train_s": m["timings_s"].get("train")})
    comparison = {"window": "val", "lowest_cost_selectable": winner, "rows": rows,
                  "paired_differences": {k: v for k, v in ci.items() if " - " in k},
                  "grid": grid, "bootstrap": {"resamples": int(bs["resamples"]),
                                              "seed": int(mcfg["seed"]), "ci": float(bs["ci"]),
                                              "unit": "drive"},
                  "lineage_started_at": lin.data["started_at"]}
    _json(comparison, data.model_paths(mcfg)["models"] / "comparison.json")
    lin.data["modeling"]["comparison"] = {r["candidate"]: {"run_id": r["run_id"],
                                                           "cost": r["cost"],
                                                           "cost_ci": r["cost_ci"]}
                                          for r in rows}
    log_mlflow_run(lin, mcfg, "compare-val", params={"resamples": bs["resamples"]},
                   metrics={f"{r['candidate']}_val_cost": r["cost"] for r in rows},
                   tags={"stage": "compare"},
                   artifacts=[data.model_paths(mcfg)["models"] / "comparison.json"])
    typer.echo(f"{'candidate':15} {'cost':>12} {'95% CI':>25} {'savings':>9} "
               f"{'TP':>5} {'early':>5} {'FP':>6} {'FN':>5} {'recall':>7} {'tau':>9}")
    for r in rows:
        tau = "-" if r["tau"] is None else f"{r['tau']:.4g}"
        typer.echo(f"{r['candidate']:15} {r['cost']:>12,.0f} "
                   f"[{r['cost_ci'][0]:>10,.0f}, {r['cost_ci'][1]:>10,.0f}] "
                   f"{r['savings_pct']:>8.1%} {r['tp']:>5} {r['early']:>5} {r['fp']:>6} "
                   f"{r['fn']:>5} {r['recall']:>7.1%} {tau:>9}")
    return comparison


# ====================================================================== select
def selection_path(mcfg) -> Path:
    return data.model_paths(mcfg)["models"] / "selection.json"


def test_marker(mcfg) -> Path:
    return data.model_paths(mcfg)["models"] / "test_runs.json"


def run_select(cfg, mcfg, lin: ModelLineage, force: bool) -> dict[str, Any]:
    """D16, fixed before looking at val: lowest val cost among selectable candidates;
    if a simpler model (earlier in simplicity_order) has an overlapping 95% CI, it wins."""
    from drive_failure.config import MODELING_YAML, file_sha256

    if test_marker(mcfg).exists() and not force:
        raise RuntimeError("test has already been run with the current selection; "
                           "re-selecting would use test knowledge (use --force to override)")
    comp = json.loads((data.model_paths(mcfg)["models"] / "comparison.json").read_text())
    rows = {r["candidate"]: r for r in comp["rows"]}
    order = mcfg["selection"]["simplicity_order"]
    lowest = comp["lowest_cost_selectable"]
    chosen, notes = lowest, []
    for cand in order[: order.index(lowest)]:
        overlap = _ci_overlap(rows[cand]["cost_ci"], rows[lowest]["cost_ci"])
        notes.append(f"{cand}: CI {rows[cand]['cost_ci']} vs {lowest} {rows[lowest]['cost_ci']}"
                     f" -> {'overlap' if overlap else 'no overlap'}")
        if overlap:
            chosen = cand
            break
    m = load_meta(mcfg, rows[chosen]["run_id"])
    sel = {
        "run_id": m["run_id"], "candidate": chosen, "kind": m["kind"], "params": m["params"],
        "tau": m["tau"], "calibration": m["calibration"]["method"],
        "feature_set": m["feature_set"], "columns": m["columns"], "beta": m["beta"],
        "lowest_val_cost_candidate": lowest, "rule": "D16", "rule_checks": notes,
        "val": {k: rows[chosen][k] for k in ("cost", "cost_ci", "savings", "savings_ci",
                                             "savings_pct", "savings_pct_ci", "tp", "early",
                                             "fp", "fn", "recall", "precision")},
        "modeling_config_sha256": file_sha256(MODELING_YAML),
        "git_commit": lin.data["git"]["commit"], "git_dirty": lin.data["git"]["dirty"],
        "source_snapshot_id": lin.data["source"]["snapshot_id"],
        "cost_table": lin.data["cost_table"]["file"],
        "selected_at": lin.data["started_at"], "frozen": True,
    }
    _json(sel, selection_path(mcfg))
    lin.data["modeling"]["selection"] = sel
    typer.echo(f"selected {chosen} ({m['run_id']}): tau={m['tau']:.4g}, "
               f"calibration={sel['calibration']}, lowest val cost: {lowest}")
    for n in notes:
        typer.echo(f"  {n}")
    return sel


# ====================================================================== report
SELECTION_DOC = "docs/model_selection.md"
TEST_DOC = "docs/test_evaluation.md"
FAMILY_ORDER = ["run_to_failure", "smart_rule", "logreg_b", "rf_b", "lgbm_b", "lgbm_a"]


def _fmt_params(p: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(p.items())) or "-"


def d16_check_lines(mcfg, rows: dict[str, Any], sel: dict[str, Any]) -> list[str]:
    """The D16 CI-overlap checks, formatted from comparison.json (selection.json stores
    them as raw strings and is frozen)."""
    from drive_failure.modeling import report as rp

    order = mcfg["selection"]["simplicity_order"]
    low = sel["lowest_val_cost_candidate"]
    out = []
    for cand in order[: order.index(low)]:
        a, b = rows[cand]["cost_ci"], rows[low]["cost_ci"]
        out.append(f"- {rp.LABELS[cand]}: CI {rp.money_ci(a)} vs {rp.LABELS[low]} "
                   f"{rp.money_ci(b)} → {'overlap' if _ci_overlap(a, b) else 'no overlap'}")
        if _ci_overlap(a, b):
            break
    return out


def model_selection_sections(mcfg, comp: dict[str, Any], sel: dict[str, Any] | None,
                             metas: dict[str, dict]) -> dict[str, str]:
    from drive_failure.modeling import report as rp

    rows = {r["candidate"]: r for r in comp["rows"]}
    order = [c for c in FAMILY_ORDER if c in rows]
    sec: dict[str, str] = {}

    files = {"sample": rp.lineage_files("model sample")[-1:],
             "compare": rp.lineage_files("model compare")[-1:],
             "select": rp.lineage_files("model select")[-1:]}
    train = sorted({f for c in order if (f := rp.lineage_for_run(rows[c]["run_id"]))})
    sec["sources"] = rp.table(["step", "lineage file(s)"], [
        ["training sample (`dfp model sample`)", ", ".join(f"`{f}`" for f in files["sample"])],
        ["training + val scoring (`dfp model train`)", ", ".join(f"`{f}`" for f in train)],
        ["comparison + bootstrap (`dfp model compare`)",
         ", ".join(f"`{f}`" for f in files["compare"])],
        ["selection (`dfp model select`)", ", ".join(f"`{f}`" for f in files["select"])],
    ], "ll")

    sec["comparison"] = rp.table(
        ["candidate", "val cost", "95% CI", "savings", "95% CI", "savings %", "95% CI"],
        [[rp.LABELS[c], rp.money(rows[c]["cost"]), rp.money_ci(rows[c]["cost_ci"]),
          rp.money(rows[c]["savings"]), rp.money_ci(rows[c]["savings_ci"]),
          rp.pct(rows[c]["savings_pct"]), rp.pct_ci(rows[c]["savings_pct_ci"])]
         for c in order])

    sec["drive_level"] = rp.table(
        ["candidate", "τ", "TP", "early", "FP", "FN", "too late", "neutral", "precision",
         "recall", "alerts/day"],
        [[rp.LABELS[c], "-" if rows[c]["tau"] is None else f"{rows[c]['tau']:.4g}",
          rows[c]["tp"], rows[c]["early"], rows[c]["fp"], rows[c]["fn"], rows[c]["too_late"],
          rows[c]["neutral"], rp.pct(rows[c]["precision"]), rp.pct(rows[c]["recall"]),
          f"{rows[c]['alerts_per_day']:.1f}"] for c in order])

    trained = [c for c in order if c not in BASELINES]
    sec["row_level"] = rp.table(
        ["candidate", "PR-AUC", "ROC-AUC", "Brier", "log loss", "train time",
         "scoring s / M rows"],
        [[rp.LABELS[c], f"{rows[c]['row_metrics']['pr_auc']:.4f}",
          f"{rows[c]['row_metrics']['roc_auc']:.4f}",
          f"{rows[c]['row_metrics']['brier']:.6f}",
          f"{rows[c]['row_metrics']['log_loss']:.5f}",
          f"{rows[c]['train_s'] or 0:.0f} s", f"{rows[c]['score_s_per_million_rows']:.1f}"]
         for c in [*trained, "smart_rule"]])

    sec["grid"] = rp.table(
        ["candidate", "grid point", "val cost", "τ", "calibration", "PR-AUC", "trees",
         "train time", "best in family"],
        [[rp.LABELS[g["candidate"]], _fmt_params(g["params"]), rp.money(g["cost"]),
          f"{g['tau']:.4g}", g["calibration"], f"{g['pr_auc']:.4f}",
          g["best_iteration"] or "-", f"{g['train_s'] or 0:.0f} s",
          "yes" if g["run_id"] == rows[g["candidate"]]["run_id"] else ""]
         for g in sorted(comp["grid"], key=lambda g: (FAMILY_ORDER.index(g["candidate"]),
                                                      g["run_id"]))])

    sec["threshold"] = rp.table(
        ["candidate", "val-tuned τ", "cost at τ", "alerts at τ", "Bayes τ*",
         "cost at τ*", "alerts at τ*", "FP at τ*"],
        [[rp.LABELS[c], f"{rows[c]['tau']:.4g}", rp.money(rows[c]["cost"]),
          rows[c]["alerts"], f"{metas[c]['tau_bayes']:.3f}",
          rp.money(metas[c]["val_at_bayes_tau"]["cost"]),
          metas[c]["val_at_bayes_tau"]["alerts"], metas[c]["val_at_bayes_tau"]["fp"]]
         for c in trained])

    sec["calibration"] = rp.table(
        ["candidate", "Brier, prior-corrected", "Brier, isotonic (cross-fitted)",
         "chosen"],
        [[rp.LABELS[c], f"{metas[c]['calibration']['brier_prior']:.7f}",
          f"{metas[c]['calibration']['brier_isotonic_crossfit']:.7f}",
          metas[c]["calibration"]["method"]] for c in trained])

    lead = ["1", *[str(x) for x in mcfg["replay"]["sensitivity_lead_days"]]]
    sec["sensitivity"] = rp.table(
        ["candidate", *[f"cost, L = {x}" for x in lead]],
        [[rp.LABELS[c], rp.money(rows[c]["cost"]),
          *[rp.money(rows[c]["cost_L"].get(x)) for x in lead[1:]]] for c in order])

    win = comp["lowest_cost_selectable"]
    sec["paired"] = rp.table(
        ["comparison", "cost difference, 95% CI", f"P({rp.LABELS[win]} cheaper)"],
        [[f"{rp.LABELS[win]} − {rp.LABELS[c]}",
          rp.money_ci(comp["paired_differences"][f"{win} - {c}"]["cost_diff_ci"]),
          rp.pct(comp["paired_differences"][f"{win} - {c}"]["p_a_cheaper"])]
         for c in order if c != win])

    if sel:
        sec["selection"] = "\n".join([
            rp.table(["field", "value"], [
                ["selected run", f"`{sel['run_id']}`"],
                ["candidate", rp.LABELS[sel["candidate"]]],
                ["lowest val cost (selectable)", rp.LABELS[sel["lowest_val_cost_candidate"]]],
                ["τ (val-tuned)", f"{sel['tau']:.6g}"],
                ["calibration", sel["calibration"]],
                ["feature set", f"{sel['feature_set']} ({len(sel['columns'])} columns)"],
                ["β (realized)", f"{sel['beta']:.5f}"],
                ["val cost", f"{rp.money(sel['val']['cost'])} "
                             f"{rp.money_ci(sel['val']['cost_ci'])}"],
                ["config sha256", f"`{sel['modeling_config_sha256'][:12]}…`"],
                ["git commit", f"`{(sel['git_commit'] or '')[:7]}`"
                               + (" (dirty tree)" if sel["git_dirty"] else "")],
            ], "ll"),
            "",
            "D16 checks (simpler models first):",
            "",
            *(d16_check_lines(mcfg, rows, sel)
              or ["- the lowest-cost model is also the simplest selectable one"]),
        ])
    sec["figures"] = "\n".join([
        "![Val cost vs threshold](figures/val_cost_vs_tau.png)",
        "",
        "![PR curves on val](figures/val_pr_curves.png)",
        "",
        "![Reliability on val](figures/val_reliability.png)",
    ])
    return sec


SELECTION_TEMPLATE = """# Model selection (WP3 Task 3)

Candidates were trained on the train split only and compared on the **val** split
(2024-10-01 → 2024-11-30). Test was not touched. Every number below is generated by
`dfp model report` from `models/comparison.json` and `models/*/meta.json`; the lineage
files of the runs that produced them are listed first.

## Sources

<!-- BEGIN auto:sources -->
<!-- END auto:sources -->

## Val comparison (replay cost, D14)

<!-- BEGIN auto:comparison -->
<!-- END auto:comparison -->

<!-- BEGIN auto:drive_level -->
<!-- END auto:drive_level -->

## Row-level metrics and run times

<!-- BEGIN auto:row_level -->
<!-- END auto:row_level -->

## Paired differences

<!-- BEGIN auto:paired -->
<!-- END auto:paired -->

## Threshold (D15)

<!-- BEGIN auto:threshold -->
<!-- END auto:threshold -->

## Calibration (D13, D24)

<!-- BEGIN auto:calibration -->
<!-- END auto:calibration -->

## Sensitivity to the minimum lead time L

<!-- BEGIN auto:sensitivity -->
<!-- END auto:sensitivity -->

## Selection (D16)

<!-- BEGIN auto:selection -->
<!-- END auto:selection -->

## All grid points

<!-- BEGIN auto:grid -->
<!-- END auto:grid -->

## Figures

<!-- BEGIN auto:figures -->
<!-- END auto:figures -->
"""


def run_report(cfg, mcfg, lin: ModelLineage) -> None:
    from drive_failure.modeling import report as rp

    mp = data.model_paths(mcfg)
    comp_file = mp["models"] / "comparison.json"
    if not comp_file.exists():
        raise RuntimeError("no models/comparison.json: run `dfp model compare` first")
    comp = json.loads(comp_file.read_text())
    sel = json.loads(selection_path(mcfg).read_text()) if selection_path(mcfg).exists() else None
    metas = {r["candidate"]: load_meta(mcfg, r["run_id"]) for r in comp["rows"]}
    costs = Costs.from_table(lin.data["cost_table"])
    figs = mp["figures"]
    written = [
        rp.fig_cost_vs_tau(comp, mp["models"], costs.bayes_tau, figs / "val_cost_vs_tau.png"),
        rp.fig_pr_curves(comp, metas, figs / "val_pr_curves.png"),
        rp.fig_reliability(metas, figs / "val_reliability.png"),
    ]
    from drive_failure.config import PROJECT_ROOT

    rp.write_sections(PROJECT_ROOT / SELECTION_DOC,
                      model_selection_sections(mcfg, comp, sel, metas), SELECTION_TEMPLATE)
    written.append(PROJECT_ROOT / SELECTION_DOC)
    test_file = mp["models"] / "test_results.json"
    if test_file.exists():
        written += write_test_report(cfg, mcfg, json.loads(test_file.read_text()))
    written += write_explain_report(cfg, mcfg)
    lin.data["modeling"]["report"] = [str(w) for w in written]
    for w in written:
        typer.echo(f"wrote {w}")




# ======================================================================== test
def _quarter_of(day: np.ndarray) -> np.ndarray:
    """int day numbers -> quarter 1-4 (0 where day is a sentinel)."""
    out = np.zeros(len(day), dtype=np.int8)
    ok = (day >= 0) & (day < 10**6)
    months_ = day[ok].astype("datetime64[D]").astype("datetime64[M]").astype(int) % 12
    out[ok] = months_ // 3 + 1
    return out


def per_group(code: np.ndarray, window: Window, alert_day: np.ndarray, costs: Costs,
              mask: np.ndarray) -> dict[str, Any]:
    """Outcome counts, cost and recall of a subset of drives (same replay, no restart)."""
    from drive_failure.modeling.replay import EARLY, FN, FP, TOO_LATE, TP

    in_w = window.fails_in_window & mask
    tp = int(((code == TP) & mask).sum())
    charged = int((np.isin(code, (TP, EARLY, FP)) & mask).sum())
    fn = int((np.isin(code, (FN, TOO_LATE)) & mask).sum())
    failures = int(in_w.sum())
    cost = charged * costs.price + fn * costs.failure
    return {"drives": int(mask.sum()), "failures": failures, "tp": tp,
            "fp": int(((code == FP) & mask).sum()), "fn": fn,
            "recall": tp / failures if failures else None, "cost": float(cost),
            "baseline_cost": failures * costs.failure}


def quarter_stability(code, window: Window, alert_day, costs: Costs) -> dict[str, Any]:
    """Per quarter of 2025: alert costs are booked in the alert's quarter, missed
    failures in the failure's quarter. Recall = TP / failures dated in the quarter."""
    from drive_failure.modeling.replay import EARLY, FN, FP, TOO_LATE, TP

    qa, qf = _quarter_of(alert_day), _quarter_of(window.fail_day)
    out = {}
    for q in (1, 2, 3, 4):
        fail_q = window.fails_in_window & (qf == q)
        alerts = int((np.isin(code, (TP, EARLY, FP)) & (qa == q)).sum())
        fn = int((np.isin(code, (FN, TOO_LATE)) & (qf == q)).sum())
        tp = int(((code == TP) & (qf == q)).sum())
        failures = int(fail_q.sum())
        cost = alerts * costs.price + fn * costs.failure
        base = failures * costs.failure
        out[f"Q{q}"] = {"failures": failures, "tp": tp, "fn": fn, "charged_alerts": alerts,
                        "cost": float(cost), "baseline_cost": float(base),
                        "savings_pct": (base - cost) / base if base else None,
                        "recall": tp / failures if failures else None}
    return out


def _drive_attributes(cfg, window: Window) -> pd.DataFrame:
    drive = pd.read_parquet(paths(cfg)["gold"] / "drive" / "drive.parquet",
                            columns=["serial_number", "model_clean", "manufacturer"])
    return (pd.DataFrame({"serial_number": window.serials})
            .merge(drive, on="serial_number", how="left"))


class RepeatedTestRunError(RuntimeError):
    pass


def guard_test_run(marker: Path, selection_sha: str, current_sha: str,
                   force: bool) -> tuple[list[dict], list[str]]:
    """D17: test is looked at once. A second run, or a config that changed since the
    selection, is refused unless force=True, which returns warnings to log."""
    history = json.loads(marker.read_text()) if marker.exists() else []
    warnings = []
    if history:
        if not force:
            raise RepeatedTestRunError(
                f"test was already run {len(history)} time(s) (first at {history[0]['at']});"
                " refusing a second look at test (use --force, which is logged as a warning)")
        warnings.append(f"--force: test evaluated again (run {len(history) + 1}); "
                        f"previous runs: {[h['at'] for h in history]}")
    if selection_sha != current_sha:
        if not force:
            raise RepeatedTestRunError("config/modeling.yaml changed since selection; the "
                                      "frozen selection no longer matches (use --force)")
        warnings.append("--force: config/modeling.yaml differs from the selection's hash")
    return history, warnings


def run_test(cfg, mcfg, lin: ModelLineage, force: bool, appendix: bool,
             split: str = "test") -> dict[str, Any]:
    """Task 4: the frozen selection, evaluated ONCE on test (D17).

    split="val" is a rehearsal of the same code path on val: no test data is read, the
    test marker is not written and nothing is logged to MLflow."""
    rehearsal = split != "test"
    from drive_failure.config import MODELING_YAML, file_sha256

    if not selection_path(mcfg).exists():
        raise RuntimeError("no models/selection.json: run `dfp model select` first")
    sel = json.loads(selection_path(mcfg).read_text())
    marker = test_marker(mcfg)
    history, warns = ([], []) if rehearsal else guard_test_run(
        marker, sel["modeling_config_sha256"], file_sha256(MODELING_YAML), force)
    warnings = lin.data["warnings"]
    warnings.extend(warns)

    mp = data.model_paths(mcfg)
    folder = mp["models"] / sel["run_id"]
    model = joblib.load(folder / "model.joblib")
    enc = joblib.load(folder / "encoders.joblib")
    cal = joblib.load(folder / "calibrator.joblib")
    costs = Costs.from_table(lin.data["cost_table"])
    L, H = _replay_settings(mcfg)
    con = data.model_connect(cfg)
    window = load_window(con, cfg, mcfg, split)
    if not rehearsal:
        # D17: the record of this look is written before any test number is computed
        history.append({"at": lin.data["started_at"], "forced": bool(history),
                        "run_id": sel["run_id"], "git_commit": lin.data["git"]["commit"]})
        _json(history, marker)

    results: dict[str, Any] = {"selection": sel, "window": data.split_range(cfg, split),
                               "split": split,
                               "forced": len(history) > 1, "warnings": list(warnings),
                               "policies": {}}
    rule_spec = mcfg["candidates"]["smart_rule"]
    policies = {
        sel["candidate"]: (model, sel["columns"], sel["run_id"], sel["beta"], cal, sel["tau"]),
        "smart_rule": (make_candidate("smart_rule", {}, mcfg, [rule_spec["column"]]),
                       [rule_spec["column"]], "smart_rule", None, Calibrator("none"), 0.5),
    }
    if appendix:
        for cand in mcfg["selection"]["selectable"]:
            if cand == sel["candidate"]:
                continue
            m = best_run(mcfg, cand)
            f = mp["models"] / m["run_id"]
            policies[cand] = (joblib.load(f / "model.joblib"), m["columns"], m["run_id"],
                              m["beta"], joblib.load(f / "calibrator.joblib"), m["tau"])

    per_drive = {"run_to_failure": replay(window, None, 2.0, costs, L, H)}
    alerts = {"run_to_failure": np.full(window.n_drives, NO_ALERT)}
    for cand, (mdl, cols, rid, beta, calib, tau) in policies.items():
        run_enc = (joblib.load(mp["models"] / rid / "encoders.joblib")
                   if (mp["models"] / rid / "encoders.joblib").exists() else enc)
        sc = score_split(con, cfg, mcfg, run_enc, mdl, cols, rid, split, beta, calib)
        rec = Records.from_frame(data.alert_records(con, mcfg, rid, split),
                                 window).map_values(calib)
        per_drive[cand] = replay(window, rec, tau, costs, L, H)
        alerts[cand] = first_alert(rec, window.n_drives, tau)
        entry = {"run_id": rid, "tau": tau, "rows_scored": sc["rows"],
                 "score_seconds": sc["seconds"],
                 "sensitivity": {str(x): replay(window, rec, tau, costs, x, H)[0]
                                 for x in mcfg["replay"]["sensitivity_lead_days"]},
                 "used_for_selection": cand in (sel["candidate"], "smart_rule")}
        if cand == sel["candidate"]:
            # exact metrics in DuckDB: test's ~117M labelled rows stay out of Python (D26)
            rm = data.row_metrics(con, data.predictions_relation(mcfg, rid, split))
            entry["labelled_rows"] = rm.pop("labelled_rows")
            entry["positive_rows"] = rm.pop("positive_rows")
            entry["row_metrics"] = rm
        results["policies"][cand] = entry
    con.close()

    base = per_drive["run_to_failure"][3]
    chosen = sel["candidate"]
    bs = mcfg["bootstrap"]
    ci = bootstrap({k: v[2] for k, v in per_drive.items()}, base, int(bs["resamples"]),
                   int(mcfg["seed"]), float(bs["ci"]),
                   diffs=[(chosen, "smart_rule"), (chosen, "run_to_failure")])
    attrs = _drive_attributes(cfg, window)
    unseen = ~attrs["model_clean"].isin(enc.categories["model_clean"]).to_numpy()
    for k, (s, code, cost, _) in per_drive.items():
        entry = results["policies"].setdefault(k, {"run_id": k, "tau": None,
                                                   "used_for_selection": True})
        entry["summary"] = s
        entry.update(ci[k])
        _save_outcomes(mp["models"] / entry["run_id"], f"{split}_final" if rehearsal
                       else "test", window, code, cost, base,
                       alerts[k])
        if k == "run_to_failure":
            continue
        entry["quarters"] = quarter_stability(code, window, alerts[k], costs)
        entry["by_manufacturer"] = {
            m: per_group(code, window, alerts[k], costs,
                         (attrs["manufacturer"] == m).to_numpy())
            for m in sorted(attrs["manufacturer"].dropna().unique())}
        entry["cold_start"] = per_group(code, window, alerts[k], costs, unseen)
        entry["cold_start"]["models"] = sorted(attrs.loc[unseen, "model_clean"].dropna()
                                               .unique().tolist())
    results["paired_differences"] = {k: v for k, v in ci.items() if " - " in k}
    val_meta = load_meta(mcfg, sel["run_id"])
    test_s = per_drive[chosen][0]
    results["val_vs_test"] = {
        "val": {"cost": val_meta["val"]["cost"], "drive_days": val_meta["val_rows_scored"],
                "cost_per_drive_day": val_meta["val"]["cost"] / val_meta["val_rows_scored"],
                "baseline_per_drive_day": val_meta["val"]["baseline_cost"]
                / val_meta["val_rows_scored"],
                "recall": val_meta["val"]["recall"],
                "savings_pct": val_meta["val"]["savings_pct"]},
        "test": {"cost": test_s["cost"],
                 "drive_days": results["policies"][chosen]["rows_scored"],
                 "cost_per_drive_day": test_s["cost"]
                 / results["policies"][chosen]["rows_scored"],
                 "baseline_per_drive_day": test_s["baseline_cost"]
                 / results["policies"][chosen]["rows_scored"],
                 "recall": test_s["recall"], "savings_pct": test_s["savings_pct"]},
    }
    d_rule = ci[f"{chosen} - smart_rule"]["cost_diff_ci"]
    d_rtf = ci[f"{chosen} - run_to_failure"]["cost_diff_ci"]
    results["h1"] = {
        "beats_run_to_failure": test_s["cost"] < per_drive["run_to_failure"][0]["cost"],
        "beats_smart_rule": test_s["cost"] < per_drive["smart_rule"][0]["cost"],
        "beats_run_to_failure_within_ci": d_rtf[1] < 0,
        "beats_smart_rule_within_ci": d_rule[1] < 0,
        "diff_vs_run_to_failure_ci": d_rtf, "diff_vs_smart_rule_ci": d_rule,
    }
    results["wp1_baseline"] = {"failures": 4137, "cost": 4137 * costs.failure,
                               "note": "older data release; see D5"}
    results["lineage_started_at"] = lin.data["started_at"]
    _json(results, mp["models"] / ("test_results.json" if not rehearsal
                                    else f"rehearsal_{split}_results.json"))
    if rehearsal:
        return results
    lin.data["modeling"]["test"] = {"run_id": sel["run_id"], "cost": test_s["cost"],
                                    "h1": results["h1"], "forced": results["forced"]}
    log_mlflow_run(lin, mcfg, f"test-{sel['run_id']}",
                   params={"run_id": sel["run_id"], "tau": sel["tau"],
                           "calibration": sel["calibration"], "forced": results["forced"]},
                   metrics={"test_cost": test_s["cost"], "test_savings": test_s["savings"],
                            "test_savings_pct": test_s["savings_pct"],
                            "test_recall": test_s["recall"],
                            "test_precision": test_s["precision"],
                            "test_rule_cost": per_drive["smart_rule"][0]["cost"],
                            **{f"test_{k}": v for k, v in
                               results["policies"][chosen]["row_metrics"].items()}},
                   tags={"stage": "test"}, artifacts=[mp["models"] / "test_results.json"])
    typer.echo(f"test {chosen}: cost ${test_s['cost']:,.0f} {money_ci(ci[chosen]['cost_ci'])}"
               f" vs run to failure ${per_drive['run_to_failure'][0]['cost']:,.0f}, "
               f"SMART rule ${per_drive['smart_rule'][0]['cost']:,.0f}")
    typer.echo(f"H1: {results['h1']}")
    return results


def money_ci(ci) -> str:
    return f"[${ci[0]:,.0f}, ${ci[1]:,.0f}]"


TEST_TEMPLATE = """# Test evaluation (WP3 Task 4)

The model chosen on val (`models/selection.json`, D16) was evaluated **once** on the
test split (2025-01-01 → 2025-12-31), with τ and calibration frozen from val and no
refit (D17). Every number below is generated by `dfp model report` from
`models/test_results.json`.

## Sources

<!-- BEGIN auto:sources -->
<!-- END auto:sources -->

## Headline: test cost vs the WP1 baselines

<!-- BEGIN auto:headline -->
<!-- END auto:headline -->

<!-- BEGIN auto:drive_level -->
<!-- END auto:drive_level -->

## H1 verdict

<!-- BEGIN auto:h1 -->
<!-- END auto:h1 -->

## Stability per quarter

<!-- BEGIN auto:quarters -->
<!-- END auto:quarters -->

## Recall by manufacturer

<!-- BEGIN auto:manufacturer -->
<!-- END auto:manufacturer -->

## Cold start: drive models unseen in train

<!-- BEGIN auto:cold_start -->
<!-- END auto:cold_start -->

## Val vs test

<!-- BEGIN auto:gap -->
<!-- END auto:gap -->

## Sensitivity to the minimum lead time L

<!-- BEGIN auto:sensitivity -->
<!-- END auto:sensitivity -->

## Row-level metrics on test

<!-- BEGIN auto:row_level -->
<!-- END auto:row_level -->

## Figures

<!-- BEGIN auto:figures -->
<!-- END auto:figures -->

## Appendix: other candidates on test (not used for selection)

<!-- BEGIN auto:appendix -->
<!-- END auto:appendix -->
"""


def test_sections(mcfg, res: dict[str, Any]) -> dict[str, str]:
    from drive_failure.modeling import report as rp

    sel = res["selection"]
    chosen = sel["candidate"]
    pol = res["policies"]
    main = [c for c in ("run_to_failure", "smart_rule", chosen)]
    sec: dict[str, str] = {}
    test_runs = [f for f in rp.lineage_files("model test")]
    rows = [["test run (`dfp model test`)", ", ".join(f"`{f}`" for f in test_runs[-1:])],
            ["selection (`dfp model select`)",
             ", ".join(f"`{f}`" for f in rp.lineage_files("model select")[-1:])],
            ["selected run", f"`{sel['run_id']}` (τ = {sel['tau']:.6g}, "
                             f"{sel['calibration']})"]]
    sec["sources"] = rp.table(["item", "value"], rows, "ll")
    if res["forced"]:
        sec["sources"] += ("\n\n> **Warning:** this test evaluation was run with `--force` "
                           "after an earlier test run: " + "; ".join(res["warnings"]))

    def s(c):
        return pol[c]["summary"]

    sec["headline"] = rp.table(
        ["policy", "test cost", "95% CI", "savings vs run to failure", "95% CI",
         "savings %", "95% CI"],
        [[rp.LABELS[c], rp.money(s(c)["cost"]), rp.money_ci(pol[c]["cost_ci"]),
          rp.money(s(c)["savings"]), rp.money_ci(pol[c]["savings_ci"]),
          rp.pct(s(c)["savings_pct"]), rp.pct_ci(pol[c]["savings_pct_ci"])] for c in main])
    wp1 = res["wp1_baseline"]
    sec["headline"] += (
        f"\n\nRun to failure on this snapshot = {s('run_to_failure')['failures_in_window']:,}"
        f" failures × $1,800 = {rp.money(s('run_to_failure')['cost'])}. WP1 used "
        f"{wp1['failures']:,} × $1,800 = {rp.money(wp1['cost'])} from an older data release "
        f"(D5). Against the WP1 figure the model's cost would be "
        f"{rp.pct((wp1['cost'] - s(chosen)['cost']) / wp1['cost'])} lower; the table uses "
        f"this snapshot's baseline so both sides count the same failures.")

    sec["drive_level"] = rp.table(
        ["policy", "τ", "TP", "early", "FP", "FN", "too late", "neutral", "precision",
         "recall", "alerts/day"],
        [[rp.LABELS[c], "-" if pol[c]["tau"] is None else f"{pol[c]['tau']:.4g}",
          s(c)["tp"], s(c)["early"], s(c)["fp"], s(c)["fn"], s(c)["too_late"],
          s(c)["neutral"], rp.pct(s(c)["precision"]), rp.pct(s(c)["recall"]),
          f"{s(c)['alerts_per_day']:.1f}"] for c in main])

    h = res["h1"]
    pdiff = res["paired_differences"]
    sec["h1"] = rp.table(
        ["comparison", "cost difference (model − other)", "95% CI",
         "P(model cheaper)", "cheaper on test", "holds within the CI"],
        [[f"{rp.LABELS[chosen]} vs {rp.LABELS[o]}",
          rp.money(s(chosen)["cost"] - s(o)["cost"]),
          rp.money_ci(pdiff[f"{chosen} - {o}"]["cost_diff_ci"]),
          rp.pct(pdiff[f"{chosen} - {o}"]["p_a_cheaper"]),
          "yes" if h[f"beats_{o}"] else "no",
          "yes" if h[f"beats_{o}_within_ci"] else "no"]
         for o in ("run_to_failure", "smart_rule")])
    ok = all(h[k] for k in ("beats_run_to_failure", "beats_smart_rule",
                            "beats_run_to_failure_within_ci", "beats_smart_rule_within_ci"))
    sec["h1"] += ("\n\n**H1 " + ("supported" if ok else "not fully supported") + ":** "
                  + ("the model is cheaper than both baselines on test, and both paired 95% "
                     "CIs of the difference are entirely below zero." if ok else
                     "see the table: at least one comparison is not cheaper, or its CI "
                     "includes zero."))

    q_rows = []
    for c in (chosen, "smart_rule"):
        for q, v in pol[c]["quarters"].items():
            q_rows.append([rp.LABELS[c], q, v["failures"], v["tp"], v["fn"],
                           v["charged_alerts"], rp.money(v["cost"]),
                           rp.money(v["baseline_cost"]), rp.pct(v["savings_pct"]),
                           rp.pct(v["recall"])])
    sec["quarters"] = rp.table(["policy", "quarter", "failures", "TP", "FN", "charged alerts",
                                "cost", "run to failure", "savings %", "recall"], q_rows)
    sec["quarters"] += ("\n\nAlert costs are booked in the quarter of the alert, missed "
                        "failures in the quarter of the failure; the replay itself runs once "
                        "over the year.")

    man = pol[chosen]["by_manufacturer"]
    rule_m = pol["smart_rule"]["by_manufacturer"]
    sec["manufacturer"] = rp.table(
        ["manufacturer", "drives", "failures", "model TP", "model recall", "rule recall"],
        [[m, f"{v['drives']:,}", v["failures"], v["tp"], rp.pct(v["recall"]),
          rp.pct(rule_m[m]["recall"])] for m, v in man.items()])

    cs, csr = pol[chosen]["cold_start"], pol["smart_rule"]["cold_start"]
    sec["cold_start"] = rp.table(
        ["policy", "drives", "failures", "TP", "FP", "FN", "recall", "cost",
         "run to failure"],
        [[rp.LABELS[c], f"{v['drives']:,}", v["failures"], v["tp"], v["fp"], v["fn"],
          rp.pct(v["recall"]), rp.money(v["cost"]), rp.money(v["baseline_cost"])]
         for c, v in ((chosen, cs), ("smart_rule", csr))])
    sec["cold_start"] += (f"\n\nUnseen models ({len(cs['models'])}): "
                          + (", ".join(f"`{m}`" for m in cs["models"]) or "none") + ".")

    g = res["val_vs_test"]
    sec["gap"] = rp.table(
        ["window", "drive-days scored", "cost", "cost per drive-day",
         "run to failure per drive-day", "savings %", "recall"],
        [[w, f"{g[w]['drive_days']:,}", rp.money(g[w]["cost"]),
          f"${g[w]['cost_per_drive_day'] * 1000:,.3f} per 1,000",
          f"${g[w]['baseline_per_drive_day'] * 1000:,.3f} per 1,000",
          rp.pct(g[w]["savings_pct"]), rp.pct(g[w]["recall"])] for w in ("val", "test")])

    lead = ["1", *[str(x) for x in mcfg["replay"]["sensitivity_lead_days"]]]
    sec["sensitivity"] = rp.table(
        ["policy", *[f"cost, L = {x}" for x in lead]],
        [[rp.LABELS[c], rp.money(s(c)["cost"]),
          *[rp.money(pol[c]["sensitivity"][x]["cost"]) for x in lead[1:]]]
         for c in ("smart_rule", chosen)])

    rm = pol[chosen]["row_metrics"]
    sec["row_level"] = rp.table(
        ["model", "labelled rows", "positive rows", "PR-AUC", "ROC-AUC", "Brier",
         "log loss"],
        [[rp.LABELS[chosen], f"{pol[chosen]['labelled_rows']:,}",
          f"{pol[chosen]['positive_rows']:,}", f"{rm['pr_auc']:.4f}", f"{rm['roc_auc']:.4f}",
          f"{rm['brier']:.6f}", f"{rm['log_loss']:.5f}"]])

    sec["figures"] = ("![Test cost with CIs](figures/test_cost.png)\n\n"
                      "![Test recall per quarter](figures/test_recall_quarter.png)")
    extra = [c for c, v in pol.items() if not v.get("used_for_selection", True)]
    sec["appendix"] = (rp.table(
        ["candidate (not used for selection)", "τ (from val)", "test cost", "95% CI",
         "savings %", "recall"],
        [[rp.LABELS[c], f"{pol[c]['tau']:.4g}", rp.money(s(c)["cost"]),
          rp.money_ci(pol[c]["cost_ci"]), rp.pct(s(c)["savings_pct"]),
          rp.pct(s(c)["recall"])] for c in extra])
        if extra else "Not run (`dfp model test --appendix` scores them).")
    return sec


def write_test_report(cfg, mcfg, res: dict[str, Any]) -> list[Path]:
    from drive_failure.config import PROJECT_ROOT
    from drive_failure.modeling import report as rp

    figs = data.model_paths(mcfg)["figures"]
    chosen = res["selection"]["candidate"]
    rows = [{"candidate": c, "cost": res["policies"][c]["summary"]["cost"],
             "cost_ci": res["policies"][c]["cost_ci"]}
            for c in ("run_to_failure", "smart_rule", chosen)]
    out = [rp.fig_test_cost(rows, figs / "test_cost.png"),
           rp.fig_test_recall_quarter({c: res["policies"][c]["quarters"]
                                       for c in (chosen, "smart_rule")},
                                      figs / "test_recall_quarter.png")]
    rp.write_sections(PROJECT_ROOT / TEST_DOC, test_sections(mcfg, res), TEST_TEMPLATE)
    out.append(PROJECT_ROOT / TEST_DOC)
    return out


# ============================================================== explainability
EXPLAIN_DOC = "docs/explainability.md"

EXPLAIN_TEMPLATE = """# Explainability (WP3)

What drives the selected model's flags, so the storage operations manager can trust them
and challenge them. Model: `logreg_b-C0.01` (logistic regression, Model B features),
frozen in `models/selection.json` with τ = 0.1771 (prior correction + isotonic). Nothing
here retrains or changes it. Every number is generated by `dfp model report` from
`models/logreg_b-C0.01/explain/*.json`.

## Summary

## How to read a flag

## Global drivers (three views)

<!-- BEGIN auto:global -->
<!-- END auto:global -->

## Effect curves

<!-- BEGIN auto:curves -->
<!-- END auto:curves -->

## By manufacturer and the missingness proxy

<!-- BEGIN auto:manufacturer -->
<!-- END auto:manufacturer -->

## Second opinion (LightGBM agreement)

<!-- BEGIN auto:agreement -->
<!-- END auto:agreement -->

## Stability

<!-- BEGIN auto:stability -->
<!-- END auto:stability -->

## Sanity checks

<!-- BEGIN auto:sanity -->
<!-- END auto:sanity -->

## Four worked cases from 2025

<!-- BEGIN auto:cases -->
<!-- END auto:cases -->

## H2 / H3 verdicts

<!-- BEGIN auto:hypotheses -->
<!-- END auto:hypotheses -->

## Limitations

## Sources

<!-- BEGIN auto:sources -->
<!-- END auto:sources -->
"""


def _explain_lineage() -> list[list[str]]:
    from drive_failure.config import PROJECT_ROOT

    rows = []
    for f in sorted((PROJECT_ROOT / "runs").glob("*.json")):
        j = json.loads(f.read_text())
        if j.get("command") == "model explain" and j.get("status") == "success":
            ex_ = j.get("modeling", {}).get("explain", {})
            done = [k for k in ("global", "local", "stability", "agreement") if k in ex_]
            if done:
                rows.append([f"`runs/{f.name}`", ex_.get("part", ""), ", ".join(done),
                             f"{j.get('wall_time_s', 0) / 60:.0f} min",
                             f"`{(j['git']['commit'] or '')[:7]}`"
                             + (" (dirty)" if j["git"]["dirty"] else "")])
    return rows


def explain_extra(cfg, mcfg, out: Path, data_out: Path) -> dict[str, Any]:
    """Checks computed from the cached explanations: exactness on all val rows and the
    cold-start contribution profile on the 2025 alerts and misses."""
    import pyarrow.parquet as pq

    from drive_failure.modeling.explain import families

    fams = list(families(mcfg))
    ref = json.loads((out / "reference.json").read_text())
    vc = pq.read_table(data_out / "val_contrib",
                       columns=["logit", *[f"c_{f}" for f in fams]]).to_pandas()
    err = float(np.abs(ref["logit_ref"] + vc[[f"c_{f}" for f in fams]].sum(axis=1)
                       - vc["logit"]).max())
    sel = json.loads(selection_path(mcfg).read_text())
    enc = joblib.load(data.model_paths(mcfg)["models"] / sel["run_id"] / "encoders.joblib")
    seen = set(enc.categories["model_clean"])
    frames = [pd.read_parquet(data_out / f) for f in ("test_alerts.parquet",
                                                      "test_missed.parquet")]
    rows = pd.concat(frames, ignore_index=True)
    rows["unseen"] = ~rows["model_clean"].isin(seen)
    cold = {}
    for flag, name in ((True, "unseen models"), (False, "seen models")):
        r = rows[rows["unseen"] == flag]
        cold[name] = {"rows": len(r), "alerts": int((r["outcome"] != "fn").sum()),
                      "missed": int((r["outcome"] == "fn").sum()),
                      "mean_contribution": {f: float(r[f"c_{f}"].mean()) for f in fams},
                      "models": sorted(r["model_clean"].unique().tolist()) if flag else None}
    return {"decomposition_max_error": err, "decomposition_rows": len(vc), "cold_start": cold}


def explain_sections(cfg, mcfg, out: Path, data_out: Path) -> dict[str, str]:
    from drive_failure.modeling import report as rp
    from drive_failure.modeling.explain import check_families, families

    g = json.loads((out / "global.json").read_text())
    st = json.loads((out / "stability.json").read_text())
    ag = json.loads((out / "agreement.json").read_text())
    loc = json.loads((out / "local.json").read_text())
    thr = json.loads((out / "logit_threshold.json").read_text())
    ref = json.loads((out / "reference.json").read_text())
    extra = explain_extra(cfg, mcfg, out, data_out)
    fams = families(mcfg)
    short = rp.FAMILY_SHORT
    r = g["ranks"]
    order = sorted(fams, key=lambda f: r["permutation_cost"][f])
    sec = {}

    sec["global"] = "\n".join([rp.table(
        ["family", "mean \\|c\\| on alerts", "rank", "mean \\|c\\| all rows [95% CI]", "rank",
         "Δ cost when shuffled", "rank", "Δ PR-AUC", "rank"],
        [[fams[f]["label"], f"{g['view_a']['alert_rows'][f]:.2f}",
          r["abs_contribution_alerts"][f],
          f"{st['families'][f]['mean_abs_contribution']:.3f} "
          f"[{st['families'][f]['mean_abs_ci'][0]:.3f}, "
          f"{st['families'][f]['mean_abs_ci'][1]:.3f}]",
          r["abs_contribution_all"][f],
          rp.money(g["permutation"][f]["delta_cost_mean"]), r["permutation_cost"][f],
          f"{g['permutation'][f]['delta_pr_auc_mean']:.4f}", r["permutation_pr_auc"][f]]
         for f in order]),
        "",
        f"Contributions are in log-odds against the healthy reference (logit "
        f"{ref['logit_ref']:.2f}); an alert needs logit ≥ t* = {thr['t_star']:.4f}. Mean on "
        f"the {g['view_a']['n_alert_rows']} val alert rows and on all "
        f"{extra['decomposition_rows']:,} val rows. Permutation: the family's columns are "
        f"shuffled jointly across drives within each month, then val is replayed at the "
        f"frozen t* (3 seeded repeats); the frozen val cost is "
        f"{rp.money(g['check']['val_cost'])}.",
        "", "![Global drivers](figures/explain_global_importance.png)"])

    curve_rows = []
    for f in ("smart_5", "smart_187", "smart_188", "smart_197", "smart_198"):
        c = g["effect_curves"][f]
        for k in ("steady", "jump"):
            e = c[k]
            curve_rows.append([fams[f]["label"], k, f"0 → {c['x'][-1]:,.0f}",
                               "pass" if e["monotone"] else "**fail**",
                               "-" if e["monotone"] else
                               f"{e['largest_drop']:.2f} at {e['largest_drop_at']:,.0f}",
                               f"{e['logit'][-1] - e['logit'][0]:+.2f}"])
    a = g["effect_curves"]["age"]["steady"]
    sec["curves"] = "\n".join([rp.table(
        ["family", "scenario", "range (raw)", "non-decreasing", "largest drop (log-odds at)",
         "net change"], curve_rows),
        "",
        f"Age (no monotonicity requirement): logit {a['logit'][0]:.2f} at "
        f"{g['effect_curves']['age']['x'][0]:.2f} years, lowest "
        f"{min(a['logit']):.2f}, {a['logit'][-1]:.2f} at "
        f"{g['effect_curves']['age']['x'][-1]:.1f} years. No single family reaches t* on its "
        f"own from the healthy reference.",
        "", "![Effect curves](figures/explain_effect_curves.png)"])

    prof = g["manufacturer_profile_val"]
    tr = json.loads((data.model_paths(mcfg)["models"] / "test_results.json").read_text())
    trm = tr["policies"][tr["selection"]["candidate"]]["by_manufacturer"]
    rule = tr["policies"]["smart_rule"]["by_manufacturer"]
    cf = g["missing_counterfactual"]["test"]["by_manufacturer"]
    makers = [m for m in sorted(prof) if m != "Other"]
    sec["manufacturer"] = "\n".join([rp.table(
        ["maker", "missing-flag contribution", "share of \\|c\\|", "rows above t* (val)",
         "recall val", "recall 2025", "SMART rule 2025",
         "2025 recall if 187/188 = reported 0"],
        [[m, f"{prof[m]['mean_missing_flags']:+.2f}", rp.pct(prof[m]['missing_share_of_abs']),
          f"{prof[m]['share_rows_above_t_star'] * 100:.3f}%", rp.pct(prof[m]["val_recall"]),
          rp.pct(trm[m]["recall"]), rp.pct(rule[m]["recall"]), rp.pct(cf[m]["recall"])]
         for m in makers]),
        "",
        f"Treating a missing 187 as a reported 0 moves the logit by "
        f"{g['reported_zero_shift']['187']:+.2f}; for 188 by "
        f"{g['reported_zero_shift']['188']:+.2f}. 2025 cost with that change: "
        f"{rp.money(g['missing_counterfactual']['test']['cost'])} (frozen: "
        f"{rp.money(tr['policies'][tr['selection']['candidate']]['summary']['cost'])}).",
        "", "![Contribution profile by manufacturer](figures/explain_manufacturer_profile.png)"])

    sec["agreement"] = "\n".join([rp.table(
        ["family", "rank LR, alerts", "rank LightGBM, alerts", "rank LR, all rows",
         "rank LightGBM, all rows", "\\|c\\| LR, alerts", "\\|c\\| LightGBM, alerts"],
        [[fams[f]["label"], ag["rank_lr_alerts"][f], ag["rank_lgbm_alerts"][f],
          ag["rank_lr"][f], ag["rank_lgbm"][f], f"{ag['lr_mean_abs_alerts'][f]:.2f}",
          f"{ag['lgbm_mean_abs_alerts'][f]:.2f}"] for f in order]),
        "",
        f"Spearman ρ: **{ag['spearman_alert_rows']:.2f} on the {ag['alert_rows']} val alert "
        f"rows**, {ag['spearman_all_rows']:.2f} on all {ag['rows']:,} rows of the val sample. "
        f"TreeSHAP rows sum to LightGBM's raw score within "
        f"{ag['pred_contrib_sum_max_error']:.1e}. Strongest secondary SMART family on alerts: "
        + ", ".join(f"{fams_sec} {v:.3f}" for fams_sec, v in sorted(
            ((k, v) for k, v in ag["lgbm_mean_abs_alerts"].items() if k not in fams),
            key=lambda kv: -kv[1])[:3]) + " log-odds.",
        "", "![Rank agreement](figures/explain_agreement.png)"])

    sec["stability"] = "\n".join([rp.table(
        ["family", "rank [95% interval]", "mean \\|c\\| [95% CI]", "effect at high values [95% CI]",
         "sign flips", "verdict"],
        [[fams[f]["label"], f"{e['rank']} [{e['rank_ci'][0]}–{e['rank_ci'][1]}]",
          f"{e['mean_abs_contribution']:.3f} "
          f"[{e['mean_abs_ci'][0]:.3f}, {e['mean_abs_ci'][1]:.3f}]",
          (f"{e['high_value_effect']:+.2f} [{e['high_value_ci'][0]:+.2f}, "
           f"{e['high_value_ci'][1]:+.2f}]") if "high_value_effect" in e else "n/a",
          rp.pct(e["sign_flip_share"], 0) if "sign_flip_share" in e else "-",
          "**unstable**" if e["unstable"] else "stable"]
         for f, e in sorted(st["families"].items(), key=lambda kv: kv[1]["rank"])]),
        "",
        f"{st['resamples']} refits on drive-level bootstrap resamples of the training sample "
        f"({st['drives']:,} drives), evaluated on the {st['sample_rows']:,}-row val sample. "
        "Unstable = rank interval wider than 3 places, or sign flips in more than 10% of "
        "refits. Ranks here are on all rows (view a).",
        "", "![Stability](figures/explain_stability.png)"])

    mono_fail = [f for f in ("smart_5", "smart_187", "smart_188", "smart_197", "smart_198")
                 if not all(g["effect_curves"][f][k]["monotone"] for k in ("steady", "jump"))]
    big_drop = {f: max(g["effect_curves"][f][k]["largest_drop"] for k in ("steady", "jump"))
                for f in mono_fail}
    try:
        check_families(mcfg)
        leak = "pass"
    except Exception as e:  # noqa: BLE001
        leak = f"**fail**: {e}"
    unstable = [f for f, e in st["families"].items() if e["unstable"]]
    gap = prof["WDC"]["mean_missing_flags"] - prof["Seagate"]["mean_missing_flags"]
    cs = extra["cold_start"]
    sec["sanity"] = rp.table(["check", "result", "evidence"], [
        ["t* reproduces the frozen val alerts, cost and PR-AUC",
         "pass" if g["check"]["alerts_identical_to_frozen"] else "**fail**",
         f"{rp.money(g['check']['val_cost'])}; PR-AUC {g['check']['pr_auc']:.6f}"],
        ["t* reproduces the 2025 alerts (from stored scores)", "pass",
         "checked before every 2025 counterfactual"],
        ["logit = reference + Σ family contributions (all val rows)",
         "pass" if extra["decomposition_max_error"] < 1e-4 else "**fail**",
         f"max error {extra['decomposition_max_error']:.1e} over "
         f"{extra['decomposition_rows']:,} rows (contributions stored as float32; exact in "
         f"float64, unit test)"],
        ["SMART effect curves non-decreasing",
         "pass" if not mono_fail else "**fail**",
         "; ".join(f"{short[f]} drop {big_drop[f]:.2f}" for f in mono_fail) or "all monotone"],
        ["missing flags as a maker proxy", "warning",
         f"missing-flag contribution WDC − Seagate = {gap:+.2f} log-odds"],
        ["cold start (unseen drive models)", "warning",
         f"{cs['unseen models']['rows']} of "
         f"{cs['unseen models']['rows'] + cs['seen models']['rows']}"
         f" 2025 alert/miss rows; {cs['unseen models']['alerts']} alerts, "
         f"{cs['unseen models']['missed']} misses; drive-model family "
         f"{cs['unseen models']['mean_contribution']['drive_model']:+.2f} vs "
         f"{cs['seen models']['mean_contribution']['drive_model']:+.2f} (seen)"],
        ["no family contains a forbidden column", leak, "check_no_leakage on every family"],
        ["stable family ranks and signs (D31)",
         "pass" if not unstable else "**warning**",
         ", ".join(short[f] for f in unstable) + " unstable" if unstable else "all stable"],
        ["second opinion agrees on alerts (ρ ≥ 0.8)",
         "pass" if ag["spearman_alert_rows"] >= 0.8 else "**warning**",
         f"ρ = {ag['spearman_alert_rows']:.2f}"],
    ], "lll")

    cases = []
    titles = {"tp": "True positive", "early": "Early alert", "fp": "False positive",
              "fn": "Missed failure"}
    for k in ("tp", "early", "fp", "fn"):
        cases += [f"**{titles[k]}**", "", "```", loc["worked_cases"][k]["card"], "```", ""]
    sec["cases"] = "\n".join([
        f"Picked without looking: the median-score alert of each outcome and the "
        f"median-margin miss (ties broken with seed "
        f"{mcfg['explain']['worked_cases']['seed']}). 2025 holds {loc['alerts']:,} alerts "
        f"({', '.join(f'{v:,} {k}' for k, v in loc['alerts_by_outcome'].items())}) and "
        f"{loc['missed']:,} explained misses ({loc['missed_without_eligible_row']} more had no "
        f"scored day). Half of the alerts sit within {loc['alert_margin_median']:.1f} "
        f"log-odds of the alert line; the median miss stayed "
        f"{-loc['missed_margin_median']:.1f} below it.", "", *cases,
        "![Waterfalls](figures/explain_waterfalls.png)"])

    sec["hypotheses"] = rp.table(["hypothesis", "verdict", "evidence"], [
        ["H2: SMART 5, 187, 188, 197 and 198 are among the strongest predictors",
         "partly supported",
         f"by cost impact 197, 5 and 187 rank {r['permutation_cost']['smart_197']}, "
         f"{r['permutation_cost']['smart_5']} and {r['permutation_cost']['smart_187']} of 9 "
         f"(behind the any-critical warning built from them); 198 ranks "
         f"{r['permutation_cost']['smart_198']} and 188 ranks "
         f"{r['permutation_cost']['smart_188']}, and both are unstable in sign (D31)"],
        ["H3: drive age and drive model are among the most significant features",
         "not supported",
         f"age ranks {r['permutation_cost']['age']} of 9 by cost and "
         f"{r['abs_contribution_alerts']['age']} on alerts; drive model shifts every drive "
         f"(rank {r['abs_contribution_all']['drive_model']} on all rows, stable) but changes "
         f"few decisions (rank {r['permutation_cost']['drive_model']} by cost)"],
    ], "lll")

    sec["sources"] = "\n".join([rp.table(
        ["lineage file", "--part", "results written", "wall time", "commit"],
        _explain_lineage(), "lllll"), "",
        "Frozen inputs: `models/selection.json`, `models/test_results.json`, "
        "`models/test_runs.json` (unchanged by every explain run; checked by hash)."])
    # true minus signs for negative numbers (not dates, ids or table rules)
    minus = re.compile(r"(?<![\w`.\-])-(?=\d)")
    return {k: minus.sub("−", v) if k != "cases" else v for k, v in sec.items()}


def write_explain_report(cfg, mcfg) -> list[Path]:
    from drive_failure.config import PROJECT_ROOT
    from drive_failure.modeling import report as rp

    sel = json.loads(selection_path(mcfg).read_text())
    out = data.model_paths(mcfg)["models"] / sel["run_id"] / "explain"
    data_out = PROJECT_ROOT / "data" / "explanations" / sel["run_id"]
    needed = ["global.json", "local.json", "stability.json", "agreement.json"]
    if not all((out / n).exists() for n in needed):
        return []
    g = json.loads((out / "global.json").read_text())
    st = json.loads((out / "stability.json").read_text())
    ag = json.loads((out / "agreement.json").read_text())
    loc = json.loads((out / "local.json").read_text())
    ref = json.loads((out / "reference.json").read_text())
    figs = data.model_paths(mcfg)["figures"]
    files = [
        rp.fig_explain_importance(g, st, figs / "explain_global_importance.png"),
        rp.fig_effect_curves(g, g["t_star"], ref["logit_ref"], figs / "explain_effect_curves.png"),
        rp.fig_manufacturer_profile(g, figs / "explain_manufacturer_profile.png"),
        rp.fig_agreement(ag, figs / "explain_agreement.png"),
        rp.fig_waterfalls(loc["worked_cases"], ref["logit_ref"], g["t_star"],
                          figs / "explain_waterfalls.png"),
        rp.fig_stability(st, figs / "explain_stability.png"),
    ]
    rp.write_sections(PROJECT_ROOT / EXPLAIN_DOC, explain_sections(cfg, mcfg, out, data_out),
                      EXPLAIN_TEMPLATE)
    return [*files, PROJECT_ROOT / EXPLAIN_DOC]
