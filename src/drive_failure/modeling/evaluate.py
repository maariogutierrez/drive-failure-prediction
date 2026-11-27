"""Orchestration of the `dfp model ...` commands: sample, compare, select, test, report."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import typer

from drive_failure.db import connect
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
    con = connect(cfg, remote=False)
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

