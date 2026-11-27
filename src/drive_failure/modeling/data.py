"""DuckDB side of the modelling layer: training sample, encoder stats, scoring rows.

Never loads a full split into pandas: the training set is a sample (D11) and
evaluation windows are read one Gold month at a time.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from drive_failure.config import PROJECT_ROOT
from drive_failure.modeling.features import feature_projection, gold_columns
from drive_failure.pipeline import d, months, parquet_relation, partition_dir, paths
from drive_failure.sql_runner import date_lit, query, run_file, sql_path, str_lit


def model_paths(mcfg: dict[str, Any]) -> dict[str, Path]:
    p = mcfg["paths"]
    root = PROJECT_ROOT / p["modeling"]
    return {
        "modeling": root,
        "train_sample": root / "train_sample.parquet",
        "afr_stats": root / "afr_stats.parquet",
        "sample_manifest": root / "sample_manifest.json",
        "windows": root / "windows",
        "predictions": PROJECT_ROOT / p["predictions"],
        "models": PROJECT_ROOT / p["models"],
        "figures": PROJECT_ROOT / p["figures"],
        "mlruns": PROJECT_ROOT / p["mlruns"],
    }


def split_range(cfg: dict[str, Any], name: str) -> tuple[dt.date, dt.date]:
    for s in cfg["splits"]:
        if s["name"] == name:
            return d(s["start"]), d(s["end"])
    raise KeyError(f"split {name!r} not in pipeline.yaml")


def gold_files(cfg: dict[str, Any], start: dt.date, end: dt.date) -> list[Path]:
    root = paths(cfg)["gold_daily"]
    files = []
    for m_start, _ in months(start, end):
        f = partition_dir(root, m_start) / "part-0.parquet"
        if not f.exists():
            raise FileNotFoundError(f"Gold month missing: {f} (run `dfp build` first)")
        files.append(f)
    return files


def _eligible_list(mcfg: dict[str, Any]) -> str:
    return ", ".join(str_lit(s) for s in mcfg["replay"]["eligible_status"])


# ------------------------------------------------------------- training sample
def create_training_sample(con, gold: str, mcfg: dict[str, Any]) -> None:
    """TEMP TABLE training_sample from any Gold-shaped relation (D11)."""
    s = mcfg["sample"]
    buckets = int(s["hash_buckets"])
    run_file(con, "model/30_training_sample.sql", {
        "gold": gold, "buckets": buckets,
        "beta_buckets": round(float(s["beta"]) * buckets),
        "feature_projection": feature_projection(gold_columns(mcfg),
                                                 mcfg["features"]["categorical"]),
    })


def afr_stats_query(con, gold: str, mcfg: dict[str, Any]) -> pd.DataFrame:
    """Train-window exposure and failures per (model_clean, fold)."""
    return query(con, "model/32_model_afr_stats.sql", {
        "gold": gold, "folds": int(mcfg["encoding"]["afr_oof_folds"])}).df()


def build_training_sample(con, cfg: dict[str, Any], mcfg: dict[str, Any]) -> dict[str, Any]:
    """Write the training sample and the train-window encoder stats. Returns stats."""
    mp = model_paths(mcfg)
    mp["modeling"].mkdir(parents=True, exist_ok=True)
    start, end = split_range(cfg, "train")
    gold = parquet_relation(gold_files(cfg, start, end))
    s = mcfg["sample"]
    buckets = int(s["hash_buckets"])
    beta_buckets = round(float(s["beta"]) * buckets)
    cols = gold_columns(mcfg)

    t0 = time.perf_counter()
    create_training_sample(con, gold, mcfg)
    con.execute(f"COPY training_sample TO {sql_path(mp['train_sample'])} "
                f"(FORMAT parquet, COMPRESSION zstd)")
    n_rows, n_pos, n_neg, n_drives, n_holdout = con.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE label_status = 'positive'),
               count(*) FILTER (WHERE label_status = 'negative'),
               count(DISTINCT serial_number),
               count(*) FILTER (WHERE drive_bucket < {int(s['es_holdout_pct'])})
        FROM training_sample""").fetchone()
    t_sample = time.perf_counter() - t0
    con.execute("DROP TABLE training_sample")

    # Denominator for the realized beta: every train negative (one cheap column scan).
    total_neg = con.execute(f"SELECT count(*) FROM {gold} WHERE split = 'train' "
                            f"AND label_status = 'negative'").fetchone()[0]

    t1 = time.perf_counter()
    afr = afr_stats_query(con, gold, mcfg)
    afr.to_parquet(mp["afr_stats"], index=False)
    t_afr = time.perf_counter() - t1

    stats = {
        "train_window": [start.isoformat(), end.isoformat()],
        "beta_target": float(s["beta"]),
        "beta_buckets": beta_buckets,
        "beta_realized": n_neg / total_neg,
        "rows": n_rows, "positives": n_pos, "negatives": n_neg,
        "train_negatives_total": total_neg, "drives": n_drives,
        "es_holdout_rows": n_holdout, "es_holdout_pct": int(s["es_holdout_pct"]),
        "gold_columns": len(cols),
        "afr_models": int(afr["model_clean"].nunique()),
        "afr_failures": int(afr["failures"].sum()),
        "afr_drive_days": int(afr["drive_days"].sum()),
        "timings_s": {"sample": round(t_sample, 1), "afr_stats": round(t_afr, 1)},
        "file_bytes": mp["train_sample"].stat().st_size,
    }
    mp["sample_manifest"].write_text(json.dumps(stats, indent=2))
    return stats


def load_training_sample(mcfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    mp = model_paths(mcfg)
    if not mp["train_sample"].exists():
        raise FileNotFoundError("No training sample: run `dfp model sample` first")
    return pd.read_parquet(mp["train_sample"]), pd.read_parquet(mp["afr_stats"])


# --------------------------------------------------------------- scoring rows
def iter_eligible_months(con, cfg: dict[str, Any], mcfg: dict[str, Any],
                         split: str) -> Iterator[tuple[dt.date, pd.DataFrame]]:
    """Eligible rows of an evaluation split, one Gold month at a time."""
    start, end = split_range(cfg, split)
    cols = gold_columns(mcfg)
    proj = feature_projection(cols, mcfg["features"]["categorical"])
    for m_start, m_end in months(start, end):
        gold = parquet_relation(gold_files(cfg, m_start, m_end))
        df = query(con, "model/31_eligible_rows.sql", {
            "gold": gold, "split": str_lit(split), "eligible": _eligible_list(mcfg),
            "feature_projection": proj}).df()
        yield m_start, df


def window_facts(con, cfg: dict[str, Any], mcfg: dict[str, Any], split: str) -> pd.DataFrame:
    """Replay universe of a window: serial_number, first_failure_date (cached on disk)."""
    mp = model_paths(mcfg)
    out = mp["windows"] / f"{split}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    start, end = split_range(cfg, split)
    fe = paths(cfg)["gold"] / "failure_event" / "failure_event.parquet"
    df = query(con, "model/33_window_facts.sql", {
        "gold": parquet_relation(gold_files(cfg, start, end)),
        "failure_event": f"read_parquet({sql_path(fe)})",
        "start": date_lit(start), "end": date_lit(end), "eligible": _eligible_list(mcfg),
    }).df()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df
