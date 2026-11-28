"""Checks on real local Silver/Gold output. Skipped by default; run: uv run pytest -m data"""

import duckdb
import pytest

from drive_failure.config import PROJECT_ROOT

GOLD = PROJECT_ROOT / "data" / "gold"

pytestmark = pytest.mark.data


def test_gold_partitions_have_expected_columns_and_unique_keys():
    files = sorted(GOLD.glob("daily/year=*/month=*/part-0.parquet"))
    if not files:
        pytest.skip("no local Gold data")
    con = duckdb.connect()
    rel = f"read_parquet({[str(f) for f in files]}, hive_partitioning = true)"
    cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()}
    assert {"label_status", "label_fail_30d", "split", "smart_5_delta_7d"} <= cols
    assert not cols & {"last_seen", "terminal_status", "first_failure_date"}
    n, k = con.execute(f"SELECT count(*), count(DISTINCT (serial_number, date)) FROM {rel}"
                       ).fetchone()
    assert n == k


# ------------------------------------------------- explainability (D33, D35, D40)
MODELS = PROJECT_ROOT / "models"
RUN = "logreg_b-C0.01"
EXPL = PROJECT_ROOT / "data" / "explanations" / RUN


def _need(*paths):
    if not all(p.exists() for p in paths):
        pytest.skip("explanations not built: run `dfp model explain --part all`")


def test_t_star_reproduces_the_2025_alert_set():
    import json

    import numpy as np
    import pandas as pd

    thr = MODELS / RUN / "explain" / "logit_threshold.json"
    preds = sorted((PROJECT_ROOT / "data" / "predictions" / RUN / "test").glob(
        "year=*/month=*/part-0.parquet"))
    _need(thr, MODELS / RUN / "test_outcomes.parquet")
    if not preds:
        pytest.skip("no 2025 predictions")
    t_star = json.loads(thr.read_text())["t_star"]
    con = duckdb.connect()
    got = con.execute(f"""
        SELECT serial_number, min(date) AS d
        FROM read_parquet({[str(p) for p in preds]})
        WHERE score_raw >= 1 / (1 + exp(-{t_star!r}))
        GROUP BY serial_number""").df()
    oc = pd.read_parquet(MODELS / RUN / "test_outcomes.parquet")
    want = oc[oc["alert_day"] >= 0]
    got_days = dict(zip(got["serial_number"], pd.to_datetime(got["d"]).values
                        .astype("datetime64[D]").astype(np.int64), strict=True))
    assert len(got_days) == len(want)
    assert all(got_days[s] == d for s, d in zip(want["serial_number"], want["alert_day"],
                                                strict=True))


def test_alert_rows_match_the_frozen_test_counts():
    import json

    import pandas as pd

    _need(EXPL / "test_alerts.parquet", MODELS / "test_results.json")
    res = json.loads((MODELS / "test_results.json").read_text())
    s = res["policies"][res["selection"]["candidate"]]["summary"]
    alerts = pd.read_parquet(EXPL / "test_alerts.parquet")
    assert len(alerts) == s["tp"] + s["early"] + s["fp"] + s["too_late"] + s["neutral"]
    assert (alerts["margin"] >= -1e-9).all()
    missed = pd.read_parquet(EXPL / "test_missed.parquet")
    assert (missed["margin"] < 0).all()
    assert len(missed) <= s["fn"]


def test_explain_does_not_modify_frozen_files():
    import hashlib

    from drive_failure.config import load_modeling_config, load_pipeline_config
    from drive_failure.modeling import explain_parts
    from drive_failure.modeling.tracking import start_lineage

    frozen = [MODELS / "selection.json", MODELS / "test_runs.json",
              MODELS / "test_results.json"]
    _need(*frozen, EXPL / "test_alerts.parquet")
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen]
    cfg, mcfg = load_pipeline_config(), load_modeling_config()
    lin = start_lineage("model explain (test)", cfg, mcfg)
    explain_parts.run_explain(cfg, mcfg, lin, "local", force=False)   # cached part
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen] == before
