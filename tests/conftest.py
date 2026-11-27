"""Synthetic Bronze fixture: 5 drives x 90 days (2024-01-01 -> 2024-03-30). No network.

Drives (day i = 2024-01-01 + i):
  HEALTHY1  Seagate, all days except a gap on day 60 (2024-03-01).
            smart_5 = 0 (days 0-39), 2 (40-44), 5 (45-59), 7 (61-89).
  FAIL1     messy HGST model name. Present days 0-59. failure=1 on day 50
            (2024-02-20) and again on day 55 (a reappearing failed drive).
  REMOVED1  WDC. Present days 0-39 (last seen 2024-02-09), never fails.
  DUP1      Toshiba. All days; day 10 has two conflicting rows (the second has
            more non-null SMART values), day 20 has an exact duplicate.
  BAD1      unknown model, capacity -1, negative power-on hours on days 0-4,
            SMART 187/188 always missing.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import duckdb
import pyarrow as pa
import pytest

from drive_failure.config import load_pipeline_config
from drive_failure.pipeline import gold_transform, silver_range_tables, silver_transform

START = dt.date(2024, 1, 1)
N_DAYS = 90
END = START + dt.timedelta(days=N_DAYS - 1)  # 2024-03-30

RAW = [1, 5, 7, 9, 10, 12, 184, 187, 188, 189, 190, 192, 193, 194, 197, 198, 199, 240, 241, 242]
NORM = [5, 9, 187, 188, 197, 198]
COLUMNS = (["date", "serial_number", "model", "capacity_bytes", "failure"]
           + [f"smart_{n}_raw" for n in RAW] + [f"smart_{n}_normalized" for n in NORM])


def day(i: int) -> dt.date:
    return START + dt.timedelta(days=i)


def _row(i: int, serial: str, model: str, cap: int, failure: int = 0, **smart: Any) -> dict:
    row = {c: None for c in COLUMNS}
    row.update(date=day(i), serial_number=serial, model=model, capacity_bytes=cap,
               failure=failure)
    base = {f"smart_{n}_raw": 0 for n in RAW} | {f"smart_{n}_normalized": 100 for n in NORM}
    base["smart_9_raw"] = 20_000 + 24 * i
    base["smart_194_raw"] = 30
    row.update(base)
    row.update(smart)
    return row


def fixture_rows() -> list[dict]:
    rows = []
    for i in range(N_DAYS):
        if i != 60:
            s5 = 0 if i < 40 else 2 if i < 45 else 5 if i < 60 else 7
            rows.append(_row(i, "HEALTHY1", "ST4000DM000", 4_000_787_030_016, smart_5_raw=s5))
        if i < 60:
            fail = 1 if i in (50, 55) else 0
            s187 = 0 if i < 30 else (i - 29)
            rows.append(_row(i, "FAIL1", "  hgst  hms5c4040ble640 ", 4_000_787_030_016,
                             failure=fail, smart_187_raw=s187, smart_197_raw=8 if i >= 45 else 0))
        if i < 40:
            rows.append(_row(i, "REMOVED1", "WDC WUH721414ALE6L4", 14_000_519_643_136))
        rows.append(_row(i, "DUP1", "TOSHIBA MG07ACA14TA", 14_000_519_643_136,
                         smart_198_raw=1 if i >= 70 else 0))
        rows.append(_row(i, "BAD1", "MysteryDisk X", -1,
                         smart_9_raw=-5 if i < 5 else 1_000 + 24 * i,
                         smart_187_raw=None, smart_188_raw=None,
                         smart_187_normalized=None, smart_188_normalized=None))
    # DUP1 day 10: a conflicting row with fewer non-null SMART values (must lose)
    sparse = _row(10, "DUP1", "TOSHIBA MG07ACA14TA", 14_000_519_643_136, smart_198_raw=99)
    for n in (1, 7, 10, 12, 184, 189):
        sparse[f"smart_{n}_raw"] = None
    rows.append(sparse)
    # DUP1 day 20: exact duplicate
    rows.append(_row(20, "DUP1", "TOSHIBA MG07ACA14TA", 14_000_519_643_136, smart_198_raw=0))
    return rows


def rows_to_table(con, name: str, rows: list[dict]) -> None:
    schema = pa.schema([("date", pa.date32()), ("serial_number", pa.string()),
                        ("model", pa.string()), ("capacity_bytes", pa.int64()),
                        ("failure", pa.int32())]
                       + [(c, pa.int64()) for c in COLUMNS[5:]])
    tbl = pa.Table.from_pylist(rows, schema=schema)
    con.register(f"{name}_arrow", tbl)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {name}_arrow")
    con.unregister(f"{name}_arrow")


def build_gold(con, cfg: dict, rows: list[dict]) -> None:
    """Run the real SQL: Silver transform -> range tables -> Gold, over the fixture range."""
    rows_to_table(con, "bronze_fixture", rows)
    silver_transform(con, cfg, "bronze_fixture")
    con.execute("CREATE OR REPLACE TABLE silver_all AS SELECT * FROM silver_daily_new")
    data_end = con.execute("SELECT max(date) FROM silver_all").fetchone()[0]
    silver_range_tables(con, "silver_all", data_end)
    gold_transform(con, cfg, "silver_daily_telemetry", START, END, data_end)


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_pipeline_config()


@pytest.fixture()
def con():
    c = duckdb.connect()
    yield c
    c.close()


@pytest.fixture()
def gold(con, cfg):
    build_gold(con, cfg, fixture_rows())
    return con


def fetch_dicts(con, sql: str, params: list | None = None) -> list[dict]:
    cur = con.execute(sql, params or [])
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


# ------------------------------------------------------------------ modelling
def make_gold_frame(n_drives: int = 300, n_days: int = 120, start: dt.date = START,
                    seed: int = 0, split_of=None):
    """A synthetic Gold-shaped DataFrame with every column the modelling layer reads.

    split_of(date) -> split name; default: first 60% train, rest val.
    Each drive fails with probability 5%; labels follow the Gold rules
    (positive within 30 days, failure day excluded, post-failure rows).
    """
    import numpy as np
    import pandas as pd

    from drive_failure.config import load_modeling_config
    from drive_failure.modeling.features import gold_columns

    mcfg = load_modeling_config()
    rng = np.random.default_rng(seed)
    cut = start + dt.timedelta(days=int(n_days * 0.6))
    split_of = split_of or (lambda d: "train" if d < cut else "val")
    models = ["ST4000DM000", "ST8000NM0055", "HGST HMS5C4040BLE640", "TOSHIBA MG07ACA14TA",
              "WDC WUH721414ALE6L4"]
    manuf = {"ST": "Seagate", "HG": "HGST", "TO": "Toshiba", "WD": "WDC"}
    rows = []
    for i in range(n_drives):
        serial = f"SN{i:05d}"
        model = models[i % len(models)]
        fail_day = int(rng.integers(10, n_days)) if rng.random() < 0.05 else None
        for t in range(n_days):
            date = start + dt.timedelta(days=t)
            dtf = None if fail_day is None else fail_day - t
            if dtf is None or dtf > 30:
                status = "negative"
            elif dtf >= 1:
                status = "positive"
            elif dtf == 0:
                status = "excluded_failure_day"
            else:
                status = "post_failure"
            rows.append({"serial_number": serial, "date": date, "split": split_of(date),
                         "label_status": status, "days_to_failure": dtf,
                         "label_fail_30d": (1 if status == "positive" else
                                            0 if status == "negative" else None),
                         "model_clean": model, "manufacturer": manuf[model[:2]]})
    df = pd.DataFrame(rows)
    for c in gold_columns(mcfg):
        if c in df:
            continue
        if c.startswith(("is_missing_", "flag_")) or c == "any_critical_gt0":
            df[c] = rng.random(len(df)) < 0.1          # 0/1 flags, as in Gold
        else:
            df[c] = rng.random(len(df)).astype("float32") * 10
    return df
