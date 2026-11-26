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
