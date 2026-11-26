"""Delta/ASOF features and the leakage test."""

import datetime as dt

import duckdb
from conftest import build_gold, day, fetch_dicts, fixture_rows

FEATURE_EXCLUDE = {"serial_number", "date"}


def feat(con, serial, i):
    return fetch_dicts(con, "SELECT * FROM gold_features WHERE serial_number=? AND date=?",
                       [serial, day(i)])[0]


def test_delta_asof_features(gold):
    # HEALTHY1 smart_5: 0 (days 0-39), 2 (40-44), 5 (45-59), gap on 60, 7 (61-89)
    r = feat(gold, "HEALTHY1", 0)
    assert r["smart_5_delta_1d"] is None and r["smart_5_delta_30d"] is None  # no history
    r = feat(gold, "HEALTHY1", 40)
    assert r["smart_5_delta_1d"] == 2 and r["smart_5_delta_7d"] == 2
    r = feat(gold, "HEALTHY1", 45)
    assert (r["smart_5_delta_1d"], r["smart_5_delta_7d"], r["smart_5_delta_30d"]) == (3, 5, 5)
    assert r["smart_5_max_7d"] == 5
    assert r["smart_5_n_increase_days_30d"] == 2
    # gap on day 60: the 1-day delta on day 61 uses the latest row <= t-1 (day 59)
    r = feat(gold, "HEALTHY1", 61)
    assert r["smart_5_delta_1d"] == 2
    # ...but it is not a day-over-day increase (previous calendar day missing)
    assert r["smart_5_n_increase_days_30d"] == feat(gold, "HEALTHY1", 59)[
        "smart_5_n_increase_days_30d"]


def test_days_since_first_nonzero_and_flags(gold):
    assert feat(gold, "HEALTHY1", 39)["smart_5_days_since_first_nonzero"] is None
    assert feat(gold, "HEALTHY1", 45)["smart_5_days_since_first_nonzero"] == 5
    r = feat(gold, "FAIL1", 46)          # smart_187 > 0 from day 30, smart_197 from day 45
    assert r["n_critical_gt0"] == 2 and r["any_critical_gt0"]
    assert feat(gold, "DUP1", 5)["any_critical_gt0"] is False


def test_age_and_log1p(gold):
    r = feat(gold, "HEALTHY1", 0)
    assert r["power_on_hours"] == 20_000
    assert abs(r["age_years"] - 20_000 / 8760) < 1e-9 and r["age_bucket"] == "2-3"
    assert feat(gold, "FAIL1", 32)["smart_187_log1p"] > 0
    assert feat(gold, "BAD1", 0)["age_bucket"] is None


def _features_until(con, t):
    cur = con.execute("SELECT * FROM gold_features WHERE date <= ? "
                      "ORDER BY serial_number, date", [t])
    cols = [c[0] for c in cur.description]
    return cols, cur.fetchall()


def test_no_leakage_future_rows_do_not_change_features(cfg):
    t = day(45)
    base = duckdb.connect()
    build_gold(base, cfg, fixture_rows())
    cols, expected = _features_until(base, t)

    # Change EVERY row after t: new SMART values, failures, a new model, new drives,
    # and delete some future rows.
    changed = []
    for r in fixture_rows():
        if r["date"] > t:
            if r["serial_number"] == "DUP1" and r["date"].day % 3 == 0:
                continue                                  # delete some future rows
            r = dict(r)
            for k in r:
                if k.startswith("smart_") and r[k] is not None:
                    r[k] = r[k] * 7 + 1000
            r["failure"] = 1
            r["model"] = "CHANGED MODEL"
        changed.append(r)
    changed.append(dict(fixture_rows()[0], serial_number="NEWDRIVE",
                        date=t + dt.timedelta(days=3)))
    other = duckdb.connect()
    build_gold(other, cfg, changed)
    cols2, got = _features_until(other, t)

    assert cols == cols2
    assert not set(cols) & {"label_status", "days_to_failure", "label_fail_30d"}
    assert got == expected


def test_feature_types(gold):
    types = dict(gold.execute("SELECT column_name, column_type FROM (DESCRIBE gold_features)"
                              ).fetchall())
    assert types["smart_5_n_increase_days_30d"] == "INTEGER"
    assert types["n_critical_gt0"] == "INTEGER"
    assert types["smart_5_delta_7d"] == "BIGINT"
