"""Silver rules: model normalization, dedup, impossible values, failure events, registry."""

from conftest import day, fetch_dicts, fixture_rows, rows_to_table

from drive_failure.pipeline import silver_range_tables, silver_transform


def _silver(con, cfg, rows):
    rows_to_table(con, "b", rows)
    silver_transform(con, cfg, "b")
    return con


def test_model_name_normalization_and_manufacturer(con, cfg):
    from conftest import _row
    models = {
        "  hgst  hms5c4040ble640 ": ("HGST HMS5C4040BLE640", "HGST"),
        "ST4000DM000": ("ST4000DM000", "Seagate"),
        "WDC  WUH721414ALE6L4": ("WDC WUH721414ALE6L4", "WDC"),
        "WUH721816ALE6L4": ("WUH721816ALE6L4", "WDC"),
        "HUH721212ALN604": ("HUH721212ALN604", "HGST"),
        "toshiba mg07aca14ta": ("TOSHIBA MG07ACA14TA", "Toshiba"),
        "MG08ACA16TE": ("MG08ACA16TE", "Toshiba"),
        "MysteryDisk\tX": ("MYSTERYDISK X", "Other"),
    }
    rows = [_row(0, f"S{i}", m, 1) for i, m in enumerate(models)]
    _silver(con, cfg, rows)
    got = {r["model_raw"]: (r["model_clean"], r["manufacturer"])
           for r in fetch_dicts(con, "SELECT * FROM silver_daily_new")}
    assert got == models


def test_dedup_rule(con, cfg):
    from conftest import _row
    many = _row(0, "K1", "ST1", 1, failure=0)
    few_fail = _row(0, "K1", "ST1", 1, failure=1)
    for n in (1, 7, 10, 12):
        few_fail[f"smart_{n}_raw"] = None
    sparse = _row(0, "K2", "ST1", 1, smart_5_raw=99)
    for n in (1, 7, 10):
        sparse[f"smart_{n}_raw"] = None
    rich = _row(0, "K2", "ST1", 1, smart_5_raw=3)
    exact = _row(0, "K3", "ST1", 1)
    _silver(con, cfg, [many, few_fail, sparse, rich, exact, dict(exact)])
    out = {r["serial_number"]: r for r in fetch_dicts(con, "SELECT * FROM silver_daily_new")}
    assert len(out) == 3
    assert out["K1"]["failure"] == 1          # 1. prefer failure = 1
    assert out["K2"]["smart_5_raw"] == 3      # 2. then more non-null SMART values
    assert out["K3"]["n_source_rows"] == 2    # exact duplicate collapsed
    # deterministic: the same input in another order gives the same rows
    con.execute("DROP TABLE silver_daily_new")
    _silver(con, cfg, [exact, rich, few_fail, dict(exact), sparse, many])
    again = {r["serial_number"]: r for r in fetch_dicts(con, "SELECT * FROM silver_daily_new")}
    assert again == out


def test_fixture_dedup_counts(con, cfg):
    _silver(con, cfg, fixture_rows())
    n_bronze = len(fixture_rows())
    n_silver, n_keys = con.execute(
        "SELECT count(*), count(DISTINCT (serial_number, date)) FROM silver_daily_new").fetchone()
    assert n_silver == n_keys == n_bronze - 2
    r = fetch_dicts(con, "SELECT * FROM silver_daily_new WHERE serial_number='DUP1' AND date=?",
                    [day(10)])[0]
    assert r["smart_198_raw"] == 0 and r["n_source_rows"] == 2   # richer row kept


def test_impossible_values_nulled_and_flagged_never_deleted(con, cfg):
    _silver(con, cfg, fixture_rows())
    rows = fetch_dicts(con, "SELECT * FROM silver_daily_new WHERE serial_number='BAD1' "
                            "ORDER BY date")
    assert len(rows) == 90                                  # flagged, not deleted
    assert all(r["capacity_tb"] is None and r["capacity_bytes"] is None for r in rows)
    assert all(r["flag_capacity_invalid"] for r in rows)
    assert [r["flag_poh_invalid"] for r in rows[:6]] == [True] * 5 + [False]
    assert rows[0]["power_on_hours"] is None and rows[5]["power_on_hours"] == 1_000 + 24 * 5
    # missing SMART 187/188 stay NULL (not 0) with a missing flag
    assert all(r["smart_187_raw"] is None and r["is_missing_smart_187"] for r in rows)
    assert all(r["smart_188_raw"] is None and r["is_missing_smart_188"] for r in rows)
    assert not rows[0]["is_missing_smart_5"]
    # invalid POH is flagged invalid, not "missing"
    assert not rows[0]["is_missing_smart_9"]


def test_poh_above_max_is_invalid(con, cfg):
    from conftest import _row
    _silver(con, cfg, [_row(0, "OLD", "ST1", 1, smart_9_raw=16 * 8760)])
    r = fetch_dicts(con, "SELECT * FROM silver_daily_new")[0]
    assert r["power_on_hours"] is None and r["flag_poh_invalid"]


def test_failure_events_first_failure_and_registry(con, cfg):
    _silver(con, cfg, fixture_rows())
    con.execute("CREATE TABLE s AS SELECT * FROM silver_daily_new")
    silver_range_tables(con, "s", day(89))
    ev = fetch_dicts(con, "SELECT * FROM failure_events")
    assert len(ev) == 1
    assert ev[0]["serial_number"] == "FAIL1"
    assert ev[0]["first_failure_date"] == day(50) and ev[0]["n_failure_rows"] == 2
    reg = {r["serial_number"]: r["terminal_status"]
           for r in fetch_dicts(con, "SELECT * FROM drive_registry")}
    assert reg == {"HEALTHY1": "active_at_end", "FAIL1": "failed", "REMOVED1": "removed",
                   "DUP1": "active_at_end", "BAD1": "active_at_end"}
    post = con.execute("SELECT min(date), count(*) FROM silver_daily_telemetry "
                       "WHERE flag_post_failure").fetchone()
    assert post == (day(51), 9)
