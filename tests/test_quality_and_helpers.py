"""Quality checks on the fixture, SQL rendering and orchestration helpers."""

import datetime as dt

import pytest
from conftest import END, START

from drive_failure import quality as qc
from drive_failure.pipeline import bronze_projection, months, split_case_sql
from drive_failure.sql_runner import render


def test_gold_checks_pass_on_fixture(gold, cfg):
    qr = qc.QualityReport()
    qc.gold_month_checks(qr, gold, "gold_daily", cfg["splits"], START, END, "t")
    assert qr.failures() == [], qr.failures()


def test_gold_check_catches_registry_columns(gold, cfg):
    gold.execute("CREATE TABLE leaky AS SELECT g.*, r.last_seen FROM gold_daily g "
                 "JOIN drive_registry r USING (serial_number)")
    qr = qc.QualityReport()
    qc.gold_month_checks(qr, gold, "leaky", cfg["splits"], START, END, "t")
    assert [r.name for r in qr.failures()] == ["no_registry_end_state_columns"]
    with pytest.raises(qc.QualityError):
        qr.raise_if_critical()


def test_silver_checks(gold):
    from conftest import fixture_rows
    n_bronze = len(fixture_rows())
    qr = qc.QualityReport()
    qc.silver_month_checks(qr, gold, "silver_all", n_bronze, duplicates_removed=2, scope="ok")
    assert all(r.passed for r in qr.results), qr.failures()
    qc.silver_month_checks(qr, gold, "silver_all", n_bronze + 1, duplicates_removed=2,
                           scope="bad")
    assert [r.name for r in qr.failures() if r.scope == "bad"] == [
        "rows_eq_bronze_minus_duplicates"]
    qc.silver_range_checks(qr, gold)
    assert all(r.passed for r in qr.results if r.scope == "range")


def test_bronze_checks_missing_day_and_warning(con):
    con.execute("CREATE TABLE b AS SELECT DATE '2024-01-01' + i::INT AS date "
                "FROM range(31) t(i) WHERE i <> 10")
    qr = qc.QualityReport()
    qc.bronze_month_checks(qr, con, "b", dt.date(2024, 1, 1), dt.date(2024, 1, 31), "m")
    assert [r.name for r in qr.failures()] == ["every_day_present"]
    daily = {f"2024-01-{i:02d}": 100 for i in range(1, 11)} | {"2024-01-11": 150}
    qc.bronze_daily_count_warnings(qr, daily, 0.10)
    warn = [r for r in qr.results if r.name.startswith("daily_count")][0]
    assert not warn.passed and not warn.critical


def test_bronze_projection_missing_smart_becomes_null():
    from drive_failure.config import load_pipeline_config
    cfg = load_pipeline_config()
    available = {c: "BIGINT" for c in ["date", "serial_number", "model", "capacity_bytes",
                                       "failure", "smart_5_raw"]}
    proj, warnings = bronze_projection(available, cfg)
    assert '"smart_5_raw"' in proj
    assert 'CAST(NULL AS BIGINT) AS "smart_187_raw"' in proj
    assert any("smart_187_raw" in w for w in warnings)
    with pytest.raises(qc.QualityError):
        bronze_projection({"date": "DATE"}, cfg)


def test_render_requires_all_params():
    assert render("SELECT {{ a }} + {{b}}", {"a": 1, "b": 2}) == "SELECT 1 + 2"
    with pytest.raises(KeyError):
        render("SELECT {{ a }}", {})
    # values are never injected into comments
    assert render("-- uses {{ a }}\nSELECT {{ a }}", {"a": "1,\n2"}) == "-- uses <a>\nSELECT 1,\n2"


def test_months_and_split_case(cfg):
    got = list(months(dt.date(2023, 12, 1), dt.date(2024, 2, 29)))
    assert got == [(dt.date(2023, 12, 1), dt.date(2023, 12, 31)),
                   (dt.date(2024, 1, 1), dt.date(2024, 1, 31)),
                   (dt.date(2024, 2, 1), dt.date(2024, 2, 29))]
    case = split_case_sql(cfg)
    assert "'purge'" in case and "DATE '2024-12-01' AND DATE '2024-12-31' THEN 'gap'" in case
