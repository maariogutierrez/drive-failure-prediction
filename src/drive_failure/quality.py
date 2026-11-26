"""Quality checks run on every load. A failed CRITICAL check blocks the next layer."""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import Any

# Registry end-state / future columns that must never appear in Gold daily records.
FORBIDDEN_GOLD_COLUMNS = {"last_seen", "terminal_status", "first_failure_date",
                          "n_days_observed", "flag_post_failure"}
REQUIRED_BRONZE_COLUMNS = ["date", "serial_number", "model", "capacity_bytes", "failure"]


class QualityError(RuntimeError):
    pass


@dataclass
class CheckResult:
    layer: str
    name: str
    passed: bool
    critical: bool
    detail: str = ""
    scope: str = ""


@dataclass
class QualityReport:
    results: list[CheckResult] = field(default_factory=list)

    def add(self, layer: str, name: str, passed: bool, critical: bool = True,
            detail: str = "", scope: str = "") -> CheckResult:
        r = CheckResult(layer, name, bool(passed), critical, detail, scope)
        self.results.append(r)
        return r

    def failures(self, critical_only: bool = True) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and (r.critical or not critical_only)]

    def raise_if_critical(self, scope: str | None = None) -> None:
        bad = [r for r in self.failures() if scope is None or r.scope == scope]
        if bad:
            lines = "; ".join(f"[{r.layer}] {r.name} ({r.scope}): {r.detail}" for r in bad)
            raise QualityError(f"Critical quality check failed - next layer blocked: {lines}")

    def as_list(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.results]


def _one(con, sql: str) -> Any:
    return con.execute(sql).fetchone()[0]


# --------------------------------------------------------------------- Bronze
def bronze_required_columns(qr: QualityReport, available: set[str]) -> None:
    missing = [c for c in REQUIRED_BRONZE_COLUMNS if c not in available]
    qr.add("bronze", "required_columns_exist", not missing, True,
           f"missing: {missing}" if missing else "all present", "schema")


def bronze_month_checks(qr: QualityReport, con, relation: str, start: dt.date,
                        end: dt.date, scope: str) -> dict[str, int]:
    """Every calendar day present (critical). Returns daily row counts."""
    rows = con.execute(
        f"SELECT date, count(*) FROM {relation} GROUP BY date ORDER BY date").fetchall()
    daily = {d.isoformat(): int(n) for d, n in rows}
    expected = {(start + dt.timedelta(days=i)).isoformat()
                for i in range((end - start).days + 1)}
    missing = sorted(expected - set(daily))
    qr.add("bronze", "every_day_present", not missing, True,
           f"missing days: {missing}" if missing else f"{len(expected)} days", scope)
    outside = sorted(set(daily) - expected)
    qr.add("bronze", "no_rows_outside_month", not outside, True,
           f"unexpected days: {outside[:5]}" if outside else "ok", scope)
    return daily


def bronze_daily_count_warnings(qr: QualityReport, daily: dict[str, int],
                                tolerance: float) -> None:
    """Each day's count within +-tolerance of its trailing 7-day average (warning only)."""
    days = sorted(daily)
    outliers = []
    for i, d in enumerate(days):
        prev = [daily[x] for x in days[max(0, i - 7):i]]
        if len(prev) < 7:
            continue
        avg = sum(prev) / len(prev)
        if avg and abs(daily[d] - avg) / avg > tolerance:
            outliers.append(f"{d}: {daily[d]:,} vs avg {avg:,.0f}")
    qr.add("bronze", "daily_count_within_tolerance_of_7d_avg", not outliers, False,
           f"{len(outliers)} day(s) outside +-{tolerance:.0%}: {outliers[:10]}"
           if outliers else f"all days within +-{tolerance:.0%}", "range")


# --------------------------------------------------------------------- Silver
def silver_month_checks(qr: QualityReport, con, relation: str, bronze_rows: int,
                        duplicates_removed: int, scope: str) -> None:
    n, n_keys, null_keys = con.execute(
        f"SELECT count(*), count(DISTINCT (serial_number, date)), "
        f"count(*) FILTER (WHERE serial_number IS NULL OR date IS NULL) FROM {relation}"
    ).fetchone()
    qr.add("silver", "pk_unique_serial_date", n == n_keys, True,
           f"{n:,} rows, {n_keys:,} distinct keys", scope)
    qr.add("silver", "pk_not_null", null_keys == 0, True, f"{null_keys} null keys", scope)
    bad_failure = _one(con, f"SELECT count(*) FROM {relation} "
                            f"WHERE failure IS NULL OR failure NOT IN (0, 1)")
    qr.add("silver", "failure_in_0_1", bad_failure == 0, True, f"{bad_failure} bad rows", scope)
    neg_poh = _one(con, f"SELECT count(*) FROM {relation} WHERE power_on_hours < 0")
    qr.add("silver", "no_negative_power_on_hours", neg_poh == 0, True, f"{neg_poh} rows", scope)
    bad_cap = _one(con, f"SELECT count(*) FROM {relation} "
                        f"WHERE capacity_bytes <= 0 OR capacity_tb <= 0")
    qr.add("silver", "no_capacity_le_0", bad_cap == 0, True, f"{bad_cap} rows", scope)
    expected = bronze_rows - duplicates_removed
    qr.add("silver", "rows_eq_bronze_minus_duplicates", n == expected, True,
           f"silver {n:,} vs bronze {bronze_rows:,} - duplicates {duplicates_removed:,}", scope)


def silver_range_checks(qr: QualityReport, con) -> None:
    n, n_serials = con.execute(
        "SELECT count(*), count(DISTINCT serial_number) FROM failure_events").fetchone()
    qr.add("silver", "at_most_one_failure_event_per_serial", n == n_serials, True,
           f"{n:,} events, {n_serials:,} serials", "range")
    n_reg, n_reg_keys = con.execute(
        "SELECT count(*), count(DISTINCT serial_number) FROM drive_registry").fetchone()
    qr.add("silver", "registry_one_row_per_serial", n_reg == n_reg_keys, True,
           f"{n_reg:,} rows", "range")


# ----------------------------------------------------------------------- Gold
def gold_month_checks(qr: QualityReport, con, relation: str, splits: list[dict],
                      start: dt.date, end: dt.date, scope: str) -> None:
    cols = {r[0] for r in con.execute(f"DESCRIBE {relation}").fetchall()}
    leaked = sorted(cols & FORBIDDEN_GOLD_COLUMNS)
    qr.add("gold", "no_registry_end_state_columns", not leaked, True,
           f"forbidden columns present: {leaked}" if leaked else "ok", scope)

    bad_labels = _one(con, f"""
        SELECT count(*) FROM {relation}
        WHERE (label_status IN ('positive', 'negative')
               AND (label_fail_30d IS NULL OR label_fail_30d NOT IN (0, 1)
                    OR label_fail_14d NOT IN (0, 1) OR label_fail_7d NOT IN (0, 1)
                    OR label_fail_30d <> (label_status = 'positive')::INTEGER))
           OR (label_status NOT IN ('positive', 'negative')
               AND (label_fail_30d IS NOT NULL OR label_fail_14d IS NOT NULL
                    OR label_fail_7d IS NOT NULL))
           OR label_status IS NULL""")
    qr.add("gold", "labels_binary_iff_positive_or_negative", bad_labels == 0, True,
           f"{bad_labels} bad rows", scope)

    bad_pos = _one(con, f"""
        SELECT count(*) FROM {relation} g
        WHERE g.label_status = 'positive'
          AND NOT EXISTS (SELECT 1 FROM failure_events fe
                          WHERE fe.serial_number = g.serial_number)""")
    qr.add("gold", "no_positives_for_never_failing_drives", bad_pos == 0, True,
           f"{bad_pos} rows", scope)

    case = " ".join(f"WHEN date BETWEEN DATE '{s['start']}' AND DATE '{s['end']}' "
                    f"THEN '{s['name']}'" for s in splits)
    bad_split = _one(con, f"""
        SELECT count(*) FROM {relation}
        WHERE split IS NULL OR split <> (CASE {case} END)
           OR date NOT BETWEEN DATE '{start}' AND DATE '{end}'""")
    qr.add("gold", "split_boundaries_respected", bad_split == 0, True,
           f"{bad_split} rows", scope)

    n, n_keys = con.execute(
        f"SELECT count(*), count(DISTINCT (serial_number, date)) FROM {relation}").fetchone()
    qr.add("gold", "pk_unique_serial_date", n == n_keys, True, f"{n:,} rows", scope)
