"""Orchestration of Bronze -> Silver -> Gold. All transformations live in sql/.

Python only: chooses months, renders parameters, runs SQL files, writes
Parquet partitions atomically, runs quality checks and records lineage.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from drive_failure import quality as qc
from drive_failure.config import PROJECT_ROOT, load_source_pin
from drive_failure.lineage import Lineage
from drive_failure.sql_runner import date_lit, ident, run_file, sql_path, str_lit

BASE_COLUMNS = ["date", "serial_number", "model", "capacity_bytes", "failure"]
BASE_TYPES = {"date": "DATE", "serial_number": "VARCHAR", "model": "VARCHAR",
              "capacity_bytes": "BIGINT", "failure": "INTEGER"}


# ------------------------------------------------------------------- helpers
def d(value: Any) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))


def months(start: dt.date, end: dt.date) -> Iterator[tuple[dt.date, dt.date]]:
    """Calendar months overlapping [start, end], clipped to it."""
    cur = dt.date(start.year, start.month, 1)
    while cur <= end:
        nxt = dt.date(cur.year + cur.month // 12, cur.month % 12 + 1, 1)
        yield max(cur, start), min(nxt - dt.timedelta(days=1), end)
        cur = nxt


def month_key(m: dt.date) -> str:
    return f"{m.year:04d}-{m.month:02d}"


def paths(cfg: dict[str, Any]) -> dict[str, Path]:
    p = cfg["paths"]
    silver, gold = PROJECT_ROOT / p["silver"], PROJECT_ROOT / p["gold"]
    return {
        "silver_daily": silver / "daily_telemetry",
        "silver_range": silver,                      # failure_events/, drive_registry/, ...
        "gold_daily": gold / "daily",
        "gold": gold,
        "runs": PROJECT_ROOT / p["runs"],
        "costs": PROJECT_ROOT / p["cost_table_dir"],
    }


def partition_dir(root: Path, m: dt.date) -> Path:
    return root / f"year={m.year:04d}" / f"month={m.month:02d}"


def read_manifest(root: Path, m: dt.date) -> dict[str, Any] | None:
    f = partition_dir(root, m) / "_manifest.json"
    return json.loads(f.read_text()) if f.exists() else None


def write_partition(con, table: str, root: Path, m: dt.date, manifest: dict[str, Any]) -> Path:
    """Write one month atomically: tmp dir -> rename. Re-running overwrites the month."""
    final = partition_dir(root, m)
    tmp = final.parent / (final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    con.execute(f"COPY {table} TO {sql_path(tmp / 'part-0.parquet')} "
                f"(FORMAT parquet, COMPRESSION zstd)")
    (tmp / "_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    return final


def write_single(con, table: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    con.execute(f"COPY {table} TO {sql_path(tmp)} (FORMAT parquet, COMPRESSION zstd)")
    tmp.replace(path)


def parquet_relation(files: list[Path]) -> str:
    if not files:
        raise FileNotFoundError("No Parquet files for the requested months")
    return ("read_parquet([" + ", ".join(sql_path(f) for f in files)
            + "], hive_partitioning = false)")


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


# -------------------------------------------------------------------- Bronze
def bronze_projection(available: dict[str, str], cfg: dict[str, Any]) -> tuple[str, list[str]]:
    """Projection of the needed columns, read BY NAME. Missing SMART -> typed NULL."""
    smart = cfg["smart"]
    raw = sorted(set(smart["key"]) | set(smart["secondary"]))
    wanted = list(BASE_COLUMNS) + [f"smart_{n}_raw" for n in raw]
    wanted += [f"smart_{n}_normalized" for n in sorted(smart["key"])]
    exprs, warnings = [], []
    for col in wanted:
        if col in available:
            exprs.append(ident(col))
        elif col in BASE_COLUMNS:
            raise qc.QualityError(f"Required Bronze column missing from source: {col}")
        else:
            exprs.append(f"CAST(NULL AS BIGINT) AS {ident(col)}")
            warnings.append(f"SMART column {col} missing from source schema: filled with NULL")
    return ",\n    ".join(exprs), warnings


def create_bronze_view(con, cfg: dict[str, Any], pin: dict[str, Any]) -> list[str]:
    scan = f"iceberg_scan({str_lit(pin['metadata_path'])}"
    scan += ", allow_moved_paths = true)" if pin.get("allow_moved_paths") else ")"
    available = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {scan}").fetchall()}
    projection, warnings = bronze_projection(available, cfg)
    run_file(con, "bronze/00_source_view.sql", {"projection": projection, "source": scan})
    return warnings


# -------------------------------------------------------------------- Silver
def silver_transform(con, cfg: dict[str, Any], bronze_rows: str) -> None:
    run_file(con, "silver/10_daily_telemetry.sql", {
        "bronze_rows": bronze_rows,
        "max_poh": int(cfg["quality"]["max_power_on_hours"]),
    })


def silver_range_tables(con, silver_daily: str, data_end: dt.date) -> None:
    """failure_events, drive_registry, smart_first_nonzero and the flagged Silver view."""
    run_file(con, "silver/11_failure_events.sql", {"silver_daily": silver_daily})
    run_file(con, "silver/12_drive_registry.sql",
             {"silver_daily": silver_daily, "data_end": date_lit(data_end)})
    run_file(con, "silver/13_smart_first_nonzero.sql", {"silver_daily": silver_daily})
    run_file(con, "silver/14_silver_view.sql", {"silver_daily": silver_daily})


def month_flag_counts(con, table: str) -> dict[str, int]:
    row = con.execute(f"""
        SELECT count(*) FILTER (WHERE flag_capacity_invalid),
               count(*) FILTER (WHERE flag_poh_invalid),
               count(*) FILTER (WHERE is_missing_smart_5),
               count(*) FILTER (WHERE is_missing_smart_9),
               count(*) FILTER (WHERE is_missing_smart_187),
               count(*) FILTER (WHERE is_missing_smart_188),
               count(*) FILTER (WHERE is_missing_smart_197),
               count(*) FILTER (WHERE is_missing_smart_198),
               count(*) FILTER (WHERE n_source_rows > 1)
        FROM {table}""").fetchone()
    names = ["flag_capacity_invalid", "flag_poh_invalid", "is_missing_smart_5",
             "is_missing_smart_9", "is_missing_smart_187", "is_missing_smart_188",
             "is_missing_smart_197", "is_missing_smart_198", "dedup_resolved_keys"]
    return dict(zip(names, (int(x) for x in row), strict=True))


# ---------------------------------------------------------------------- Gold
def split_case_sql(cfg: dict[str, Any]) -> str:
    whens = " ".join(
        f"WHEN date BETWEEN {date_lit(s['start'])} AND {date_lit(s['end'])} "
        f"THEN {str_lit(s['name'])}"
        for s in cfg["splits"])
    return f"CASE {whens} END"


def gold_transform(con, cfg: dict[str, Any], silver_view: str, start: dt.date,
                   end: dt.date, data_end: dt.date) -> None:
    lookback = int(cfg["features"]["lookback_days"])
    run_file(con, "gold/20_features.sql", {
        "silver": silver_view, "start": date_lit(start), "end": date_lit(end),
        "lookback_start": date_lit(start - dt.timedelta(days=lookback)),
        "lookback_days": lookback,
    })
    run_file(con, "gold/21_labels.sql", {
        "horizon": int(cfg["labels"]["horizon_days"]), "data_end": date_lit(data_end)})
    run_file(con, "gold/22_gold_daily.sql", {"split_case": split_case_sql(cfg)})


# ============================================================== orchestration
class Pipeline:
    def __init__(self, cfg: dict[str, Any], lineage: Lineage, start: dt.date, end: dt.date,
                 gold_start: dt.date, gold_end: dt.date, force: bool = False):
        self.cfg, self.lin, self.force = cfg, lineage, force
        self.start, self.end = start, end
        self.gold_start, self.gold_end = gold_start, gold_end
        self.p = paths(cfg)
        self.qr = qc.QualityReport()
        self.pin = load_source_pin(cfg)
        self.lin.data["source"] = {k: self.pin.get(k) for k in
                                   ("metadata_path", "snapshot_id", "snapshot_timestamp")}
        self.lin.data["date_range"] = {"start": start, "end": end,
                                       "gold_start": gold_start, "gold_end": gold_end}

    # ---------------------------------------------------------------- Silver
    def run_silver(self) -> None:
        from drive_failure.db import connect

        con = None
        snapshot = self.pin["snapshot_id"]
        all_daily: dict[str, int] = {}
        for m_start, m_end in months(self.start, self.end):
            key = month_key(m_start)
            man = read_manifest(self.p["silver_daily"], m_start)
            if (man and not self.force and man.get("snapshot_id") == snapshot
                    and man.get("start") == m_start.isoformat()
                    and man.get("end") == m_end.isoformat()):
                print(f"silver {key}: already built, skipping (use --force to rebuild)")
                self._record_silver_month(key, man, skipped=True)
                all_daily.update(man["bronze_daily_counts"])
                continue
            if con is None:
                con = connect(self.cfg, remote=True)
                t0 = time.perf_counter()
                warnings = create_bronze_view(con, self.cfg, self.pin)
                self.lin.data["warnings"].extend(warnings)
                avail = {r[0] for r in con.execute("DESCRIBE bronze.drivestats").fetchall()}
                qc.bronze_required_columns(self.qr, avail)
                self.qr.raise_if_critical("schema")
                self.lin.timing("bronze_view", time.perf_counter() - t0)

            t0 = time.perf_counter()
            run_file(con, "bronze/01_extract_month.sql", {
                "bronze": "bronze.drivestats", "start": date_lit(m_start),
                "end": date_lit(m_end)})
            t_extract = time.perf_counter() - t0
            bronze_rows = con.execute("SELECT count(*) FROM bronze_month").fetchone()[0]
            exact_dups, key_dups = con.execute("""
                SELECT (SELECT count(*) FROM bronze_month)
                         - (SELECT count(*) FROM (SELECT DISTINCT * FROM bronze_month)),
                       count(*) - count(DISTINCT (serial_number, date))
                FROM bronze_month""").fetchone()
            daily = qc.bronze_month_checks(self.qr, con, "bronze_month", m_start, m_end, key)
            self.qr.raise_if_critical(key)

            t1 = time.perf_counter()
            silver_transform(con, self.cfg, "bronze_month")
            silver_rows = con.execute("SELECT count(*) FROM silver_daily_new").fetchone()[0]
            qc.silver_month_checks(self.qr, con, "silver_daily_new", bronze_rows, key_dups, key)
            self.qr.raise_if_critical(key)
            flags = month_flag_counts(con, "silver_daily_new")
            man = {
                "snapshot_id": snapshot, "start": m_start.isoformat(), "end": m_end.isoformat(),
                "bronze_rows": bronze_rows, "silver_rows": silver_rows,
                "duplicates_removed": key_dups, "exact_duplicates": exact_dups,
                "flagged_rows": flags, "bronze_daily_counts": daily,
                "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "git_commit": self.lin.data["git"]["commit"],
                "timings_s": {"bronze_extract": round(t_extract, 1),
                              "silver_transform": round(time.perf_counter() - t1, 1)},
            }
            write_partition(con, "silver_daily_new", self.p["silver_daily"], m_start, man)
            man["timings_s"]["total"] = round(time.perf_counter() - t0, 1)
            con.execute("DROP TABLE bronze_month; DROP TABLE silver_daily_new")
            print(f"silver {key}: bronze {bronze_rows:,} -> silver {silver_rows:,} rows "
                  f"({key_dups:,} duplicates removed) in {man['timings_s']['total']}s")
            self._record_silver_month(key, man, skipped=False)
            all_daily.update(daily)

        qc.bronze_daily_count_warnings(self.qr, all_daily,
                                       float(self.cfg["quality"]["bronze_daily_count_tolerance"]))
        if con is not None:
            con.close()
        self._build_silver_range()

    def _record_silver_month(self, key: str, man: dict[str, Any], skipped: bool) -> None:
        rc = self.lin.data["row_counts"]
        rc["bronze"][key] = man["bronze_rows"]
        rc["silver"][key] = man["silver_rows"]
        self.lin.data["duplicates_removed"][key] = {
            "key_duplicates": man["duplicates_removed"],
            "exact_duplicates": man["exact_duplicates"]}
        self.lin.data["flagged_rows"][key] = man["flagged_rows"]
        self.lin.data["timings_s"][f"silver_{key}"] = (
            "skipped (already built)" if skipped else man["timings_s"])

    def silver_files(self, start: dt.date, end: dt.date) -> list[Path]:
        files = []
        for m_start, _ in months(start, end):
            f = partition_dir(self.p["silver_daily"], m_start) / "part-0.parquet"
            if not f.exists():
                raise FileNotFoundError(f"Silver month {month_key(m_start)} not built: {f}")
            files.append(f)
        return files

    def _silver_range_view(self, con) -> None:
        rel = parquet_relation(self.silver_files(self.start, self.end))
        con.execute(f"""CREATE OR REPLACE TEMP VIEW silver_daily_range AS
            SELECT * FROM {rel}
            WHERE date BETWEEN {date_lit(self.start)} AND {date_lit(self.end)}""")

    def _build_silver_range(self) -> None:
        from drive_failure.db import connect

        t0 = time.perf_counter()
        con = connect(self.cfg, remote=False)
        self._silver_range_view(con)
        data_end = con.execute("SELECT max(date) FROM silver_daily_range").fetchone()[0]
        silver_range_tables(con, "silver_daily_range", data_end)
        qc.silver_range_checks(self.qr, con)
        self.qr.raise_if_critical("range")
        root = self.p["silver_range"]
        for t in ("failure_events", "drive_registry", "smart_first_nonzero"):
            write_single(con, t, root / t / f"{t}.parquet")
        stats = con.execute("""
            SELECT (SELECT count(*) FROM failure_events),
                   (SELECT count(*) FROM failure_events WHERE n_failure_rows > 1),
                   (SELECT count(*) FROM drive_registry),
                   (SELECT count(*) FROM silver_daily_telemetry WHERE flag_post_failure)
        """).fetchone()
        status = dict(con.execute(
            "SELECT terminal_status, count(*) FROM drive_registry GROUP BY 1").fetchall())
        manifest = {"start": self.start.isoformat(), "end": self.end.isoformat(),
                    "data_end": data_end.isoformat(), "snapshot_id": self.pin["snapshot_id"],
                    "failure_events": stats[0], "failed_drives_reappearing": stats[1],
                    "drives": stats[2], "post_failure_rows": stats[3],
                    "terminal_status": status}
        (root / "_range_manifest.json").write_text(json.dumps(manifest, indent=2))
        self.lin.data["row_counts"]["silver"]["range_tables"] = manifest
        self.lin.timing("silver_range_tables", time.perf_counter() - t0)
        print(f"silver range tables: {stats[0]:,} failure events, {stats[2]:,} drives, "
              f"{stats[3]:,} post-failure rows, status {status}")
        con.close()

    # ------------------------------------------------------------------ Gold
    def load_silver_range(self, con) -> dict[str, Any]:
        root = self.p["silver_range"]
        man_path = root / "_range_manifest.json"
        man = json.loads(man_path.read_text()) if man_path.exists() else None
        if not man or (man["start"], man["end"]) != (self.start.isoformat(), self.end.isoformat()):
            raise RuntimeError(
                f"Silver range tables were not built for {self.start} -> {self.end} "
                f"(found {man and (man['start'], man['end'])}): run `dfp silver` for this range.")
        for t in ("failure_events", "drive_registry", "smart_first_nonzero"):
            con.execute(f"CREATE OR REPLACE TEMP TABLE {t} AS "
                        f"SELECT * FROM read_parquet({sql_path(root / t / f'{t}.parquet')})")
        return man

    def run_gold(self) -> None:
        from drive_failure.db import connect

        con = connect(self.cfg, remote=False)
        range_man = self.load_silver_range(con)
        data_end = d(range_man["data_end"])
        fingerprint = {"snapshot_id": self.pin["snapshot_id"], "start": self.start.isoformat(),
                       "end": self.end.isoformat(), "data_end": data_end.isoformat()}
        lookback = int(self.cfg["features"]["lookback_days"])
        for m_start, m_end in months(self.gold_start, self.gold_end):
            key = month_key(m_start)
            man = read_manifest(self.p["gold_daily"], m_start)
            if man and not self.force and man.get("fingerprint") == fingerprint:
                print(f"gold {key}: already built, skipping (use --force to rebuild)")
                self.lin.data["row_counts"]["gold"][key] = man["rows"]
                self.lin.data["timings_s"][f"gold_{key}"] = "skipped (already built)"
                continue
            t0 = time.perf_counter()
            lb_start = max(self.start, m_start - dt.timedelta(days=lookback))
            rel = parquet_relation(self.silver_files(lb_start, m_end))
            con.execute(f"CREATE OR REPLACE TEMP VIEW silver_daily_window AS SELECT * FROM {rel}")
            run_file(con, "silver/14_silver_view.sql", {"silver_daily": "silver_daily_window"})
            gold_transform(con, self.cfg, "silver_daily_telemetry", m_start, m_end, data_end)
            qc.gold_month_checks(self.qr, con, "gold_daily", self.cfg["splits"],
                                 m_start, m_end, f"gold {key}")
            self.qr.raise_if_critical(f"gold {key}")
            rows = con.execute("SELECT count(*) FROM gold_daily").fetchone()[0]
            status = dict(con.execute(
                "SELECT label_status, count(*) FROM gold_daily GROUP BY 1").fetchall())
            man = {"fingerprint": fingerprint, "rows": rows, "label_status": status,
                   "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                   "git_commit": self.lin.data["git"]["commit"]}
            write_partition(con, "gold_daily", self.p["gold_daily"], m_start, man)
            con.execute("DROP TABLE gold_daily; DROP TABLE gold_labels; DROP TABLE gold_features")
            took = round(time.perf_counter() - t0, 1)
            self.lin.data["row_counts"]["gold"][key] = rows
            self.lin.data["timings_s"][f"gold_{key}"] = took
            print(f"gold {key}: {rows:,} rows in {took}s, label_status {status}")

        # Gold entities: drive (identity only) and failure event.
        root = self.p["gold"]
        con.execute("""CREATE OR REPLACE TEMP TABLE gold_drive AS
            SELECT serial_number, model_clean, manufacturer, capacity_tb, first_seen
            FROM drive_registry""")
        write_single(con, "gold_drive", root / "drive" / "drive.parquet")
        con.execute("""CREATE OR REPLACE TEMP TABLE gold_failure_event AS
            SELECT serial_number, first_failure_date, model_clean, manufacturer, n_failure_rows
            FROM failure_events""")
        write_single(con, "gold_failure_event", root / "failure_event" / "failure_event.parquet")
        con.close()

    # --------------------------------------------------------------- Summary
    def gold_files(self) -> list[Path]:
        files = []
        for m_start, _ in months(self.gold_start, self.gold_end):
            f = partition_dir(self.p["gold_daily"], m_start) / "part-0.parquet"
            if f.exists():
                files.append(f)
        return files

    def run_summary(self, cost: dict[str, Any]) -> list[tuple]:
        from drive_failure.db import connect

        con = connect(self.cfg, remote=False)
        self.load_silver_range(con)
        run_file(con, "gold/23_summary.sql", {"gold_daily": parquet_relation(self.gold_files())})
        out = self.p["gold"] / "summary"
        out.mkdir(parents=True, exist_ok=True)
        write_single(con, "gold_summary", out / "summary.parquet")
        con.execute(f"COPY gold_summary TO {sql_path(out / 'summary.csv')} (HEADER)")
        cur = con.execute("SELECT * FROM gold_summary")
        cols = [c[0] for c in cur.description]
        rows = cur.fetchall()

        # KPI baseline (run to failure): failure events per year x (drive + unplanned cost).
        per_year = dict(con.execute("""SELECT year(first_failure_date), count(*)
            FROM failure_events GROUP BY 1 ORDER BY 1""").fetchall())
        unit = cost["drive_price_usd"] + cost["unplanned_failure_cost_usd"]
        baseline = {
            "cost_table": cost["file"],
            "cost_per_unplanned_failure_usd": unit,
            "failure_events_per_year": per_year,
            "run_to_failure_cost_usd": {y: n * unit for y, n in per_year.items()},
        }
        (out / "baseline.json").write_text(json.dumps(baseline, indent=2, default=str))
        con.close()
        self.lin.data["summary"] = {"columns": cols, "rows": rows, "baseline": baseline}
        return [tuple(cols), *rows]
