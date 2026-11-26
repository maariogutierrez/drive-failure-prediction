"""Step 0 - source check (`dfp check-source`).

1. Lists the Iceberg metadata files on Backblaze B2, picks the latest one and
   pins it (path, snapshot id, timestamp) in config/source.yaml.
2. Profiles the remote table and writes docs/source_check.md.

Version guessing (version='?') is only used here, as a cross-check of the
discovery. The pipeline itself always reads the pinned metadata file.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path
from typing import Any

from drive_failure.config import PROJECT_ROOT, save_source_pin
from drive_failure.db import _sql_str, connect

REPORT_PATH = PROJECT_ROOT / "docs" / "source_check.md"

WP1 = {"drive_days_2024": 105_379_761, "drives_2024": 330_927, "models_2024": 87,
       "failures_2024": 4_664, "failures_2025": 4_137}

PROFILE_START, PROFILE_END = "2023-12-01", "2026-01-31"
PERF_MONTH = ("2024-06-01", "2024-06-30")
BASE_COLUMNS = ["date", "serial_number", "model", "capacity_bytes", "failure"]


class SourceCheckError(RuntimeError):
    pass


def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def needed_columns(cfg: dict[str, Any]) -> list[str]:
    """The ~30 columns the pipeline projects from Bronze."""
    smart = cfg["smart"]
    raw = sorted(set(smart["key"]) | set(smart["secondary"]))
    cols = BASE_COLUMNS + [f"smart_{n}_raw" for n in raw]
    cols += [f"smart_{n}_normalized" for n in smart["key"]]
    return cols


# ----------------------------------------------------------------- discovery
def _metadata_version(path: str) -> int:
    m = re.match(r"^v?(\d+)", Path(path).name)
    return int(m.group(1)) if m else -1


def discover(con, cfg: dict[str, Any]) -> dict[str, Any]:
    src = cfg["source"]
    table_root = f"s3://{src['bucket']}/{src['prefix']}"
    listing = con.execute(
        "SELECT filename, size, last_modified FROM read_blob(?)",
        [f"{table_root}/metadata/*.metadata.json"],
    ).fetchall()
    if not listing:
        raise SourceCheckError(f"No *.metadata.json files under {table_root}/metadata/")
    listing.sort(key=lambda r: (_metadata_version(r[0]), r[2]))
    latest_path, latest_size, latest_mtime = listing[-1]

    meta = json.loads(con.execute("SELECT content FROM read_text(?)", [latest_path]).fetchone()[0])
    snap_id = meta.get("current-snapshot-id")
    snap = next((s for s in meta.get("snapshots", []) if s.get("snapshot-id") == snap_id), {})
    ts_ms = snap.get("timestamp-ms")

    # Does the metadata reference the files where they actually are?
    allow_moved = False
    try:
        con.execute(f"SELECT 1 FROM iceberg_scan({_sql_str(latest_path)}) LIMIT 1").fetchall()
    except Exception as first_err:  # noqa: BLE001 - report exact error below
        try:
            con.execute(
                f"SELECT 1 FROM iceberg_scan({_sql_str(latest_path)}, "
                "allow_moved_paths=true) LIMIT 1"
            ).fetchall()
            allow_moved = True
        except Exception as second_err:  # noqa: BLE001
            raise SourceCheckError(
                f"Iceberg read failed.\n  plain: {first_err}\n"
                f"  allow_moved_paths=true: {second_err}"
            ) from second_err

    # Cross-check with version guessing (discovery only, never in the pipeline).
    guessed = None
    try:
        con.execute("SET unsafe_enable_version_guessing = true")
        row = con.execute(
            f"SELECT max(snapshot_id) FILTER (WHERE timestamp_ms = (SELECT max(timestamp_ms) "
            f"FROM iceberg_snapshots({_sql_str(table_root)}, version='?'))) "
            f"FROM iceberg_snapshots({_sql_str(table_root)}, version='?')"
        ).fetchone()
        guessed = row[0] if row else None
    except Exception as e:  # noqa: BLE001
        guessed = f"unavailable ({type(e).__name__}: {e})"
    finally:
        con.execute("SET unsafe_enable_version_guessing = false")

    spec_id = meta.get("default-spec-id")
    spec = next((s for s in meta.get("partition-specs", []) if s.get("spec-id") == spec_id), None)
    return {
        "metadata_path": latest_path,
        "metadata_size_bytes": int(latest_size),
        "metadata_last_modified": str(latest_mtime),
        "n_metadata_files": len(listing),
        "format_version": meta.get("format-version"),
        "snapshot_id": snap_id,
        "snapshot_timestamp": (
            dt.datetime.fromtimestamp(ts_ms / 1000, tz=dt.UTC).isoformat() if ts_ms else None
        ),
        "snapshot_summary": snap.get("summary", {}),
        "partition_spec": spec,
        "allow_moved_paths": allow_moved,
        "guessed_snapshot_id": guessed,
    }


# ----------------------------------------------------------------- measuring
def _try(con, sql: str) -> bool:
    try:
        con.execute(sql)
        return True
    except Exception:  # noqa: BLE001
        return False


def _http_log_bytes(con) -> tuple[int | None, int | None, int | None]:
    """(bytes received, GET requests, distinct parquet files touched) from DuckDB HTTP logs."""
    try:
        cur = con.execute("SELECT request, response FROM duckdb_logs_parsed('HTTP')")
        rows = cur.fetchall()
    except Exception:  # noqa: BLE001
        return None, None, None
    total, gets, files = 0, 0, set()
    for req, resp in rows:
        if not isinstance(req, dict) or str(req.get("type", "")).upper() != "GET":
            continue
        gets += 1
        url = str(req.get("url", ""))
        if ".parquet" in url:
            files.add(url.split("?")[0])
        headers = (resp or {}).get("headers") or {}
        headers = {str(k).lower(): v for k, v in dict(headers).items()}
        try:
            total += int(headers.get("content-length", 0))
        except (TypeError, ValueError):
            pass
    return total, gets, len(files)


def measure(con, sql: str) -> dict[str, Any]:
    """Run EXPLAIN ANALYZE (executes the query, results are not fetched) and measure it."""
    _try(con, "CALL truncate_duckdb_logs()")
    t0 = time.perf_counter()
    plan_rows = con.execute("EXPLAIN ANALYZE " + sql).fetchall()
    wall = time.perf_counter() - t0
    plan = "\n".join(str(r[-1]) for r in plan_rows)
    log_bytes, gets, files = _http_log_bytes(con)
    m = re.search(r"in:\s*([\d.]+\s*[KMGT]?i?B|[\d.]+\s*bytes)", plan)
    files_read = re.search(r"Total Files Read:\s*(\d+)", plan)
    return {
        "wall_s": round(wall, 1),
        "bytes_http_log": log_bytes,
        "http_gets": gets,
        "parquet_files_touched": files,
        "bytes_plan": m.group(1) if m else None,
        "files_read_plan": int(files_read.group(1)) if files_read else None,
        "plan": plan,
    }


# ----------------------------------------------------------------- report
def _fmt(n: Any) -> str:
    return f"{n:,}" if isinstance(n, int) else str(n)


def _human(nbytes: int | None) -> str:
    if nbytes is None:
        return "n/a"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024 or unit == "TB":
            return f"{nbytes:,.1f} {unit}"
        nbytes /= 1024
    return str(nbytes)


def _pct(ours: int, wp1: int) -> str:
    return f"{(ours - wp1) / wp1 * 100:+.2f}%"


def run(cfg: dict[str, Any], report_path: Path = REPORT_PATH) -> dict[str, Any]:
    t_start = time.perf_counter()
    out: list[str] = []
    log = print

    con = connect(cfg, remote=True)
    _try(con, "SET enable_external_file_cache = false")  # honest bytes for (a) vs (b)
    _try(con, "CALL enable_logging('HTTP')")

    log("Discovering latest Iceberg metadata file ...")
    pin = discover(con, cfg)
    save_source_pin(cfg, {
        "metadata_path": pin["metadata_path"],
        "snapshot_id": pin["snapshot_id"],
        "snapshot_timestamp": pin["snapshot_timestamp"],
        "format_version": pin["format_version"],
        "allow_moved_paths": pin["allow_moved_paths"],
        "discovered_at": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
    })
    scan = f"iceberg_scan({_sql_str(pin['metadata_path'])}"
    scan += ", allow_moved_paths=true)" if pin["allow_moved_paths"] else ")"
    log(f"  pinned {pin['metadata_path']} (snapshot {pin['snapshot_id']})")

    # --- schema
    schema = con.execute(f"DESCRIBE SELECT * FROM {scan}").fetchall()
    col_types = {r[0]: r[1] for r in schema}

    # --- data files (iceberg_metadata)
    md_rows = con.execute(f"SELECT * FROM iceberg_metadata({_sql_str(pin['metadata_path'])})")
    md_cols = [d[0] for d in md_rows.description]
    md = [dict(zip(md_cols, r, strict=True)) for r in md_rows.fetchall()]
    status_counts: dict[str, int] = {}
    for r in md:
        key = f"{r.get('content')}/{r.get('status')}"
        status_counts[key] = status_counts.get(key, 0) + 1
    live = {r["file_path"]: r for r in md
            if str(r.get("content", "DATA")).upper() == "DATA"
            and str(r.get("status", "")).upper() != "DELETED"}
    data_files = list(live.values())
    n_data_files = len(data_files)
    manifest_records = sum(int(r.get("record_count") or 0) for r in data_files)
    sample_paths = sorted(live)[:3]
    files_in_perf_month = sum(1 for p in live if f"date_month={PERF_MONTH[0][:7]}" in p)

    # --- totals
    log("Counting all rows / min-max date ...")
    t0 = time.perf_counter()
    min_d, max_d, total_rows = con.execute(
        f"SELECT min(date), max(date), count(*) FROM {scan}"
    ).fetchone()
    t_totals = time.perf_counter() - t0

    # --- monthly + yearly profile in one scan (GROUPING SETS)
    log(f"Profiling {PROFILE_START} .. {PROFILE_END} ...")
    t0 = time.perf_counter()
    prof = con.execute(
        f"""
        SELECT grouping(m) AS g_month, m, y,
               count(*) AS rows,
               count(DISTINCT serial_number) AS drives,
               count(DISTINCT model) AS models_raw,
               count(DISTINCT upper(regexp_replace(trim(model), '\\s+', ' ', 'g'))) AS models_norm,
               sum(TRY_CAST(failure AS INTEGER)) AS failures,
               count(DISTINCT date) AS days
        FROM (SELECT strftime(date, '%Y-%m') AS m, year(date) AS y, serial_number, model, failure,
                     date
              FROM {scan}
              WHERE date BETWEEN DATE '{PROFILE_START}' AND DATE '{PROFILE_END}')
        GROUP BY GROUPING SETS ((m), (y))
        ORDER BY g_month, m, y
        """
    ).fetchall()
    t_profile = time.perf_counter() - t0
    months = [r for r in prof if r[0] == 0]
    years = {r[2]: r for r in prof if r[0] == 1}
    month_set = {r[1] for r in months}
    jan26 = "2026-01" in month_set

    # --- performance and pruning
    log("Measuring one month: all columns vs needed columns ...")
    lo, hi = PERF_MONTH
    where = f"WHERE date BETWEEN DATE '{lo}' AND DATE '{hi}'"
    need = [c for c in needed_columns(cfg) if c in col_types]
    perf_a = measure(con, f"SELECT * FROM {scan} {where}")
    perf_b = measure(con, f"SELECT {', '.join(q(c) for c in need)} FROM {scan} {where}")

    # ================================================================ report
    out.append("# Source check - Backblaze Drive Stats (Iceberg)\n")
    out.append(f"Generated by `dfp check-source` on "
               f"{dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()}.\n")

    out.append("## Pinned snapshot\n")
    out.append("| item | value |\n|---|---|")
    for k in ("metadata_path", "snapshot_id", "snapshot_timestamp", "format_version",
              "n_metadata_files", "metadata_last_modified", "allow_moved_paths",
              "guessed_snapshot_id"):
        out.append(f"| {k} | `{pin[k]}` |")
    agree = str(pin["guessed_snapshot_id"]) == str(pin["snapshot_id"])
    out.append(f"\nVersion-guessing cross-check agrees with the pinned snapshot: **{agree}**.\n")
    out.append(f"Partition spec: `{json.dumps(pin['partition_spec'])}`\n")
    if pin["snapshot_summary"]:
        out.append("Snapshot summary: " + ", ".join(
            f"`{k}={v}`" for k, v in pin["snapshot_summary"].items()) + "\n")

    out.append("## Table size\n")
    out.append(f"- Rows (count(*)): **{_fmt(total_rows)}**; rows from manifests: "
               f"{_fmt(manifest_records)}")
    out.append(f"- Date range: **{min_d} -> {max_d}**")
    out.append(f"- Live data files (distinct paths in iceberg_metadata, status != DELETED): "
               f"**{_fmt(n_data_files)}** (manifest entries by content/status: {status_counts})")
    out.append(f"- Data files in partition `date_month={PERF_MONTH[0][:7]}`: "
               f"{files_in_perf_month}")
    out.append(f"- Sample data file paths: {', '.join(f'`{p}`' for p in sample_paths)}")
    out.append(f"- Time for full count/min/max: {t_totals:.1f} s\n")

    out.append("## Schema\n")
    out.append(f"{len(schema)} columns.\n")
    out.append("| # | column | type |\n|---|---|---|")
    for i, (name, typ, *_rest) in enumerate(schema, 1):
        out.append(f"| {i} | `{name}` | {typ} |")

    out.append("\n## Required SMART attributes\n")
    out.append("| attribute | set | raw column | normalized column |\n|---|---|---|---|")
    smart = cfg["smart"]
    for n in sorted(set(smart["key"]) | set(smart["secondary"])):
        group = "key" if n in smart["key"] else "secondary"
        raw = f"smart_{n}_raw"
        norm = f"smart_{n}_normalized"
        r = f"yes ({col_types[raw]})" if raw in col_types else "**MISSING**"
        nn = f"yes ({col_types[norm]})" if norm in col_types else "**MISSING**"
        out.append(f"| {n} | {group} | {r} | {nn} |")
    missing = [c for c in needed_columns(cfg) if c not in col_types]
    out.append(f"\nNeeded columns missing from the schema: {missing or 'none'}.\n")

    extra = [c for c in col_types if c not in BASE_COLUMNS and not c.startswith("smart_")]
    out.append("## Extra (non-SMART) columns\n")
    out.append(", ".join(f"`{c}` ({col_types[c]})" for c in extra) or "none")
    n_smart = sum(1 for c in col_types if c.startswith("smart_"))
    out.append(f"\nSMART columns in total: {n_smart}.\n")

    out.append(f"## Monthly profile {PROFILE_START} -> {PROFILE_END}\n")
    out.append(f"Profile scan time: {t_profile:.1f} s.\n")
    out.append("| month | days | rows | distinct drives | failures |\n|---|---:|---:|---:|---:|")
    for r in months:
        out.append(f"| {r[1]} | {r[8]} | {_fmt(r[3])} | {_fmt(r[4])} | {_fmt(r[7])} |")
    out.append("")
    if jan26:
        out.append("**January 2026 is present**: December 2025 rows can be fully labelled.\n")
    else:
        out.append("**January 2026 is NOT present.** December 2025 test rows will be "
                   "label-censored (`censored_period_end`) for every t where t + 30 days is "
                   "after the last available date.\n")

    out.append("## Performance and partition pruning\n")
    out.append(f"One month ({lo} -> {hi}), measured with `EXPLAIN ANALYZE`, external file "
               "cache disabled.\n")
    out.append("| query | wall time | bytes received (HTTP log) | GET requests | "
               "parquet files touched | files read (plan) |\n|---|---:|---:|---:|---:|---:|")
    for label, p in (("(a) all columns", perf_a), (f"(b) {len(need)} needed columns", perf_b)):
        out.append(f"| {label} | {p['wall_s']} s | {_human(p['bytes_http_log'])} | "
                   f"{_fmt(p['http_gets'])} | {_fmt(p['parquet_files_touched'])} | "
                   f"{_fmt(p['files_read_plan'])} |")
    touched = perf_b["files_read_plan"] or perf_b["parquet_files_touched"]
    if touched:
        pruned = touched < n_data_files
        verdict = "works" if pruned else "does NOT work"
        out.append(f"\nThe one-month query touched {touched} of {n_data_files} data files "
                   f"({files_in_perf_month} live files sit in that month's partition): "
                   f"partition/file pruning on `date` **{verdict}**.\n")
    else:
        out.append("\nFiles touched could not be measured from logs or the plan; see plan below.\n")
    out.append("<details><summary>EXPLAIN ANALYZE (b)</summary>\n\n```\n"
               + perf_b["plan"] + "\n```\n</details>\n")

    out.append("## Reconciliation with WP1\n")
    y24, y25 = years.get(2024), years.get(2025)
    out.append("| metric | this source | WP1 | difference |\n|---|---:|---:|---:|")
    if y24:
        for label, ours, ref in (
            ("2024 drive-days", y24[3], WP1["drive_days_2024"]),
            ("2024 unique drives", y24[4], WP1["drives_2024"]),
            ("2024 drive models (raw)", y24[5], WP1["models_2024"]),
            ("2024 drive models (normalized)", y24[6], WP1["models_2024"]),
            ("2024 failures", y24[7], WP1["failures_2024"]),
        ):
            out.append(f"| {label} | {_fmt(ours)} | {_fmt(ref)} | {_pct(ours, ref)} |")
    if y25:
        out.append(f"| 2025 failures | {_fmt(y25[7])} | {_fmt(WP1['failures_2025'])} | "
                   f"{_pct(y25[7], WP1['failures_2025'])} |")
    out.append(f"\nTotal wall time of the source check: {time.perf_counter() - t_start:.0f} s.\n")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(out))
    log(f"Report written to {report_path}")
    return {"pin": pin, "report": str(report_path)}
