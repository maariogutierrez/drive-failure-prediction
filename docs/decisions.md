# Decisions log

Decisions made for the WP3 data pipeline, including deviations from WP2.

## D1 - Bronze is a remote view, not a local copy (deviates from WP2)

- **WP2 said:** raw data is kept on our own storage.
- **Now:** Bronze is a DuckDB view over Backblaze's public Apache Iceberg table, queried
  remotely. Only Silver and Gold are materialized locally (Parquet, `year=/month=`).
- **Why:** less local disk (the raw table has ~180 columns, we need ~30), and the raw data
  is already versioned by Iceberg snapshots, so a pinned snapshot gives the same
  reproducibility as a local copy.
- **Cost:** every Silver build needs network access to Backblaze B2.

## D2 - Pin the Iceberg snapshot

`dfp check-source` lists `s3://drivestats-iceberg/drivestats/metadata/`, takes the latest
`*.metadata.json` and writes its path, snapshot id and timestamp to `config/source.yaml`.
Every pipeline run reads exactly that file. Version guessing (`version='?'`,
`unsafe_enable_version_guessing`) is used only in discovery, as a cross-check.

## D3 - Scope

Only the data for training / validation / test is built (2023-12-01 -> 2026-01-31 read,
Gold written for 2024-01 -> 2025-12). No daily job, cron, dashboard, Jira, MLflow or model
training.

## D4 - Gold includes the WP3 feature set, labels and split flags

Gold = WP2 Gold entities (drive, daily drive record, failure event) plus features, labels
and the split column. December 2023 is a feature warm-up only; January 2026 is a label
look-ahead only.

## D5 - KPI baseline recomputed from this snapshot (deviates from WP1)

- **WP1 said:** 4,137 failures in 2025 -> run-to-failure baseline ~ $7.45M.
- **Source check found:** 4,327 failure rows (4,310 distinct drives) in 2025 in the pinned
  snapshot (2024 matches WP1 exactly: 4,664). WP1 most likely counted an earlier release.
- **Decision (agreed at Checkpoint 1):** the baseline is recomputed from the pipeline's own
  failure events (first failure per drive) x (drive price + unplanned-failure cost) from the
  current cost table. `dfp summary` writes it to `data/gold/summary/baseline.json`.
- **Result (full run):** 4,306 failure events in 2025 x $1,800 = **$7,750,800**
  (WP1: 4,137 x $1,800 ~ $7.45M). See `docs/run_report.md`.

## D6 - Extra source columns are not carried

`datacenter`, `cluster_id`, `pod_id`, `pod_slot_num`, `vault_id`, `is_legacy_format` exist
in the source but are not projected into Bronze (agreed at Checkpoint 1).

## D7 - Labels come from failure_events + registry, not from look-ahead Silver rows

The spec reads Silver for [M start - 31 d, M end + 30 d]. Labels only need each drive's first
failure date and last-seen date, which `failure_events` and `drive_registry` already hold for
the whole range. Gold therefore reads Silver only for [M start - 31 d, M end] (features), and
the look-ahead comes from those two tables. The result is the same; less data is read.

## D8 - Feature definitions that needed a precise rule

- **Deltas** (`*_delta_{1,7,30}d`): value at t minus the value at the latest row with
  date <= t - k (ASOF join). NULL if that row is more than 31 days before t, so every day of
  a month sees the same look-back depth.
- **n_increase_days_30d**: number of days in [t-29, t] whose value is higher than on the
  previous *calendar* day. A day whose previous day is missing does not count (gaps are
  never counted as increases).
- **days_since_first_nonzero**: t minus the first date with value > 0, if that date <= t.
  History is truncated at 2023-12-01 (start of the read range).
- **is_missing_smart_<x>** is built for the Model B key set (5, 9, 187, 188, 197, 198).
  For SMART 9, an *invalid* value is flagged by `flag_poh_invalid`, not as missing.

## D9 - flag_post_failure is computed in a Silver view

Daily telemetry is materialized month by month, but the post-failure flag needs the whole
range (the first failure may be in an earlier month). `sql/silver/14_silver_view.sql`
adds `flag_post_failure` on read by joining `failure_events`; Gold uses it as
`label_status = 'post_failure'`. Rows are never deleted.

## D10 - Transient in-memory Bronze month

Each month is read from Iceberg once into an in-memory temp table, checked (every day
present, duplicates) and transformed. It is never written to disk, so D1 still holds.
