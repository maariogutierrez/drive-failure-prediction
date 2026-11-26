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
