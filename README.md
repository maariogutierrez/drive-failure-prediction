# drive-failure-prediction

A reproducible batch pipeline that turns Backblaze Drive Stats into a clean, tested dataset
for predicting **which hard drives will fail in the next 30 days**. That lets a storage
provider replace drives in a planned way instead of after an unplanned failure.

UPM - Data Processes - Group 12. This repository covers the data pipeline: the training,
validation and test data for WP3. Model training is out of scope.

## Architecture

```mermaid
flowchart LR
    subgraph Backblaze B2 - public Iceberg table
        ICE[("drivestats<br/>Apache Iceberg<br/>pinned snapshot")]
    end
    subgraph Bronze - remote view, no copy
        BV["bronze.drivestats<br/>~30 columns read by name<br/>date filter → partition pruning"]
    end
    subgraph Silver - local Parquet, year=/month=
        S1["daily_telemetry<br/>safe casts · model names<br/>flags · dedup"]
        S2["failure_events<br/>first failure per drive"]
        S3["drive_registry<br/>LABEL-ONLY"]
        S4["smart_first_nonzero"]
    end
    subgraph Gold - local Parquet, year=/month=
        G1["daily<br/>features · labels · split"]
        G2["drive · failure_event"]
        G3["summary · KPI baseline"]
    end
    ICE --> BV -->|"month by month<br/>quality gate"| S1
    S1 --> S2 & S3 & S4
    S1 & S2 & S3 & S4 -->|"month by month<br/>quality gate"| G1
    S2 & S3 --> G2
    G1 --> G3
    COST[/"config/costs/<br/>cost_table_*.csv"/] --> G3
```

- **Engine:** DuckDB only, fully open source. All transformations are plain DuckDB SQL
  files in `sql/`; Python (`src/drive_failure/`) only orchestrates.
- **Source:** Backblaze's public Apache Iceberg table, queried remotely. The snapshot is
  **pinned** in `config/source.yaml`, so every run reads exactly the same data.
- **Quality gates:** checks run on every load, and a critical failure stops the next layer
  (`quality.py`).
- **Lineage:** every CLI run writes `runs/<timestamp>.json` with the git commit, snapshot,
  date range, cost-table version, row counts, flags, check results and timings.
- **Idempotent and resumable:** each month is written atomically. Months already built are
  skipped unless you pass `--force`.

Design decisions and deviations from WP2 are in [`docs/decisions.md`](docs/decisions.md).
Every column is described in [`docs/data_dictionary.md`](docs/data_dictionary.md). The
source profile and WP1 reconciliation are in [`docs/source_check.md`](docs/source_check.md).

## Data range and splits

The pipeline reads **2023-12-01 → 2026-01-31**. December 2023 is only a 30-day feature
warm-up, and January 2026 is only used to label December 2025. Gold rows run from
2024-01-01 to 2025-12-31:

| split | rows dated | purpose |
|---|---|---|
| train | 2024-01-01 → 2024-08-31 | fit |
| purge | 2024-09-01 → 2024-09-30 | stops train label windows reaching val |
| val | 2024-10-01 → 2024-11-30 | tune |
| gap | 2024-12-01 → 2024-12-31 | stops val label windows reaching test |
| test | 2025-01-01 → 2025-12-31 | final evaluation |

## How to run

Requirements: Linux or macOS, [uv](https://docs.astral.sh/uv/), network access to
`s3.us-west-004.backblazeb2.com`, about 12 GB of free disk and 16 GB of RAM. DuckDB uses up
to 10 GB; change `duckdb.memory_limit` in `config/pipeline.yaml` if needed.

```bash
uv sync                               # Python 3.12 + pinned dependencies
cp .env.example .env                  # then paste the public read-only key (see below)

uv run dfp check-source               # Step 0: pin the latest snapshot, write docs/source_check.md
uv run dfp build --dev                # dev: read 2023-12 → 2024-02, Gold for 2024-01 only
uv run dfp build --start 2023-12-01 --end 2026-01-31   # full run, about 1 hour
uv run dfp summary --start 2023-12-01 --end 2026-01-31 # per-split counts + KPI baseline

uv run pytest                         # synthetic tests, no network
uv run pytest -m data                 # extra checks on your local data/gold
uv run ruff check
```

Other commands: `dfp silver …` and `dfp gold …` run one layer each. `--force` rebuilds
months that are already built. `dfp check-source` re-pins to the newest snapshot; commit the
new `config/source.yaml` so runs stay reproducible.

**Credentials.** Backblaze publishes a shared **read-only** application key for the Drive
Stats Iceberg bucket on its
[Hard Drive Test Data page](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).
Put it in `.env` as `B2_KEY_ID` and `B2_APPLICATION_KEY`. `.env` is git-ignored; never
commit credentials.

**Troubleshooting.** If `check-source` fails with *Could not resolve hostname* for
`s3.us-west-004.backblazeb2.com`, your DNS resolver may be filtering `backblazeb2.com`
(some ISPs do). Check with `nslookup s3.us-west-004.backblazeb2.com 1.1.1.1`. If a public
resolver answers, switch your DNS, e.g. to Quad9 with DNS-over-TLS.

## Outputs (local, git-ignored)

```
data/silver/daily_telemetry/year=YYYY/month=MM/part-0.parquet   + _manifest.json
data/silver/{failure_events,drive_registry,smart_first_nonzero}/
data/gold/daily/year=YYYY/month=MM/part-0.parquet               + _manifest.json
data/gold/{drive,failure_event,summary}/
runs/<timestamp>.json                                           lineage
```

`drive_registry` is **label-only**: its `last_seen` and `terminal_status` are future
information and never become Gold features. A quality check enforces this.

## KPI (used in WP3)

Total cost = TP × $300 + FP × $300 + FN × ($300 + $1,500), with prices taken from the
versioned cost table in `config/costs/`. The run-to-failure baseline is recomputed from this
snapshot's failure events (decision D5) and written to `data/gold/summary/baseline.json`:
2025 = 4,306 failure events × $1,800 = **$7,750,800**. Full-run results are in
[`docs/run_report.md`](docs/run_report.md).

## Data licence and citation

The data is **Backblaze Drive Stats**, © Backblaze, Inc., from
<https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data>.
Backblaze allows free use of the data as long as **Backblaze is cited as the source** and
**the data is not sold**. This repository contains no data files: Silver, Gold and run
outputs stay local and are git-ignored. If you use the outputs, cite:

> Backblaze, Inc. *Backblaze Drive Stats - Hard Drive Test Data*.
> https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

The code in this repository is our own coursework.
