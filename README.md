# drive-failure-prediction

Predicting **which hard drives will fail in the next 30 days** on Backblaze Drive Stats, so
a storage provider can replace drives in a planned way instead of after an unplanned
failure.

UPM - Data Processes - Group 12. This repository covers:

- the **data pipeline**: a reproducible DuckDB Bronze → Silver → Gold build of the
  training, validation and test data;
- the **WP3 modelling**: candidate models compared on a cost-aware, drive-level replay
  (Task 3) and a single evaluation of the selected model on 2025 (Task 4);
- the **WP3 explainability**: what drives each flag, an explanation card per alert, the
  model's blind spots, and a one-page [model card](docs/model_card.md).

## Architecture

```mermaid
flowchart LR
    subgraph SRC["Backblaze B2 · public Iceberg table"]
        ICE[("drivestats<br/>Apache Iceberg<br/>pinned snapshot")]
    end
    subgraph BRONZE["Bronze · remote view, no copy"]
        BV["bronze.drivestats<br/>about 30 columns read by name<br/>date filter → partition pruning"]
    end
    subgraph SILVER["Silver · local Parquet, year=/month="]
        S1["daily_telemetry<br/>safe casts · model names<br/>flags · dedup"]
        S2["failure_events<br/>first failure per drive"]
        S3["drive_registry<br/>LABEL-ONLY"]
        S4["smart_first_nonzero"]
    end
    subgraph GOLD["Gold · local Parquet, year=/month="]
        G1["daily<br/>features · labels · split"]
        G2["drive · failure_event"]
        G3["summary · KPI baseline"]
    end
    ICE --> BV -->|"month by month<br/>quality gate"| S1
    S1 --> S2 & S3 & S4
    S1 -->|"month by month<br/>quality gate"| G1
    S2 & S3 & S4 --> G1
    S2 & S3 --> G2
    G1 --> G3
    COST[/"config/costs/<br/>cost_table_*.csv"/] --> G3
    subgraph MODEL["Modeling · WP3"]
        M1["training sample<br/>all positives + 2% hashed negatives"]
        M2["candidates<br/>logreg · RF · LightGBM"]
        M3["calibration<br/>prior correction · isotonic"]
        M4["val replay<br/>cost · τ · bootstrap CIs"]
        M5[/"models/selection.json<br/>frozen"/]
        M6["test 2025<br/>run once"]
        M7["explain<br/>families · cards · stability"]
    end
    G1 --> M1 --> M2 --> M3 --> M4 --> M5 --> M6 --> M7
    COST --> M4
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

- **Modelling:** SQL in `sql/model/` samples and reads Gold month by month; Python
  (`src/drive_failure/modeling/`) trains, calibrates and replays. Settings live in
  `config/modeling.yaml`; runs are tracked in MLflow (`mlruns/`) and in `runs/`.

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
`s3.us-west-004.backblazeb2.com` (pipeline only), and 16 GB of RAM. DuckDB uses up to
10 GB; change `duckdb.memory_limit` in `config/pipeline.yaml` if needed. Disk: about 12 GB
for Silver + Gold, plus about 6 GB for modelling (val predictions of every grid point
~2.5 GB, test predictions ~3 GB, models ~60 MB).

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

Modelling (WP3), after the full build. Times are from the reference laptop (8 cores):

```bash
uv run dfp model sample               # training sample + never-alert check (~4 min)
uv run dfp model train --all          # all candidates and grid points, val only (~50 min)
uv run dfp model compare              # val table, bootstrap CIs by drive (~20 s)
uv run dfp model select               # D16 rule -> models/selection.json (seconds)
uv run dfp model test                 # once only; a second run needs --force (~30 min)
uv run dfp model explain --part all   # explainability, frozen model (~70 min; see below)
uv run dfp model report               # figures + model_selection.md, test_evaluation.md,
                                      #   explainability.md
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse the runs
```

`dfp model explain` parts can run alone and cache their results: `--part global` (~9 min,
all of val), `--part local` (~21 min, every 2025 alert and miss), `--part stability`
(~39 min: 30 bootstrap refits + LightGBM TreeSHAP; needs `global` first). `--force`
recomputes. About 0.3 GB of extra disk in `data/explanations/`.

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
data/modeling/                     training sample, encoder stats, window facts
data/predictions/<run_id>/{val,test}/year=YYYY/month=MM/part-0.parquet
models/<run_id>/                   model, encoders, calibrator, meta, per-drive outcomes
models/{comparison,selection,test_results}.json
models/<run_id>/explain/           families, reference, t*, global, local, stability, agreement
data/explanations/<run_id>/        test_alerts.parquet, test_missed.parquet, val caches
mlruns/                            MLflow (SQLite + artifacts)
runs/<timestamp>.json              lineage
```

`drive_registry` is **label-only**: its `last_seen` and `terminal_status` are future
information and never become Gold features. A quality check enforces this.

## KPI (used in WP3)

Total cost = TP × $300 + FP × $300 + FN × ($300 + $1,500), with prices taken from the
versioned cost table in `config/costs/`. The run-to-failure baseline is recomputed from this
snapshot's failure events (decision D5) and written to `data/gold/summary/baseline.json`:
2025 = 4,306 failure events × $1,800 = **$7,750,800**. Full-run results are in
[`docs/run_report.md`](docs/run_report.md).

## Results

Replay cost (D14): one alert per drive, $300 per replacement, $1,800 per unplanned
failure. CIs: 1,000 bootstrap resamples by drive.

| | Val (2024-10 → 11, 680 failures) | Test (2025, 4,306 failures) |
|---|---:|---:|
| Run to failure | $1,224,000 | $7,750,800 |
| SMART rule (alert on any critical counter > 0) | $6,832,500 | $11,627,100 |
| **Selected: logistic regression (B), τ = 0.177** | **$1,013,400** [$0.94M, $1.09M] | **$5,772,000** [$5.58M, $5.96M] |
| Savings vs run to failure | 17.2% [14.0%, 20.7%] | **25.5%** [24.3%, 26.8%] |
| Failures prevented (TP + early in window) | 35.9% | 38.2% |

- **Task 3** ([`docs/model_selection.md`](docs/model_selection.md)): four models (logistic
  regression, random forest, two LightGBM) all save 17–20% on val and cannot be told apart
  with 680 failures. The pre-registered rule (D16) picks the simplest one.
- **Task 4** ([`docs/test_evaluation.md`](docs/test_evaluation.md)): on 2025 the model
  beats run to failure and the SMART rule, with both paired 95% CIs below zero
  (**H1 supported**). Test saves more than val mainly because a one-year window counts
  failures prevented by early alerts; the like-for-like prevented rate is 36% vs 38%.
  Recall is weak for drives that do not report SMART 187/188 (Toshiba, WDC, HGST).
- WP1 quoted $7.45M (4,137 failures in an older data release); this snapshot has 4,306
  failures in 2025 (D5).

## Explainability

What makes the selected model flag a drive, and when to override it
([`docs/explainability.md`](docs/explainability.md), [`docs/model_card.md`](docs/model_card.md)).

- **Top drivers are the drive's own error counters:** any critical SMART counter above 0,
  pending sectors (197), reallocated sectors (5) and reported uncorrectable errors (187).
  Shuffling one of them raises the val cost by $40k–$93k; age, capacity or drive model
  by $5k–$14k. Every flag decomposes exactly into these groups, and its card names the one
  change that would have avoided it.
- **H2 partly supported** (197, 5 and 187 rank 2–4 by cost; 198 and 188 are weak and
  unstable). **H3 not supported** (age ranks 8 of 9; drive model shifts the baseline but
  ranks 6).
- **Blind spot:** Toshiba, WDC and HGST drives do not report SMART 187/188, so the model
  sees only 3 of its 5 critical signals for them. It caught 7–13% of their 2025 failures
  (Seagate 35%), and 77% of missed failures are such drives. Their missing-value flags
  act as a maker proxy (+0.66 log-odds vs Seagate) but are not the cause.
- **Stability:** across 30 bootstrap refits 7 of 9 families keep their rank and sign;
  command timeouts (188) and offline uncorrectable sectors (198) flip sign in 27% and 50%
  of refits, and the first 198 sector even *lowers* the score (an imputation artifact,
  D38).
- **Second opinion:** LightGBM (A), with 14 more SMART counters, ranks the drivers of the
  alerts almost identically (Spearman ρ = 0.97); the extra counters add little.

![Global family importance](docs/figures/explain_global_importance.png)

## Data licence and citation

The data is **Backblaze Drive Stats**, © Backblaze, Inc., from
<https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data>.
Backblaze allows free use of the data as long as **Backblaze is cited as the source** and
**the data is not sold**. This repository contains no data files: Silver, Gold and run
outputs stay local and are git-ignored. If you use the outputs, cite:

> Backblaze, Inc. *Backblaze Drive Stats - Hard Drive Test Data*.
> https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

The code is our own coursework, released under the [MIT licence](LICENSE). The licence
covers the code only; the Backblaze data keeps its own terms above.
