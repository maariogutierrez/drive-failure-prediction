# Full run report

Run `uv run dfp build --start 2023-12-01 --end 2026-01-31`. Lineage:
`runs/20261127T081659Z.json` (local, git-ignored).

| item | value |
|---|---|
| status | success: 108 quality checks, 0 critical failures, 1 warning check (2 days flagged) |
| code | commit `9b41a47` (clean tree) |
| source | snapshot `4666226617427032226` (2026-11-03), `metadata/00262-ea189fed-….metadata.json` |
| range read | 2023-12-01 → 2026-01-31 (Gold 2024-01-01 → 2025-12-31) |
| cost table | `config/costs/cost_table_2026-11-26.csv` ($300 drive, $1,500 unplanned failure) |
| disk | Silver 5.0 GB, Gold 5.9 GB |

Gold took ~74–178 s per month. Silver was built by an earlier run of the same command
(34–52 s per month, 18.5 min in total), and so were Gold 2024-01 → 2024-03; this run reused them (resumable).
Those 3 Gold manifests record commit `ac732fc`. The only code difference from `9b41a47` is the
INTEGER cast of `*_n_increase_days_30d`, which they already have (all 24 Gold months share one
schema).

## Row counts

| layer | rows |
|---|---:|
| Bronze (2023-12 → 2026-01) | 241,597,263 |
| Silver | 241,597,263 (0 duplicates: neither exact nor on (serial, date)) |
| Gold (2024-01 → 2025-12) | 222,773,948 = Silver minus 2023-12 (8,360,045) and 2026-01 (10,463,270) |

Silver flags over the whole range: 35,563 rows with invalid capacity, 0 with invalid
power-on hours. SMART 187/188 are missing on ~64% of rows (drives that don't report them;
kept NULL with a flag).

Drive registry: 380,235 drives: 9,536 failed, 33,176 removed, 337,523 active at the end.
22 failed drives recorded a second failure. 261 drives kept reporting after their first
failure (39,035 Silver rows, flagged `post_failure`).

## Gold per split

| split | dates | rows | drives | failure events | positives | negatives | excl. failure day | censored period end | censored removed | post failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 2024-01-01 → 2024-08-31 | 69,254,188 | 310,421 | 3,281 | 94,671 | 68,704,040 | 3,281 | 0 | 449,679 | 2,517 |
| purge | 2024-09-01 → 2024-09-30 | 8,780,281 | 297,061 | 350 | 10,080 | 8,682,156 | 350 | 0 | 86,360 | 1,335 |
| val | 2024-10-01 → 2024-11-30 | 17,971,996 | 299,372 | 680 | 20,466 | 17,926,366 | 680 | 0 | 21,445 | 3,039 |
| gap | 2024-12-01 → 2024-12-31 | 9,373,296 | 306,565 | 352 | 9,952 | 9,342,597 | 352 | 0 | 18,664 | 1,731 |
| test | 2025-01-01 → 2025-12-31 | 117,394,187 | 349,462 | 4,306 | 118,832 | 117,036,135 | 4,306 | 0 | 207,556 | 27,358 |

- Positive rate (positive / (positive + negative)): train 0.138%, val 0.114%, test 0.101%.
- `censored_period_end` is 0 everywhere: January 2026 is in the source, so every December
  2025 row has a full 30-day window.
- `censored_removed` is higher in train and purge (0.6–1.0% of rows) than in val and test
  (0.1–0.2%): more drives were removed without failing during 2024.

## Failures vs WP1

| | WP1 | Silver failure rows | distinct failed drives | failure events (first failure in year) |
|---|---:|---:|---:|---:|
| 2024 | 4,664 | 4,664 | 4,663 | 4,663 |
| 2025 | 4,137 | 4,327 | 4,310 | 4,306 |

- **2024** reproduces WP1 exactly: 105,379,761 drive-days, 330,927 drives, 87 models,
  4,664 failure rows. Silver counts the same. Gold counts 4,663 *events*, because one drive
  failed twice in 2024 and only its first failure counts (WP2 rule).
- **2025** has 4,327 failure rows in this snapshot, 190 more than WP1's 4,137 (+4.6%). The
  pinned snapshot has no duplicate rows, so the difference is not a data-quality artefact.
  WP1 most likely used an earlier release of the 2025 data. Going from 4,327 rows to 4,306
  events: 17 rows are repeat failures of drives that already failed in 2025, and 4 drives
  had their first failure earlier (2023-12 or 2024).

## KPI baseline (decision D5)

Run to failure = failure events × ($300 + $1,500) = **4,306 × $1,800 = $7,750,800** for
2025 (WP1: 4,137 × $1,800 ≈ $7.45M). Written to `data/gold/summary/baseline.json`.

## Warnings

Bronze daily-count check (warning only): two days are more than 10% below their trailing
7-day average: 2023-12-18 (207,751 vs 269,883) and 2025-05-12 (245,997 vs 316,526). Both
are short days in the source. They are kept as they are.
