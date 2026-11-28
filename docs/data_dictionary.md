# Data dictionary

Layers: **Bronze** (remote view over the pinned Iceberg snapshot) → **Silver** (local, cleaned)
→ **Gold** (local, features + labels + split). Primary key of every daily table:
`(serial_number, date)`.

Roles used below:

| role | meaning |
|---|---|
| **identifier** | key or partition column; never a model input |
| **feature** | available at day t using only data with date ≤ t; may be a model input |
| **label** | uses future information; target or label metadata, **never** a feature |
| **label-only** | future information used only to build labels (registry end state) |
| **metadata** | lineage / quality trace; not a model input |

`Model B` marks the columns of the **key-set model**: SMART 5, 9, 187, 188, 197, 198 plus
identity, age, flags and dynamics. **Model A** = all Model B columns + the secondary SMART raw
values (`smart_1_raw` … `smart_242_raw`).

Parquet partitions are `year=YYYY/month=MM/`. When read with `hive_partitioning = true`
(DuckDB's default for such paths), two extra columns appear: `year` (BIGINT) and `month`
(VARCHAR, e.g. `'01'`). They are identifiers.

---

## Bronze - `bronze.drivestats` (view, not stored)

`sql/bronze/00_source_view.sql`. Columns are read **by name** from the pinned snapshot; a
required SMART column missing from the schema becomes a typed NULL and a lineage warning.

| column | type | meaning |
|---|---|---|
| date | DATE | observation day |
| serial_number | VARCHAR | drive serial number |
| model | VARCHAR | drive model as reported |
| capacity_bytes | BIGINT | capacity in bytes (-1 = unknown) |
| failure | INTEGER | 1 on the day Backblaze recorded the drive as failed |
| smart_{1,5,7,9,10,12,184,187,188,189,190,192,193,194,197,198,199,240,241,242}_raw | BIGINT | raw SMART values |
| smart_{5,9,187,188,197,198}_normalized | BIGINT | normalized SMART values (vendor scale, usually 1-253) |

Not carried (decision D6): `datacenter`, `cluster_id`, `pod_id`, `pod_slot_num`, `vault_id`,
`is_legacy_format` and the other 166 SMART columns.

---

## Silver

### `data/silver/daily_telemetry/` - one row per serial × day (`10_daily_telemetry.sql`)

| column | type | role | meaning / rule | source |
|---|---|---|---|---|
| date | DATE | identifier | observation day (PK) | Bronze `date`, TRY_CAST |
| serial_number | VARCHAR | identifier | drive serial (PK) | Bronze `serial_number` |
| model_raw | VARCHAR | metadata | model exactly as reported | Bronze `model` |
| model_clean | VARCHAR | feature | trimmed, upper-case, single spaces | `model` |
| manufacturer | VARCHAR | feature | from `model_clean` prefix, see mapping below | `model_clean` |
| capacity_bytes | BIGINT | feature | capacity; ≤ 0 → NULL | Bronze `capacity_bytes` |
| capacity_tb | DOUBLE | feature | `capacity_bytes / 1e12`; NULL if invalid | `capacity_bytes` |
| failure | INTEGER | label | 0/1 failure flag as reported (all reported failures, incl. repeats) | Bronze `failure` |
| power_on_hours | BIGINT | feature | SMART 9 raw; < 0 or > 131,400 h (15 y) → NULL | `smart_9_raw` |
| smart_5_raw | BIGINT | feature | reallocated sectors count | Bronze |
| smart_5_normalized | BIGINT | feature | normalized SMART 5 | Bronze |
| smart_9_normalized | BIGINT | feature | normalized SMART 9 | Bronze |
| smart_187_raw | BIGINT | feature | reported uncorrectable errors | Bronze |
| smart_187_normalized | BIGINT | feature | normalized SMART 187 | Bronze |
| smart_188_raw | BIGINT | feature | command timeout | Bronze |
| smart_188_normalized | BIGINT | feature | normalized SMART 188 | Bronze |
| smart_197_raw | BIGINT | feature | current pending sector count | Bronze |
| smart_197_normalized | BIGINT | feature | normalized SMART 197 | Bronze |
| smart_198_raw | BIGINT | feature | offline uncorrectable sector count | Bronze |
| smart_198_normalized | BIGINT | feature | normalized SMART 198 | Bronze |
| smart_1_raw | BIGINT | feature | read error rate | Bronze |
| smart_7_raw | BIGINT | feature | seek error rate | Bronze |
| smart_10_raw | BIGINT | feature | spin retry count | Bronze |
| smart_12_raw | BIGINT | feature | power cycle count | Bronze |
| smart_184_raw | BIGINT | feature | end-to-end error | Bronze |
| smart_189_raw | BIGINT | feature | high fly writes | Bronze |
| smart_190_raw | BIGINT | feature | airflow temperature | Bronze |
| smart_192_raw | BIGINT | feature | power-off retract count | Bronze |
| smart_193_raw | BIGINT | feature | load cycle count | Bronze |
| smart_194_raw | BIGINT | feature | temperature | Bronze |
| smart_199_raw | BIGINT | feature | UDMA CRC error count | Bronze |
| smart_240_raw | BIGINT | feature | head flying hours | Bronze |
| smart_241_raw | BIGINT | feature | total LBAs written | Bronze |
| smart_242_raw | BIGINT | feature | total LBAs read | Bronze |
| is_missing_smart_{5,187,188,197,198} | BOOLEAN | feature | the raw value is NULL (NULL is kept, never 0) | derived |
| is_missing_smart_9 | BOOLEAN | feature | SMART 9 not reported (an *invalid* value is `flag_poh_invalid` instead) | derived |
| flag_capacity_invalid | BOOLEAN | feature | Bronze `capacity_bytes` ≤ 0 | derived |
| flag_poh_invalid | BOOLEAN | feature | SMART 9 < 0 or > max | derived |
| n_source_rows | BIGINT | metadata | Bronze rows that shared this (serial, date); > 1 = dedup resolved | derived |
| n_smart_nonnull | BIGINT | metadata | non-null SMART values in the row (dedup ranking) | derived |

SMART names are the usual industry meanings; vendors differ in how they encode raw values.

**Manufacturer mapping** (on `model_clean`, first match wins):

| prefix | manufacturer |
|---|---|
| `ST` | Seagate |
| `HGST`, `HUH` | HGST |
| `WDC`, `WUH` | WDC |
| `TOSHIBA`, `MG` | Toshiba |
| anything else | Other |

**Dedup rule**: one row per `(serial_number, date)`. Prefer `failure = 1`, then more non-null
SMART values, then a content fingerprint (deterministic). The pinned snapshot has 0 duplicates
in 2023-12 → 2026-01.

### Silver view `silver_daily_telemetry` (`14_silver_view.sql`, not stored)

All daily telemetry columns plus:

| column | type | role | meaning |
|---|---|---|---|
| flag_post_failure | BOOLEAN | label | date > the drive's first failure date (a failed drive that reappears) |

### `data/silver/failure_events/` - one row per failed drive (`11_failure_events.sql`)

| column | type | role | meaning |
|---|---|---|---|
| serial_number | VARCHAR | identifier | drive serial |
| first_failure_date | DATE | label | first date with `failure = 1` in the read range |
| model_clean | VARCHAR | metadata | model on the failure day |
| manufacturer | VARCHAR | metadata | manufacturer on the failure day |
| n_failure_rows | BIGINT | metadata | rows with `failure = 1` (> 1 = the drive reappeared and failed again) |

### `data/silver/drive_registry/` - one row per drive (`12_drive_registry.sql`)

> **LABEL-ONLY.** `last_seen`, `terminal_status`, `first_failure_date` and `n_days_observed`
> describe the drive's future relative to any day t. They must **never** become Gold
> features. A Gold quality check fails if any of them appears in Gold daily records.

| column | type | role | meaning |
|---|---|---|---|
| serial_number | VARCHAR | identifier | drive serial |
| model_clean | VARCHAR | metadata | latest observed model |
| manufacturer | VARCHAR | metadata | latest observed manufacturer |
| capacity_tb | DOUBLE | metadata | latest valid capacity |
| first_seen | DATE | metadata | first day in the read range (truncated at 2023-12-01) |
| last_seen | DATE | **label-only** | last day observed |
| n_days_observed | BIGINT | **label-only** | days with a row |
| first_failure_date | DATE | **label-only** | from failure_events |
| terminal_status | VARCHAR | **label-only** | `failed` / `removed` (disappeared without failing) / `active_at_end` |

### `data/silver/smart_first_nonzero/` (`13_smart_first_nonzero.sql`)

| column | type | role | meaning |
|---|---|---|---|
| serial_number | VARCHAR | identifier | drive serial |
| first_nonzero_smart_{5,187,188,197,198} | DATE | metadata | first date in range with raw value > 0. Gold uses it only when ≤ t (no leakage). |

---

## Gold

### `data/gold/daily/` - daily drive record, one row per serial × day

Built month by month (`20_features.sql`, `21_labels.sql`, `22_gold_daily.sql`). Gold covers
2024-01-01 → 2025-12-31. December 2023 is a 31-day feature look-back only; January 2026 is
the label look-ahead only.

| column | type | role | Model B | meaning |
|---|---|---|---|---|
| serial_number | VARCHAR | identifier | - | drive serial (PK) |
| date | DATE | identifier | - | day t (PK) |
| model_clean | VARCHAR | feature | yes | normalized model |
| manufacturer | VARCHAR | feature | yes | manufacturer (mapping above) |
| capacity_tb | DOUBLE | feature | yes | capacity in TB |
| power_on_hours | BIGINT | feature | yes | SMART 9 raw (validated) |
| age_years | DOUBLE | feature | yes | `power_on_hours / 8760` |
| age_bucket | VARCHAR | feature | yes | `0-1`, `1-2`, …, `5-6`, `6+` years; NULL if age unknown |
| smart_{5,187,188,197,198}_raw | BIGINT | feature | yes | critical SMART level at t |
| smart_{5,187,188,197,198}_log1p | DOUBLE | feature | yes | `ln(1 + raw)`; NULL if raw is NULL or negative |
| any_critical_gt0 | BOOLEAN | feature | yes | any of the 5 critical raw values > 0 (NULL counts as not > 0) |
| n_critical_gt0 | INTEGER | feature | yes | how many of the 5 are > 0 (0-5) |
| smart_{x}_delta_1d / _7d / _30d | BIGINT | feature | yes | value at t − value at the latest row with date ≤ t−k (ASOF). NULL if that row is > 31 days before t or a value is NULL |
| smart_{x}_max_7d | BIGINT | feature | yes | max over [t−6, t] |
| smart_{x}_n_increase_days_30d | INTEGER | feature | yes | days in [t−29, t] with a higher value than the previous calendar day (gaps don't count) |
| smart_{x}_days_since_first_nonzero | BIGINT | feature | yes | t − first date with value > 0, if that date ≤ t; NULL otherwise. History truncated at 2023-12-01 |
| smart_{1,7,10,12,184,189,190,192,193,194,199,240,241,242}_raw | BIGINT | feature | no (Model A only) | secondary SMART raw values at t |
| is_missing_smart_{5,9,187,188,197,198} | BOOLEAN | feature | yes | carried from Silver |
| flag_capacity_invalid | BOOLEAN | feature | yes | carried from Silver |
| flag_poh_invalid | BOOLEAN | feature | yes | carried from Silver |
| days_to_failure | BIGINT | **label** | - | first_failure_date − t; NULL if the drive never fails in range; negative after the failure |
| label_status | VARCHAR | **label** | - | see below |
| label_fail_30d | INTEGER | **label** | - | 1 if 1 ≤ days_to_failure ≤ 30, else 0; NULL unless status is positive/negative. **Main target.** |
| label_fail_14d | INTEGER | **label** | - | same with 14 days (sensitivity check), on the same rows as 30d |
| label_fail_7d | INTEGER | **label** | - | same with 7 days (sensitivity check), on the same rows as 30d |
| split | VARCHAR | identifier | - | train / purge / val / gap / test, by date |

`{x}` = 5, 187, 188, 197, 198. All features at t use only Silver rows with date ≤ t (tested by
`tests/test_features.py::test_no_leakage_future_rows_do_not_change_features`). Model-level
failure rates are deliberately **not** in Gold: fit them on the training window at model time.

**label_status** (first matching rule wins; horizon = 30 days):

| status | rule | label |
|---|---|---|
| post_failure | t > first failure date | NULL |
| excluded_failure_day | t = first failure date (no action possible that day) | NULL |
| positive | 1 ≤ days_to_failure ≤ 30 | 1 |
| censored_period_end | t + 30 > last available date | NULL |
| censored_removed | drive removed (last seen < t + 30) without failing | NULL |
| negative | otherwise | 0 |

**split** (from `config/pipeline.yaml`):

| split | rows dated |
|---|---|
| train | 2024-01-01 → 2024-08-31 |
| purge | 2024-09-01 → 2024-09-30 |
| val | 2024-10-01 → 2024-11-30 |
| gap | 2024-12-01 → 2024-12-31 |
| test | 2025-01-01 → 2025-12-31 |

`purge` and `gap` stop 30-day label windows from crossing train → val and val → test.

### `data/gold/drive/` - drive entity

| column | type | role | meaning |
|---|---|---|---|
| serial_number | VARCHAR | identifier | drive serial |
| model_clean | VARCHAR | metadata | latest observed model |
| manufacturer | VARCHAR | metadata | latest observed manufacturer |
| capacity_tb | DOUBLE | metadata | latest valid capacity |
| first_seen | DATE | metadata | first day in range |

The registry end-state columns are intentionally left out of this Gold entity.

### `data/gold/failure_event/` - failure event entity

Same columns as `data/silver/failure_events/`: serial_number, first_failure_date (label),
model_clean, manufacturer, n_failure_rows.

### `data/gold/summary/`

- `summary.parquet` / `summary.csv`: per split: first/last date, rows, drives,
  failure_events (first failures dated in the split), positives, negatives and each other
  label_status.
- `baseline.json`: run-to-failure KPI baseline = failure events per year × (drive price +
  unplanned-failure cost) from the cost table used (decision D5).

### Cost reference table - `config/costs/cost_table_<upload date>.csv`

| column | type | meaning |
|---|---|---|
| drive_price_usd | number | price of a replacement drive (300) |
| unplanned_failure_cost_usd | number | extra cost of an unplanned failure (1,500) |
| source | text | where the numbers come from (`estimate`) |

All versions are kept; each run uses the latest one whose upload date ≤ today, and records
its file name and SHA-256 in lineage.

---

## Modelling (WP3)

Configuration: `config/modeling.yaml`. Decisions D11-D25 in `docs/decisions.md`.

### Feature sets

The `Model B` column of the Gold table above marks the key-set model. In
`config/modeling.yaml`:

| set | columns | content |
|---|---:|---|
| Model B (`model_b`) | 56 | identity (model_clean, manufacturer, capacity_tb), age (power_on_hours, age_years), critical levels + log1p (SMART 5, 187, 188, 197, 198), any_critical_gt0, n_critical_gt0, 30 dynamics columns, 6 missingness flags, 2 quality flags, `model_train_afr` |
| Model A (`model_a`) | 70 | Model B + the 14 secondary SMART raw values |

Not used as a feature: `age_bucket` (repeats `age_years`). Never features (leakage guard):
`serial_number`, `date`, `split`, `year`, `month`, `days_to_failure`, `label_status`,
`label_fail_*`, and the registry end state (`last_seen`, `terminal_status`,
`first_failure_date`, `n_days_observed`), plus `flag_post_failure` and `failure`.

**Engineered, train-only:**

| column | type | role | meaning |
|---|---|---|---|
| model_train_afr | FLOAT | feature | failures per drive-year of the drive's `model_clean` on the train window, smoothed toward the fleet rate with k = 500 drive-years. Train rows use the out-of-fold value (5 folds by drive, D20); val/test use the full-train value; unseen models get the fleet rate |

Categoricals (`model_clean`, `manufacturer`) use categories fixed on train; unseen values
become `__unseen__`.

### `data/modeling/` (local, git-ignored)

| file | content |
|---|---|
| `train_sample.parquet` | training rows (D11): serial_number, date, label_status, label_fail_30d, drive_bucket (md5 of serial % 100), the Gold feature columns as FLOAT/VARCHAR |
| `afr_stats.parquet` | model_clean, fold, drive_days, failures on the train window (encoder input) |
| `sample_manifest.json` | sample counts, realized β, timings |
| `windows/{val,test}.parquet` | replay universe: serial_number, first_failure_date |

### `data/predictions/<run_id>/{val,test}/year=YYYY/month=MM/part-0.parquet`

One row per eligible drive-day scored (label_status positive, negative, censored_removed
or censored_period_end).

| column | type | role | meaning |
|---|---|---|---|
| serial_number | VARCHAR | identifier | drive |
| date | DATE | identifier | day t |
| split | VARCHAR | identifier | val or test |
| label_status | VARCHAR | label | from Gold |
| days_to_failure | BIGINT | label | from Gold |
| score_raw | DOUBLE | score | model output in the sampled space (rule: 0/1) |
| score_prior | DOUBLE | score | after the prior correction (D13) |
| score | DOUBLE | score | final score compared with τ (after isotonic, if chosen) |

### `models/` (local, git-ignored)

| path | content |
|---|---|
| `<run_id>/model.joblib` | fitted candidate (same interface for all) |
| `<run_id>/encoders.joblib`, `calibrator.joblib` | train-only encoders; calibration map |
| `<run_id>/meta.json` | params, feature list, β, calibration choice, τ, val replay summary, sensitivity, cost at τ*, row metrics, reliability bins, PR curve, timings, MLflow run id |
| `<run_id>/val_tau_table.parquet` | val cost for every τ on the search grid |
| `<run_id>/{val,test}_outcomes.parquet` | per-drive outcome: serial_number, outcome (0 TN, 1 TP, 2 early, 3 FP, 4 FN, 5 too late, 6 neutral), cost, baseline_cost, alert_day, first_failure_day (days since 1970-01-01; -1 = no alert) |
| `comparison.json` | val comparison: best grid point per candidate, CIs, paired differences, all grid points |
| `selection.json` | the frozen selection (below) |
| `test_results.json` | test evaluation (Task 4) |
| `test_runs.json` | every look at test (D17): time, forced flag, run id, git commit |

### `models/selection.json`

| field | meaning |
|---|---|
| run_id, candidate, kind, params | the selected grid point |
| tau | val-tuned threshold on the final score |
| calibration | `prior` or `prior+isotonic` |
| feature_set, columns, beta | features used and the realized β of the sample |
| lowest_val_cost_candidate, rule, rule_checks | D16: lowest-cost model and the CI-overlap checks |
| val | val cost, savings and CIs, TP / early / FP / FN, recall, precision |
| modeling_config_sha256 | hash of `config/modeling.yaml`; `dfp model test` refuses a mismatch |
| git_commit, git_dirty, source_snapshot_id, cost_table, selected_at, frozen | lineage |

---

## Explainability (D27-D40)

### `models/<run_id>/explain/` (local, git-ignored)

| file | content |
|---|---|
| `families.json` | the 9 Model B families and 14 secondary ones: label, unit, kind, headline column, members, and the transformed model columns of each family; the plain-English label of every column |
| `reference.json` | the healthy reference (D28): `z_ref` per transformed column, `logit_ref`, `final_score_ref`, row and drive counts, `raw_median` / `raw_mean` / `missing_share` per Gold column |
| `logit_threshold.json` | t* and its derivation: τ, β, isotonic knot index and values, p_prior*, p_sampled*, `final_score_at_t_star`, the dense-grid check |
| `global.json` | consistency checks; view (a) mean \|contribution\| on all rows / alerts; permutation Δcost and ΔPR-AUC per family and repeat; effect curves (grid, steady / jump logits, monotonicity, rug); reported-zero shifts; manufacturer profile; 187/188 counterfactual on val and 2025; ranks |
| `local.json` | 2025 alert and miss counts, counterfactual families, margins, the four worked cases (card text + contributions) |
| `stability.json` | per family: mean \|contribution\| and its 95% CI, rank and rank CI, effect at high values and CI, sign-flip share, unstable flag |
| `agreement.json` | LR vs LightGBM (A) family importance and ranks on all rows and alerts, Spearman ρ, disagreements, pred_contrib sum errors |

### `data/explanations/<run_id>/test_alerts.parquet` - one row per 2025 alert (3,278)

| column | type | meaning |
|---|---|---|
| serial_number | VARCHAR | drive |
| date | TIMESTAMP | alert day (first day with score ≥ τ) |
| outcome | VARCHAR | tp, early, fp, too_late or neutral (D14, D23, D40) |
| days_to_failure | DOUBLE | first failure date − alert date; NULL if the drive never fails in the data |
| model_clean, manufacturer | VARCHAR | drive model and maker |
| age_years | FLOAT | age on the alert day |
| score | DOUBLE | final risk score (isotonic(prior(σ(logit)))) |
| logit | DOUBLE | raw model logit |
| t_star | DOUBLE | logit threshold (3.5038) |
| margin | DOUBLE | logit − t* (log-odds above the alert line) |
| c_smart_5 … c_capacity | DOUBLE | contribution of each of the 9 families vs the healthy reference (log-odds); logit = logit_ref + their sum |
| top_families | VARCHAR (JSON) | the 5 largest contributions as `[plain-English text, log-odds]` |
| counterfactuals | VARCHAR (JSON) | per actionable family: `{fraction, headline, value}` or null if that family alone cannot flip the alert (D32) |
| cf_best | VARCHAR | the actionable family needing the smallest change; NULL if none can flip it alone |
| cf_text | VARCHAR | the "would not have been flagged if …" sentence |
| not_available | VARCHAR | SMART attributes the drive does not report |
| card | VARCHAR | the rendered explanation card (dashboard text) |

### `data/explanations/<run_id>/test_missed.parquet` - one row per missed 2025 failure (2,649)

Same columns, for the drive's **last eligible day** before failing; `outcome` = fn,
`margin` < 0 (log-odds below the alert line), and `counterfactuals` / `cf_best` /
`cf_text` are empty. 13 more missed failures had no eligible day in 2025.

### Caches in `data/explanations/<run_id>/`

| path | content |
|---|---|
| `val_contrib/month=YYYY-MM/part-0.parquet` | every eligible val row: keys, label_status, days_to_failure, maker, model, is_missing_smart_187/188, logit, the 9 family contributions (FLOAT) and `c_missing_flags` (the part coming from missing-value flags) |
| `val_sample.parquet` | the fixed val sample of D37 (all Gold columns + `is_alert_row`) |
