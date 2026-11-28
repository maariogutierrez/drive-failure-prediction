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

---

# WP3 modelling (Task 3 candidates, Task 4 evaluation)

Configuration: `config/modeling.yaml`. Code: `src/drive_failure/modeling/`, `sql/model/`.

## D11 - Training rows: all positives + a hash sample of negatives

- **What:** `split = 'train'` and `label_status IN ('positive', 'negative')`. Every positive
  is kept. A negative is kept when `md5_number(serial_number || date) % 1,000,000 <
  β × 1,000,000`, with β = 0.02. Features are cast to float32.
- **Why:** 68.7M negative rows don't fit in 16 GB for training. The positive rows (94,671
  from 3,281 failures) are the scarce information, so none are dropped. A hash keeps the
  sample identical on every run.
- **Result:** 1,467,432 rows (94,671 positives + 1,372,761 negatives), realized β =
  0.01998 (`runs/20261127T111146Z.json`).
- **Cost:** probabilities are biased by the sampling; D13 corrects them.

## D12 - Feature sets from one config, with a leakage guard

- **What:** Model B = the key set (SMART 5, 9, 187, 188, 197, 198 + identity, age, flags,
  dynamics, missingness, quality flags) = 56 columns. Model A = Model B + 14 secondary SMART
  raw values = 70 columns. Both are listed once, in `config/modeling.yaml`. Building a
  matrix fails if any label, label-only or identifier column is present (16 names plus the
  `label_` prefix). `model_clean` and `manufacturer` are categorical with categories fixed
  on train; anything unseen becomes `__unseen__`. `model_train_afr` = failures per
  drive-year of the drive's model on the train window, smoothed toward the fleet rate
  with k = 500 drive-years.
- **Why:** one source of truth for the features prevents silent drift between models, and
  the guard makes leakage a hard error instead of a review item.
- **Cost:** `age_bucket` is left out (it repeats `age_years` in buckets).

## D13 - Prior correction, then optional isotonic

- **What:** every model trained on the sample gets p = β·pₛ / (β·pₛ − pₛ + 1)
  (Dal Pozzolo et al., 2015), with the realized β. Isotonic regression on val is added
  only if it lowers the val Brier score (see D24 for how that is measured).
- **Why:** undersampling inflates probabilities about 1/β times; the threshold and the
  Bayes comparison (D15) need real probabilities.

## D14 - Business evaluation = drive-level daily replay

- **What:** for a window W, each drive's eligible rows (positive, negative,
  censored_removed, censored_period_end) are walked in date order. The first day with
  p ≥ τ raises an alert and the drive leaves the fleet. With f = first failure, a = alert,
  L = 1: TP if L ≤ f − a ≤ 30; early if f − a > 30; too late (= FN) if f − a < L; FP if
  the drive never fails; FN if f is in W and no alert came in time. Cost = $300 × (TP +
  early + FP) + $1,800 × FN, with prices from the cost table.
- **Why:** row metrics count each of a drive's 30 correlated positive rows; the business
  pays per drive.
- **Check:** with τ > 1 the replay reproduces run to failure exactly (val $1,224,000;
  test $7,750,800 = `baseline.json`).

## D15 - Threshold tuned on val replay cost

- **What:** τ minimizes the val replay cost over a grid (quantiles of per-drive max scores
  plus a fine grid around the best). The Bayes threshold τ* = 300 / 1,800 = 0.167 and its
  val cost are reported too.
- **Why:** a drive is tested every day, so a fixed per-row threshold alerts more drives
  than a single test would. τ* is optimal for one decision, not for 30-60 repeated ones.

## D16 - Selection rule (fixed before looking at val results)

- **What:** lowest val replay cost at the val-tuned τ among the trained models (`logreg_b`,
  `rf_b`, `lgbm_b`, `lgbm_a`). If a simpler model (order: logreg_b, lgbm_b, rf_b, lgbm_a)
  has a 95% CI that overlaps the best one's, the simpler one is chosen. CIs: 1,000
  bootstrap resamples **by drive**, seed 42, paired across candidates.
- **Why:** val has only 680 failure events. Differences smaller than the CI are noise.
- **Note:** run to failure and the SMART rule are references, not selectable.

## D17 - No refit, test used once

- **What:** the final model is the one trained on train only, with τ and calibration from
  val. `dfp model test` reads the frozen `models/selection.json` (run id, τ, calibration,
  feature set, config hash, git commit) and refuses a second run unless `--force`.
  `--force` is logged as a warning in lineage and in the report.
- **Why:** a second look at test turns it into a validation set.

## D18 - Tracking: MLflow + the repo lineage

- **What:** each grid point, the comparison and the test run are MLflow runs with params,
  metrics, the feature list, β, the calibration method, the pinned snapshot id, the Gold
  manifest commits, the cost table + SHA-256 and the git commit. Every `dfp model ...`
  command also writes `runs/<timestamp>.json` through `ModelLineage`, a subclass of the
  pipeline's `Lineage`.

## D19 - md5, not DuckDB's hash(), for sampling and folds

- **What:** `md5_number(...)` for the negative sample (D11), the per-drive bucket of the
  early-stopping holdout (D21) and the out-of-fold encoding (D20).
- **Why:** DuckDB does not promise `hash()` stays the same across versions; md5 does not
  change, so the sample survives a DuckDB upgrade.

## D20 - Out-of-fold model_train_afr on train rows

- **What:** training rows get the AFR of their model computed **without their own fold**
  (5 folds by drive). Val and test rows get the AFR from all of train.
- **Why:** for a rare model, a drive's own failure would raise its own feature value and
  the model would trust the feature too much.

## D21 - Early stopping on a train-drive holdout, not on val

- **What:** 10% of the training drives (md5 of serial) are held out of the sample. LightGBM
  stops on their log loss. Every candidate trains on the other 90%, so all see the same
  rows.
- **Why:** val chooses τ, the calibration and the model; it must not also choose the
  number of trees.
- **Cost:** 10% fewer training rows (146,482).

## D22 - Logistic regression: signed log1p before scaling

- **What:** for `logreg_b`, count-like inputs (raw values, deltas, max_7d, ages) go
  through sign(x)·log1p(|x|), then median imputation and standardization. Binary flags and
  `model_train_afr` are only imputed and scaled.
- **Why:** SMART counters span 0 to 10⁹; standardizing them raw leaves almost every value
  at the same point and the model learns nothing from them.

## D23 - Alerts for failures just after the window cost $0

- **What:** an alert inside W for a drive whose first failure is **after** W, within 30 days
  of the alert, is "neutral": $0 and reported separately.
- **Why:** both the replacement cost and the avoided failure fall outside W's books.
  Charging $300 without the credit would penalize alerting near the end of W (352 failures
  in December 2024 have positive rows in val; 306 in January 2026 for test).
- **Cost:** failures per window stay 680 / 4,306, and never-alert still equals the
  baseline.

## D24 - Isotonic chosen on a cross-fitted Brier

- **What:** isotonic is fitted on half the val drives and scored on the other half, both
  ways (2 folds by drive). It is used only if that out-of-fold Brier beats the
  prior-corrected Brier; the final isotonic map is then fitted on all of val.
- **Why:** an isotonic fit scored on its own data always lowers the Brier score, so the
  in-sample test would always pick it.

## D25 - MLflow on a local SQLite backend

- **What:** `mlruns/mlflow.db` (SQLite) with artifacts in `mlruns/artifacts/`, both
  git-ignored. View with `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.
- **Why:** MLflow 3.18 refuses the plain `mlruns/` file store unless an opt-out
  environment flag is set; the file store gets no more updates. SQLite is MLflow's
  supported local backend and still needs no server.

## D26 - Test-scale memory: lower DuckDB cap for modelling, row metrics in SQL

- **What:** `dfp model ...` opens DuckDB with `duckdb.modeling_memory_limit` = 4 GB
  (`config/pipeline.yaml`) instead of the pipeline's 10 GB, and computes the row-level
  metrics (PR-AUC, ROC-AUC, Brier, log loss) exactly in DuckDB (`sql/model/36`) instead of
  loading every labelled row into Python. A unit test checks that the SQL matches
  scikit-learn; on val they agree to 10 decimals.
- **Why:** the first two `dfp model test` runs (2026-11-27 19:25 and 2026-11-28 11:04) were
  killed by the Linux out-of-memory killer (10.9 GB and 12.6 GB resident) just after
  scoring 2025. DuckDB's 10 GB buffer plus 117M labelled rows in pandas and sklearn did not
  fit in 16 GB next to the desktop. Both runs stopped before any test metric was computed;
  `models/test_runs.json` records them, so the final run is a `--force` run.
- **Cost:** DuckDB spills more to `data/tmp` and is a little slower. The model, τ,
  calibration and `config/modeling.yaml` are unchanged, so the frozen selection still
  applies.
- **Result:** the third run finished (`runs/20261128T105626Z.json`, 18 min) with a peak of
  12.8 GB resident, about the same as the killed run (12.6 GB resident plus about 3 GB in
  swap) and well above the 6.6 GB of the val rehearsal. It fit, but the margin on a 16 GB
  laptop is thin; the remaining peak is on the Python side, not DuckDB. Close other heavy
  applications before `dfp model test`, or lower `modeling_memory_limit` further.

---

# WP3 explainability (`dfp model explain`)

Configuration: the `explain:` section of `config/modeling.yaml`. Code:
`src/drive_failure/modeling/explain.py`, `explain_parts.py`, `sql/model/37-38`. Report:
`docs/explainability.md`, `docs/model_card.md`.

## D27 - Feature families, one source of truth

- **What:** every Model B column belongs to exactly one of 9 families (reallocated
  sectors 5, reported uncorrectable 187, command timeouts 188, pending sectors 197,
  offline uncorrectable 198, any critical warning, age, drive model & maker, capacity),
  each with a plain-English label. Model A adds one family per secondary SMART attribute.
  A test checks that the families partition both feature sets, that no family holds a
  forbidden column, and that every column has a label.
- **Why:** one SMART attribute enters the model as up to 9 collinear columns (raw, log1p,
  deltas, max, increase count, days since first above 0, missing flag); their individual
  coefficients have opposite signs (e.g. `smart_197_raw` −0.77, `smart_197_max_7d`
  +0.66). Only the family total is meaningful.

## D28 - Reference point: a typical healthy drive

- **What:** contributions are measured against the mean transformed feature vector of
  896,264 val negative rows (md5 hash sample, rate 0.05, salt "42"). For the logistic
  regression, contribution_j = w_j (z_j − z_ref,j) and logit = logit_ref + Σ contributions,
  exactly. logit_ref = −3.72.
- **Why:** this equals linear SHAP under feature independence (Lundberg & Lee, 2017).
  Collinearity makes the split within a family arbitrary, which is why everything is
  reported by family (D27).

## D29 - Second opinion: LightGBM (A) TreeSHAP

- **What:** `booster.predict(..., pred_contrib=True)` (no `shap` package), grouped by the
  same families plus the 14 secondary ones; family ranks compared with Spearman ρ.
- **Result:** ρ = 0.97 on val alerts, 0.38 on all rows. TreeSHAP is relative to
  LightGBM's own average prediction, so only ranks are compared.

## D30 - Business importance, not only statistical importance

- **What:** three views: mean |family contribution| (all val rows and alerts); grouped
  permutation importance in replay cost (shuffle a family across drives within each
  month of val, replay at the frozen t*, 3 repeats, seed 42); grouped permutation in
  PR-AUC.
- **Choice:** the full val is used, no sampling. The model is linear, so shuffling a
  family's columns jointly is the same as shuffling its per-row contribution, and the
  replay at a fixed t* is vectorized (first row with logit ≥ t* per drive).

## D31 - Stability by drive-level bootstrap

- **What:** 30 refits of the selected logistic regression (same features, C, preprocessing
  and encoders) on drive-level bootstrap resamples of the training sample, 3 in
  parallel. 95% intervals for each family's mean |contribution|, rank and effect at high
  values. Unstable = rank interval wider than 3 places, or sign flips in more than 10% of
  refits.
- **Note:** the refits are diagnostics only; they are never saved or selectable.
- **Result:** 188 (27% sign flips) and 198 (50%) are unstable; the other seven families are
  stable.

## D32 - Counterfactuals for challenge

- **What:** for each alert and each actionable family (the five SMART families and the
  any-critical warning, never drive model or maker), the smallest fraction λ of the
  family's distance to the healthy reference that brings the logit below t*. Moving the
  family's transformed columns z → z − λ(z − z_ref) lowers the logit by exactly λ·c, so
  this is exact. The card translates it into the family's headline column in raw units
  ("would not have been flagged if pending sectors had stayed ≤ 3"). For missed failures
  the card gives the margin below t* and the attributes the drive does not report.
- **Result:** 97% of 2025 alerts have a single-family counterfactual.

## D33 - Sanity and blind-spot checks

- **What:** a pass/fail table in `docs/explainability.md`: t* reproduces the frozen val and
  2025 alerts; exact decomposition; monotone SMART effect curves; missing flags as a maker
  proxy; cold start; leakage; stability; agreement.
- **Result:** the effect curves of 198 (−1.21 at the first sector) and 188 (−0.52 at very
  high steady values) are not monotone; see D38.

## D34 - Hypothesis verdicts

- **H2** (SMART 5, 187, 188, 197, 198 among the strongest predictors): **partly
  supported**. By cost impact 197, 5 and 187 rank 2-4, behind the any-critical warning
  built from them; 198 ranks 5 and 188 ranks 7, both unstable.
- **H3** (age and drive model among the most significant): **not supported**. Age ranks
  8 of 9 by cost; drive model shifts every drive's baseline but ranks 6 by cost.

## D35 - Explaining 2025 is allowed; it changes nothing

- **What:** the per-alert explanations, the missed-failure margins and the 187/188
  counterfactual use the 2025 test data.
- **Why:** the model, τ, calibration and selection were frozen and test was evaluated
  before this analysis (D17). Every explain run checks by hash that
  `models/selection.json`, `models/test_runs.json` and `models/test_results.json` are
  unchanged. Anything that tunes an explanation setting uses val.

## D36 - The explain settings live outside the frozen configuration

- **What:** `config/modeling.yaml` gained an `explain:` section, which changes the file's
  SHA-256 recorded in `selection.json`. `dfp model explain` reads the config at the
  selection's git commit and refuses to run unless every section except `explain:` is
  identical.
- **Cost:** `dfp model test` would now refuse to run without `--force` (the hash differs);
  test is already done, so this only protects against a second look.

## D37 - A fixed val sample for TreeSHAP and the stability refits

- **What:** an md5 hash sample of val eligible rows (rate 0.06, salt "42") plus every val
  alert row: 1,079,088 rows. Each stability refit measures contributions against its own
  healthy reference on this sample.
- **Why:** TreeSHAP on all 18M val rows needs ~10 GB, and 30 refits × 18M rows would take
  hours. The permutation importance (D30) still uses all of val.

## D38 - Known artifact: "never above 0" is imputed as a median

- **What:** `days_since_first_nonzero` is NULL when a counter was never above 0; median
  imputation (D22) fills it with about 85 days, and the raw/log1p/increase columns of one
  attribute partly cancel. Result: the first offline uncorrectable sector (198) lowers the
  logit by up to 1.21, and very high steady 188 values lower it by 0.52.
- **Decision:** the frozen model is not changed. The model card tells the manager to
  check drives with new 198 sectors and not to reject flags because of 188. For a future
  model: encode "never above 0" explicitly (e.g. a flag plus 0 days), and constrain or
  drop the collinear transforms in the logistic regression.

## D39 - Effect-curve scenarios

- **What:** each SMART family is varied coherently in two scenarios: *steady* (the counter
  has been at level v for 30+ days: no deltas) and *jump* (it rose from 0 to v today).
  The grid runs from the healthy reference (0) to the p99 of the val alerts. Age has no
  healthy zero, so its curve spans the p1-p99 of alerted drives (0.25-8.3 years).

## D40 - Alert set and threshold details

- **What:** `test_alerts.parquet` includes the 10 neutral alerts (D23) with outcome
  `neutral`, so it holds every 2025 flag (TP + early + FP + too late + neutral = 3,278).
  t* = 3.5038 is derived from the isotonic map, which sklearn interpolates linearly between
  knots; τ sits exactly on knot 116, and a 400,001-point grid confirms
  final score ≥ τ ⇔ logit ≥ t*.
