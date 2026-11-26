-- =============================================================================
-- Gold: features for one month M = [{{ start }}, {{ end }}].
-- Input : {{ silver }} (Silver daily telemetry view), smart_first_nonzero
-- Output: TEMP TABLE gold_features (one row per serial_number x date in M)
--
-- LEAKAGE RULE: every feature at day t uses only Silver rows with date <= t.
--   * rolling windows are "RANGE ... PRECEDING AND CURRENT ROW" (never FOLLOWING),
--   * deltas use ASOF joins on p.date <= t - k,
--   * days_since_first_nonzero is only filled when first_nonzero_date <= t.
-- Silver is read from {{ lookback_start }} (= M start - {{ lookback_days }} days)
-- to {{ end }}: the look-back is for features only. Labels never read Silver
-- (they come from failure_events and the registry, 21_labels.sql).
-- Model-level failure rates are NOT computed here: they must be fit on the
-- training window at model time.
--
-- Critical attributes (levels, flags, dynamics): SMART 5, 187, 188, 197, 198.
-- COLUMNS('^(smart_(5|187|188|197|198))_raw$') expands to those 5 columns and
-- '\1_<suffix>' names each output, e.g. smart_5_max_7d.
-- =============================================================================
CREATE OR REPLACE TEMP TABLE gold_features AS
WITH

-- Narrow history (key + the 5 critical attributes) for the look-back window.
-- Dynamics are computed on this narrow table and joined back to the wide month
-- rows once: carrying all columns through window sorts and ASOF joins is ~10x
-- slower.
crit AS (
    SELECT serial_number, date,
           smart_5_raw, smart_187_raw, smart_188_raw, smart_197_raw, smart_198_raw
    FROM {{ silver }}
    WHERE date BETWEEN {{ lookback_start }} AND {{ end }}
),

-- Rolling statistics over past rows only.
--   max_7d : max over [t-6, t]
--   inc    : 1 if the value is higher than on the previous calendar day
--            (NULL when the previous day is missing, so gaps never count)
rolling AS (
    SELECT
        *,
        max(COLUMNS('^(smart_(5|187|188|197|198))_raw$')) OVER w7 AS '\1_max_7d',
        CASE WHEN lag(date) OVER w_order = date - 1 THEN
            (COLUMNS('^(smart_(5|187|188|197|198))_raw$')
                > lag(COLUMNS('^(smart_(5|187|188|197|198))_raw$')) OVER w_order)::INTEGER
        END AS '\1_inc'
    FROM crit
    WINDOW
        w_order AS (PARTITION BY serial_number ORDER BY date),
        w7      AS (PARTITION BY serial_number ORDER BY date
                    RANGE BETWEEN INTERVAL 6 DAY PRECEDING AND CURRENT ROW)
),

-- n_increase_days_30d: number of day-over-day increases in [t-29, t].
-- The window starts at t-29 >= M start - 29 and needs the day before (t-30),
-- both inside the look-back, so every day of M sees the same history depth.
increases AS (
    SELECT
        COLUMNS(lambda c: NOT suffix(c, '_inc')),   -- all columns except the helper *_inc
        CAST(coalesce(sum(COLUMNS('^(smart_(5|187|188|197|198))_inc$')) OVER w30, 0) AS INTEGER)
            AS '\1_n_increase_days_30d'
    FROM rolling
    WINDOW w30 AS (PARTITION BY serial_number ORDER BY date
                   RANGE BETWEEN INTERVAL 29 DAY PRECEDING AND CURRENT ROW)
),

month_dyn AS (
    SELECT * FROM increases WHERE date BETWEEN {{ start }} AND {{ end }}
),

-- Deltas: value at t minus the value at the latest row with date <= t - k.
-- ASOF picks that row; it must lie within the look-back ({{ lookback_days }}
-- days before t), otherwise the delta is NULL.
dynamics AS (
    SELECT
        m.* EXCLUDE (smart_5_raw, smart_187_raw, smart_188_raw, smart_197_raw, smart_198_raw),
        CASE WHEN p1.date  >= m.date - {{ lookback_days }} THEN m.smart_5_raw   - p1.smart_5_raw   END AS smart_5_delta_1d,
        CASE WHEN p7.date  >= m.date - {{ lookback_days }} THEN m.smart_5_raw   - p7.smart_5_raw   END AS smart_5_delta_7d,
        CASE WHEN p30.date >= m.date - {{ lookback_days }} THEN m.smart_5_raw   - p30.smart_5_raw  END AS smart_5_delta_30d,
        CASE WHEN p1.date  >= m.date - {{ lookback_days }} THEN m.smart_187_raw - p1.smart_187_raw END AS smart_187_delta_1d,
        CASE WHEN p7.date  >= m.date - {{ lookback_days }} THEN m.smart_187_raw - p7.smart_187_raw END AS smart_187_delta_7d,
        CASE WHEN p30.date >= m.date - {{ lookback_days }} THEN m.smart_187_raw - p30.smart_187_raw END AS smart_187_delta_30d,
        CASE WHEN p1.date  >= m.date - {{ lookback_days }} THEN m.smart_188_raw - p1.smart_188_raw END AS smart_188_delta_1d,
        CASE WHEN p7.date  >= m.date - {{ lookback_days }} THEN m.smart_188_raw - p7.smart_188_raw END AS smart_188_delta_7d,
        CASE WHEN p30.date >= m.date - {{ lookback_days }} THEN m.smart_188_raw - p30.smart_188_raw END AS smart_188_delta_30d,
        CASE WHEN p1.date  >= m.date - {{ lookback_days }} THEN m.smart_197_raw - p1.smart_197_raw END AS smart_197_delta_1d,
        CASE WHEN p7.date  >= m.date - {{ lookback_days }} THEN m.smart_197_raw - p7.smart_197_raw END AS smart_197_delta_7d,
        CASE WHEN p30.date >= m.date - {{ lookback_days }} THEN m.smart_197_raw - p30.smart_197_raw END AS smart_197_delta_30d,
        CASE WHEN p1.date  >= m.date - {{ lookback_days }} THEN m.smart_198_raw - p1.smart_198_raw END AS smart_198_delta_1d,
        CASE WHEN p7.date  >= m.date - {{ lookback_days }} THEN m.smart_198_raw - p7.smart_198_raw END AS smart_198_delta_7d,
        CASE WHEN p30.date >= m.date - {{ lookback_days }} THEN m.smart_198_raw - p30.smart_198_raw END AS smart_198_delta_30d
    FROM month_dyn m
    ASOF LEFT JOIN crit p1  ON m.serial_number = p1.serial_number  AND m.date - 1  >= p1.date
    ASOF LEFT JOIN crit p7  ON m.serial_number = p7.serial_number  AND m.date - 7  >= p7.date
    ASOF LEFT JOIN crit p30 ON m.serial_number = p30.serial_number AND m.date - 30 >= p30.date
),

-- The wide rows of month M (one per serial_number x date).
month_rows AS (
    SELECT
        date, serial_number, model_clean, manufacturer, capacity_tb, power_on_hours,
        smart_5_raw, smart_187_raw, smart_188_raw, smart_197_raw, smart_198_raw,
        smart_1_raw, smart_7_raw, smart_10_raw, smart_12_raw, smart_184_raw, smart_189_raw,
        smart_190_raw, smart_192_raw, smart_193_raw, smart_194_raw, smart_199_raw,
        smart_240_raw, smart_241_raw, smart_242_raw,
        is_missing_smart_5, is_missing_smart_9, is_missing_smart_187, is_missing_smart_188,
        is_missing_smart_197, is_missing_smart_198,
        flag_capacity_invalid, flag_poh_invalid
    FROM {{ silver }}
    WHERE date BETWEEN {{ start }} AND {{ end }}
),

d AS (
    SELECT * FROM month_rows JOIN dynamics USING (serial_number, date)
)

SELECT
    -- identifiers
    d.serial_number,
    d.date,

    -- identity features
    d.model_clean,
    d.manufacturer,
    d.capacity_tb,

    -- age
    d.power_on_hours,
    d.power_on_hours / 8760.0 AS age_years,
    CASE
        WHEN d.power_on_hours IS NULL      THEN NULL
        WHEN d.power_on_hours >= 6 * 8760  THEN '6+'
        ELSE CAST(CAST(floor(d.power_on_hours / 8760.0) AS INTEGER) AS VARCHAR) || '-'
             || CAST(CAST(floor(d.power_on_hours / 8760.0) AS INTEGER) + 1 AS VARCHAR)
    END AS age_bucket,

    -- critical levels and log1p (raw counters are >= 0; negative -> NULL)
    d.smart_5_raw, d.smart_187_raw, d.smart_188_raw, d.smart_197_raw, d.smart_198_raw,
    CASE WHEN COLUMNS('^(smart_(5|187|188|197|198))_raw$') >= 0
         THEN ln(1 + COLUMNS('^(smart_(5|187|188|197|198))_raw$')) END AS '\1_log1p',

    -- warning flags (NULL counts as "not > 0")
    coalesce(d.smart_5_raw > 0, false) OR coalesce(d.smart_187_raw > 0, false)
        OR coalesce(d.smart_188_raw > 0, false) OR coalesce(d.smart_197_raw > 0, false)
        OR coalesce(d.smart_198_raw > 0, false)                          AS any_critical_gt0,
    coalesce(d.smart_5_raw > 0, false)::INTEGER + coalesce(d.smart_187_raw > 0, false)::INTEGER
        + coalesce(d.smart_188_raw > 0, false)::INTEGER + coalesce(d.smart_197_raw > 0, false)::INTEGER
        + coalesce(d.smart_198_raw > 0, false)::INTEGER                  AS n_critical_gt0,

    -- dynamics
    COLUMNS('_delta_(1|7|30)d$'),
    COLUMNS('_max_7d$'),
    COLUMNS('_n_increase_days_30d$'),
    CASE WHEN f.first_nonzero_smart_5   <= d.date THEN d.date - f.first_nonzero_smart_5   END AS smart_5_days_since_first_nonzero,
    CASE WHEN f.first_nonzero_smart_187 <= d.date THEN d.date - f.first_nonzero_smart_187 END AS smart_187_days_since_first_nonzero,
    CASE WHEN f.first_nonzero_smart_188 <= d.date THEN d.date - f.first_nonzero_smart_188 END AS smart_188_days_since_first_nonzero,
    CASE WHEN f.first_nonzero_smart_197 <= d.date THEN d.date - f.first_nonzero_smart_197 END AS smart_197_days_since_first_nonzero,
    CASE WHEN f.first_nonzero_smart_198 <= d.date THEN d.date - f.first_nonzero_smart_198 END AS smart_198_days_since_first_nonzero,

    -- secondary SMART raw values ("Model A" set)
    d.smart_1_raw, d.smart_7_raw, d.smart_10_raw, d.smart_12_raw, d.smart_184_raw,
    d.smart_189_raw, d.smart_190_raw, d.smart_192_raw, d.smart_193_raw, d.smart_194_raw,
    d.smart_199_raw, d.smart_240_raw, d.smart_241_raw, d.smart_242_raw,

    -- missingness and quality flags carried from Silver
    COLUMNS('^is_missing_smart_'),
    d.flag_capacity_invalid,
    d.flag_poh_invalid
FROM d
LEFT JOIN smart_first_nonzero f USING (serial_number);
