-- =============================================================================
-- Silver: daily telemetry, one month at a time.
-- Input : {{ bronze_rows }}  (Bronze rows of one month)
-- Output: TEMP TABLE silver_daily_new  (one row per serial_number x date)
--
-- WP2 rules implemented (each CTE says which):
--   R1 safe casts       - every typed column goes through TRY_CAST.
--   R2 model names      - model_clean = trimmed, upper-case, single spaces;
--                         manufacturer derived from the model prefix.
--   R3 impossible values - capacity_bytes <= 0 and power-on hours < 0 or
--                         > {{ max_poh }} h become NULL plus a flag. Rows are
--                         flagged, never deleted.
--   R4 missing SMART    - NULL stays NULL (never 0) + is_missing_smart_<x>.
--   R5 dedup            - one row per primary key (serial_number, date).
-- =============================================================================
CREATE OR REPLACE TEMP TABLE silver_daily_new AS
WITH

-- R1: safe casts. Bronze already projects the needed columns by name.
typed AS (
    SELECT
        TRY_CAST(date AS DATE)                                  AS date,
        TRY_CAST(serial_number AS VARCHAR)                      AS serial_number,
        TRY_CAST(model AS VARCHAR)                              AS model_raw,
        TRY_CAST(capacity_bytes AS BIGINT)                      AS capacity_bytes_raw,
        TRY_CAST(failure AS INTEGER)                            AS failure,
        TRY_CAST(COLUMNS('^smart_\d+_(raw|normalized)$') AS BIGINT)
    FROM {{ bronze_rows }}
),

-- R2 + R3: normalize model names, null-and-flag impossible values.
cleaned AS (
    SELECT
        * EXCLUDE (capacity_bytes_raw, smart_9_raw),
        upper(regexp_replace(trim(model_raw), '\s+', ' ', 'g'))  AS model_clean,

        -- R3: capacity_bytes <= 0 (Backblaze uses -1 for "unknown") -> NULL + flag
        CASE WHEN capacity_bytes_raw > 0 THEN capacity_bytes_raw END        AS capacity_bytes,
        CASE WHEN capacity_bytes_raw > 0 THEN capacity_bytes_raw / 1e12 END AS capacity_tb,
        coalesce(capacity_bytes_raw <= 0, false)                            AS flag_capacity_invalid,

        -- R3: power-on hours = SMART 9 raw; negative or > max -> NULL + flag
        CASE WHEN smart_9_raw BETWEEN 0 AND {{ max_poh }} THEN smart_9_raw END AS power_on_hours,
        coalesce(smart_9_raw < 0 OR smart_9_raw > {{ max_poh }}, false)       AS flag_poh_invalid,

        -- used only to rank duplicates (R5)
        list_count(list_value(*COLUMNS('^smart_\d+_(raw|normalized)$')))   AS n_smart_nonnull,
        md5(list_value(*COLUMNS('^smart_\d+_(raw|normalized)$'))::VARCHAR)  AS row_fingerprint
    FROM typed
),

with_manufacturer AS (
    SELECT
        *,
        -- R2: manufacturer from the model prefix (documented in data_dictionary.md)
        CASE
            WHEN model_clean LIKE 'ST%'                                  THEN 'Seagate'
            WHEN model_clean LIKE 'HGST%' OR model_clean LIKE 'HUH%'     THEN 'HGST'
            WHEN model_clean LIKE 'WDC%'  OR model_clean LIKE 'WUH%'     THEN 'WDC'
            WHEN model_clean LIKE 'TOSHIBA%' OR model_clean LIKE 'MG%'   THEN 'Toshiba'
            ELSE 'Other'
        END AS manufacturer
    FROM cleaned
),

-- R5: deterministic dedup on (serial_number, date):
--   1. prefer the row with failure = 1 (never lose a failure),
--   2. then the row with more non-null SMART values,
--   3. then a content fingerprint, so re-runs always pick the same row.
ranked AS (
    SELECT
        *,
        count(*) OVER (PARTITION BY serial_number, date) AS n_source_rows,
        row_number() OVER (
            PARTITION BY serial_number, date
            ORDER BY failure DESC NULLS LAST, n_smart_nonnull DESC, row_fingerprint,
                     model_raw, capacity_bytes
        ) AS rn
    FROM with_manufacturer
)

SELECT
    -- primary key
    date,
    serial_number,
    -- identity
    model_raw,
    model_clean,
    manufacturer,
    capacity_bytes,
    capacity_tb,
    -- failure flag, kept as 0/1
    failure,
    -- age
    power_on_hours,
    -- critical SMART (raw + normalized)
    smart_5_raw,   smart_5_normalized,
    smart_9_normalized,
    smart_187_raw, smart_187_normalized,
    smart_188_raw, smart_188_normalized,
    smart_197_raw, smart_197_normalized,
    smart_198_raw, smart_198_normalized,
    -- secondary SMART (raw)
    smart_1_raw, smart_7_raw, smart_10_raw, smart_12_raw, smart_184_raw, smart_189_raw,
    smart_190_raw, smart_192_raw, smart_193_raw, smart_194_raw, smart_199_raw,
    smart_240_raw, smart_241_raw, smart_242_raw,
    -- R4: missingness flags for the Model B key attributes (NULL stays NULL)
    smart_5_raw   IS NULL AS is_missing_smart_5,
    power_on_hours IS NULL AND NOT flag_poh_invalid AS is_missing_smart_9,
    smart_187_raw IS NULL AS is_missing_smart_187,
    smart_188_raw IS NULL AS is_missing_smart_188,
    smart_197_raw IS NULL AS is_missing_smart_197,
    smart_198_raw IS NULL AS is_missing_smart_198,
    -- R3 quality flags
    flag_capacity_invalid,
    flag_poh_invalid,
    -- R5 dedup trace: how many Bronze rows shared this key
    n_source_rows,
    n_smart_nonnull
FROM ranked
WHERE rn = 1;
