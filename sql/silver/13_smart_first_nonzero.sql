-- =============================================================================
-- Silver: first non-zero date of each critical SMART attribute, per drive.
-- Input : {{ silver_daily }} (all months in range)
-- Output: TEMP TABLE smart_first_nonzero
--
-- Used by Gold feature days_since_first_nonzero. Gold only uses the value when
-- first_nonzero_date <= t, which equals "the first non-zero date <= t", so no
-- future information leaks (rows after t can only produce dates after t).
-- History is truncated at the start of the read range (2023-12-01): a counter
-- that became non-zero before that date shows its first date inside the range.
-- =============================================================================
CREATE OR REPLACE TEMP TABLE smart_first_nonzero AS
SELECT
    serial_number,
    min(date) FILTER (WHERE smart_5_raw   > 0) AS first_nonzero_smart_5,
    min(date) FILTER (WHERE smart_187_raw > 0) AS first_nonzero_smart_187,
    min(date) FILTER (WHERE smart_188_raw > 0) AS first_nonzero_smart_188,
    min(date) FILTER (WHERE smart_197_raw > 0) AS first_nonzero_smart_197,
    min(date) FILTER (WHERE smart_198_raw > 0) AS first_nonzero_smart_198
FROM {{ silver_daily }}
GROUP BY serial_number;
