-- =============================================================================
-- Modelling: running-max alert records of one model on one window (D14).
-- Input : {{ predictions }} (serial_number, date, {{ score }})
-- Output: per drive, the days whose score beats every EARLIER score of that drive.
-- The first day with score >= tau is always one of these records, so the replay
-- for any tau needs only this small table (a few rows per drive), not all rows.
-- =============================================================================
WITH scored AS (
    SELECT
        serial_number,
        date,
        {{ score }} AS score,
        max({{ score }}) OVER (
            PARTITION BY serial_number ORDER BY date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_max
    FROM {{ predictions }}
)
SELECT serial_number, date, score
FROM scored
WHERE prev_max IS NULL OR score > prev_max
ORDER BY serial_number, date
