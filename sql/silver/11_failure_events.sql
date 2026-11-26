-- =============================================================================
-- Silver: failure events (whole range read by this run).
-- Input : {{ silver_daily }}  (deduplicated daily telemetry, all months in range)
-- Output: TEMP TABLE failure_events  (one row per failed serial_number)
--
-- WP2 rules implemented:
--   * "If a failed drive reappears, keep only its first failure": the event date
--     is the FIRST date with failure = 1. Later rows of that serial are marked
--     flag_post_failure in the Silver view (14_silver_view.sql).
--   * Drives that disappear without failing are NOT failures; they are
--     "removed" in the drive registry (12_drive_registry.sql).
-- Note: history starts at the beginning of the read range (2023-12-01); a drive
-- that failed before it cannot be seen.
-- =============================================================================
CREATE OR REPLACE TEMP TABLE failure_events AS
SELECT
    serial_number,
    min(date)                           AS first_failure_date,
    arg_min(model_clean, date)          AS model_clean,
    arg_min(manufacturer, date)         AS manufacturer,
    count(*)                            AS n_failure_rows   -- > 1 means it reappeared
FROM {{ silver_daily }}
WHERE failure = 1
GROUP BY serial_number;
