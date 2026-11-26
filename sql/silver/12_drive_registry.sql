-- =============================================================================
-- Silver: drive registry (whole range read by this run).
-- Input : {{ silver_daily }}, failure_events, data end date {{ data_end }}
-- Output: TEMP TABLE drive_registry  (one row per serial_number)
--
-- !!! LABEL-ONLY TABLE !!!
-- last_seen and terminal_status describe the drive's FUTURE relative to any
-- day t inside the range. They are used only to build labels/censoring in Gold
-- (21_labels.sql) and must NEVER become Gold features. A Gold quality check
-- enforces that these columns do not appear in Gold daily records.
--
-- WP2 rule: drives that disappear without failing are "removed", not "failed".
--   terminal_status = 'failed'        drive has a failure event in range
--                   = 'removed'       last seen before the data end, no failure
--                   = 'active_at_end' still reporting on the last data day
-- =============================================================================
CREATE OR REPLACE TEMP TABLE drive_registry AS
WITH per_drive AS (
    SELECT
        serial_number,
        -- latest observed identity values (label-only table, so "latest" is fine here)
        arg_max(model_clean, date)                                         AS model_clean,
        arg_max(manufacturer, date)                                        AS manufacturer,
        arg_max(capacity_tb, date) FILTER (WHERE capacity_tb IS NOT NULL)  AS capacity_tb,
        min(date)                                                          AS first_seen,
        max(date)                                                          AS last_seen,
        count(*)                                                           AS n_days_observed
    FROM {{ silver_daily }}
    GROUP BY serial_number
)
SELECT
    d.*,
    fe.first_failure_date,
    CASE
        WHEN fe.serial_number IS NOT NULL   THEN 'failed'
        WHEN d.last_seen < {{ data_end }}   THEN 'removed'
        ELSE 'active_at_end'
    END AS terminal_status
FROM per_drive d
LEFT JOIN failure_events fe USING (serial_number);
