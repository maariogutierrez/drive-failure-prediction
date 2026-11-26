-- =============================================================================
-- Silver: the daily telemetry view used by Gold.
-- Input : {{ silver_daily }}, failure_events
-- Output: TEMP VIEW silver_daily_telemetry
--
-- Adds flag_post_failure: rows of a drive AFTER its first failure (WP2: "if a
-- failed drive reappears, keep only its first failure"). The rows are kept and
-- flagged, never deleted. It is a view because the flag needs the whole range,
-- while daily telemetry is materialized month by month.
-- =============================================================================
CREATE OR REPLACE TEMP VIEW silver_daily_telemetry AS
SELECT
    s.*,
    coalesce(s.date > fe.first_failure_date, false) AS flag_post_failure
FROM {{ silver_daily }} s
LEFT JOIN failure_events fe USING (serial_number);
