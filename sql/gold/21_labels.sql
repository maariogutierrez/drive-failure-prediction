-- =============================================================================
-- Gold: labels for the rows in gold_features.
-- Input : gold_features, failure_events, drive_registry,
--         last available data date {{ data_end }}, horizon {{ horizon }} days
-- Output: TEMP TABLE gold_labels
--
-- Labels use FUTURE information by design (first failure date, last_seen).
-- They are never used as features.
--
-- label_status (first matching rule wins):
--   post_failure          t > first failure date (WP2: keep only the first failure)
--   excluded_failure_day  t = first failure date (no action is possible that day)
--   positive              1 <= days_to_failure <= {{ horizon }}
--   censored_period_end   t + {{ horizon }} > last available date: window not observable
--   censored_removed      drive removed (last seen) before t + {{ horizon }} without failing
--   negative              otherwise
-- label_fail_30d / _14d / _7d are 0/1 only when label_status is positive or
-- negative, NULL otherwise. The 7d/14d labels reuse the 30-day status, so the
-- three labels are defined on exactly the same rows (sensitivity checks).
-- =============================================================================
CREATE OR REPLACE TEMP TABLE gold_labels AS
WITH base AS (
    SELECT
        f.serial_number,
        f.date,
        fe.first_failure_date - f.date AS days_to_failure,   -- NULL if never fails in range
        r.terminal_status,
        r.last_seen
    FROM gold_features f
    LEFT JOIN failure_events fe USING (serial_number)
    LEFT JOIN drive_registry r  USING (serial_number)
),
status AS (
    SELECT
        *,
        CASE
            WHEN days_to_failure < 0                                  THEN 'post_failure'
            WHEN days_to_failure = 0                                  THEN 'excluded_failure_day'
            WHEN days_to_failure BETWEEN 1 AND {{ horizon }}          THEN 'positive'
            WHEN date + {{ horizon }} > {{ data_end }}                THEN 'censored_period_end'
            WHEN terminal_status = 'removed'
                 AND last_seen < date + {{ horizon }}                 THEN 'censored_removed'
            ELSE 'negative'
        END AS label_status
    FROM base
)
SELECT
    serial_number,
    date,
    days_to_failure,
    label_status,
    CASE WHEN label_status IN ('positive', 'negative')
         THEN coalesce(days_to_failure BETWEEN 1 AND {{ horizon }}, false)::INTEGER END AS label_fail_30d,
    CASE WHEN label_status IN ('positive', 'negative')
         THEN coalesce(days_to_failure BETWEEN 1 AND 14, false)::INTEGER END           AS label_fail_14d,
    CASE WHEN label_status IN ('positive', 'negative')
         THEN coalesce(days_to_failure BETWEEN 1 AND 7, false)::INTEGER END            AS label_fail_7d
FROM status;
