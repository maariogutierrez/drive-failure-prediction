-- =============================================================================
-- Gold: labels for the rows in gold_features.
-- Input : gold_features, failure_events, drive_registry,
--         last available data date {{ data_end }}, horizon {{ horizon }} days
-- Output: TEMP VIEW gold_labels (gold_features + label columns; a view, so the wide
--         feature rows are materialized only once, in gold_daily)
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
CREATE OR REPLACE TEMP VIEW gold_labels AS
WITH base AS (
    SELECT
        f.*,
        fe.first_failure_date - f.date AS days_to_failure,   -- NULL if never fails in range
        r.terminal_status  AS _terminal_status,              -- label-only, dropped below
        r.last_seen        AS _last_seen                     -- label-only, dropped below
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
            WHEN _terminal_status = 'removed'
                 AND _last_seen < date + {{ horizon }}                THEN 'censored_removed'
            ELSE 'negative'
        END AS label_status
    FROM base
)
SELECT
    * EXCLUDE (_terminal_status, _last_seen),   -- registry end-state never leaves this view
    CASE WHEN label_status IN ('positive', 'negative')
         THEN coalesce(days_to_failure BETWEEN 1 AND {{ horizon }}, false)::INTEGER END AS label_fail_30d,
    CASE WHEN label_status IN ('positive', 'negative')
         THEN coalesce(days_to_failure BETWEEN 1 AND 14, false)::INTEGER END           AS label_fail_14d,
    CASE WHEN label_status IN ('positive', 'negative')
         THEN coalesce(days_to_failure BETWEEN 1 AND 7, false)::INTEGER END            AS label_fail_7d
FROM status;
