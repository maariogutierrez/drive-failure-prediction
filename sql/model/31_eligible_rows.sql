-- =============================================================================
-- Modelling: rows to score for one month of an evaluation window (D14).
-- Input : {{ gold }} (one Gold month), split {{ split }}
-- Eligible = label_status IN ({{ eligible }}). Failure-day and post-failure rows
-- are never scored. Row-level metrics later use only positive/negative rows.
-- =============================================================================
SELECT
    serial_number,
    date,
    split,
    label_status,
    days_to_failure,
    label_fail_30d,
    CAST(md5_number(serial_number) % 100 AS INTEGER) AS drive_bucket,
    {{ feature_projection }}
FROM {{ gold }}
WHERE split = {{ split }}
  AND label_status IN ({{ eligible }})
