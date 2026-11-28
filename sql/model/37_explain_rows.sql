-- =============================================================================
-- Explainability: Gold rows to explain (D28-D33).
-- Input : {{ gold }} (Gold months of one split), split {{ split }}
-- Rows: label_status IN ({{ statuses }}) and
--   either a deterministic md5 hash sample (rate {{ rate_ppm }} per million, salt
--   {{ salt }}, independent of the training sample's hash),
--   or a (serial_number, date) key listed in {{ keys }} (e.g. every alert row).
-- =============================================================================
SELECT
    g.serial_number,
    g.date,
    g.split,
    g.label_status,
    g.days_to_failure,
    g.label_fail_30d,
    CAST(md5_number(g.serial_number) % 100 AS INTEGER) AS drive_bucket,
    {{ feature_projection }}
FROM {{ gold }} g
WHERE g.split = {{ split }}
  AND g.label_status IN ({{ statuses }})
  AND (md5_number(g.serial_number || CAST(g.date AS VARCHAR) || {{ salt }}) % 1000000
           < {{ rate_ppm }}
       OR EXISTS (SELECT 1 FROM {{ keys }} k
                  WHERE k.serial_number = g.serial_number AND k.date = g.date))
