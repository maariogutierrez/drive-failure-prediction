-- =============================================================================
-- Modelling: the drives of an evaluation window W = [{{ start }}, {{ end }}] (D14).
-- Input : {{ gold }} (Gold months of W), {{ failure_event }} (Gold failure events)
-- Output: one row per drive in the replay universe:
--   drives with at least one eligible row in W
--   UNION drives whose first failure f is in W (even with no eligible row: always FN)
-- first_failure_date is the drive's first failure anywhere in the data (may be
-- before, inside or after W, or NULL).
-- =============================================================================
WITH eligible AS (
    SELECT DISTINCT serial_number
    FROM {{ gold }}
    WHERE date BETWEEN {{ start }} AND {{ end }}
      AND label_status IN ({{ eligible }})
),
fails_in_window AS (
    SELECT serial_number
    FROM {{ failure_event }}
    WHERE first_failure_date BETWEEN {{ start }} AND {{ end }}
),
universe AS (
    SELECT serial_number FROM eligible
    UNION
    SELECT serial_number FROM fails_in_window
)
SELECT u.serial_number, fe.first_failure_date
FROM universe u
LEFT JOIN {{ failure_event }} fe USING (serial_number)
ORDER BY u.serial_number
