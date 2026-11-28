-- =============================================================================
-- Explainability: the last eligible day of given drives in a window (D32).
-- Used for missed failures (FN): how far below t* the drive stayed on its last
-- scored day before failing.
-- =============================================================================
SELECT g.serial_number, max(g.date) AS date
FROM {{ gold }} g
WHERE g.split = {{ split }}
  AND g.label_status IN ({{ statuses }})
  AND g.serial_number IN (SELECT serial_number FROM {{ keys }})
GROUP BY g.serial_number
