-- =============================================================================
-- Modelling: labelled rows for calibration and row-level metrics (D13, D24).
-- Input : {{ predictions }}. Only positive/negative rows carry a 0/1 label.
-- fold = md5_number(serial_number) % {{ folds }}: cross-fitting is by DRIVE, so a
-- drive's 30 correlated positive rows never sit on both sides of a fold.
-- =============================================================================
SELECT
    {{ score }}                                         AS score,
    CAST(label_status = 'positive' AS INTEGER)          AS y,
    CAST(md5_number(serial_number) % {{ folds }} AS INTEGER) AS fold
FROM {{ predictions }}
WHERE label_status IN ('positive', 'negative')
