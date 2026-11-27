-- =============================================================================
-- Modelling: exposure and failures per drive model on the TRAIN window (D12, D20).
-- Input : {{ gold }} (Gold daily records of the train months)
-- Output: one row per (model_clean, fold)
--   drive_days = observed days (post-failure rows excluded)
--   failures   = first failures (label_status = 'excluded_failure_day' is exactly
--                the first-failure day of a drive)
--   fold       = (md5_number(serial_number) % 100) % {{ folds }}, the same per-drive
--                hash as training_sample.drive_bucket, for out-of-fold encoding.
-- Only split = 'train' rows are read: val/test labels can never reach the encoder.
-- =============================================================================
SELECT
    model_clean,
    CAST(md5_number(serial_number) % 100 AS INTEGER) % {{ folds }} AS fold,
    count(*)                                                   AS drive_days,
    count(*) FILTER (WHERE label_status = 'excluded_failure_day') AS failures
FROM {{ gold }}
WHERE split = 'train'
  AND label_status <> 'post_failure'
GROUP BY ALL
ORDER BY model_clean, fold
