-- =============================================================================
-- Modelling: training sample (D11).
-- Input : {{ gold }} (Gold daily records of the train months)
-- Output: TEMP TABLE training_sample
--
--   * rows: split = 'train' and label_status IN ('positive', 'negative')
--   * ALL positives are kept
--   * negatives: deterministic hash sample, kept when
--       md5_number(serial_number || date) % {{ buckets }} < {{ beta_buckets }}
--     md5 (not DuckDB's hash()) so the sample never changes with the DuckDB version (D19)
--   * features are cast to FLOAT (float32); categoricals stay VARCHAR
--   * drive_bucket = md5_number(serial_number) % 100: a per-DRIVE hash used for the
--     early-stopping holdout (D21) and the out-of-fold target encoding (D20)
-- =============================================================================
CREATE OR REPLACE TEMP TABLE training_sample AS
SELECT
    serial_number,
    date,
    label_status,
    label_fail_30d,
    CAST(md5_number(serial_number) % 100 AS INTEGER) AS drive_bucket,
    {{ feature_projection }}
FROM {{ gold }}
WHERE split = 'train'
  AND label_status IN ('positive', 'negative')
  AND (label_status = 'positive'
       OR md5_number(serial_number || CAST(date AS VARCHAR)) % {{ buckets }} < {{ beta_buckets }});
