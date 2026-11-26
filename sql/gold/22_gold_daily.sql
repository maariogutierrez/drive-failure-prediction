-- =============================================================================
-- Gold: daily drive record = features + labels + split, for one month.
-- Output: TEMP TABLE gold_daily (one row per serial_number x date; PK)
--
-- split (dates from config/pipeline.yaml):
--   {{ split_case }}
-- purge and gap months stop any 30-day label window from crossing from
-- train into val, or from val into test.
-- =============================================================================
CREATE OR REPLACE TEMP TABLE gold_daily AS
SELECT
    f.*,
    l.days_to_failure,
    l.label_status,
    l.label_fail_30d,
    l.label_fail_14d,
    l.label_fail_7d,
    {{ split_case }} AS split
FROM gold_features f
JOIN gold_labels l USING (serial_number, date);
