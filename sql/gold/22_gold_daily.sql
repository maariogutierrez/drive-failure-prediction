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
    *,
    {{ split_case }} AS split
FROM gold_labels;
