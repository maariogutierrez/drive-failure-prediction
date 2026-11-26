-- =============================================================================
-- Bronze extract for one month: [{{ start }}, {{ end }}]
-- The date filter is pushed down into iceberg_scan, so only that month's data
-- files are read. The result is a transient in-memory table for this run only
-- (it is checked, then transformed into Silver); it is never persisted.
-- =============================================================================
CREATE OR REPLACE TEMP TABLE bronze_month AS
SELECT *
FROM {{ bronze }}
WHERE date BETWEEN {{ start }} AND {{ end }};
