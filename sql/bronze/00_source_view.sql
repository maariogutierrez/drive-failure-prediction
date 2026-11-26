-- =============================================================================
-- Bronze: bronze.drivestats
-- A VIEW over the remote Backblaze Iceberg table. No local copy (decision D1).
--
-- WP2 rules implemented here:
--   * Read SMART columns BY NAME (the schema changes over time). The projection
--     {{ projection }} is built by the orchestrator from the live schema: every
--     required column that exists is selected by name; a required SMART column
--     that is missing becomes a typed NULL (and a warning is logged in lineage).
--   * The source is the PINNED metadata file from config/source.yaml
--     ({{ source }} = iceberg_scan('<pinned metadata.json>')), never "latest".
--   * Only the ~30 needed columns are projected. Callers must always filter on
--     `date` so DuckDB prunes the monthly partitions (date_month) remotely.
-- =============================================================================
CREATE SCHEMA IF NOT EXISTS bronze;

CREATE OR REPLACE VIEW bronze.drivestats AS
SELECT
    {{ projection }}
FROM {{ source }};
