-- =============================================================================
-- Gold summary: per-split counts (written to data/gold/summary/).
-- Input : {{ gold_daily }} (all Gold months), failure_events
-- failure_events counts first failures whose date lies in the split.
-- =============================================================================
CREATE OR REPLACE TEMP TABLE gold_summary AS
WITH per_split AS (
    SELECT
        split,
        min(date)                                                    AS first_date,
        max(date)                                                    AS last_date,
        count(*)                                                     AS rows,
        count(DISTINCT serial_number)                                AS drives,
        count(*) FILTER (WHERE label_status = 'positive')            AS positives,
        count(*) FILTER (WHERE label_status = 'negative')            AS negatives,
        count(*) FILTER (WHERE label_status = 'excluded_failure_day') AS excluded_failure_day,
        count(*) FILTER (WHERE label_status = 'censored_period_end') AS censored_period_end,
        count(*) FILTER (WHERE label_status = 'censored_removed')    AS censored_removed,
        count(*) FILTER (WHERE label_status = 'post_failure')        AS post_failure
    FROM {{ gold_daily }}
    GROUP BY split
),
events AS (
    SELECT g.split, count(DISTINCT g.serial_number) AS failure_events
    FROM {{ gold_daily }} g
    JOIN failure_events fe
      ON fe.serial_number = g.serial_number AND fe.first_failure_date = g.date
    GROUP BY g.split
)
SELECT p.split, p.first_date, p.last_date, p.rows, p.drives,
       coalesce(e.failure_events, 0) AS failure_events,
       p.positives, p.negatives, p.excluded_failure_day, p.censored_period_end,
       p.censored_removed, p.post_failure
FROM per_split p
LEFT JOIN events e USING (split)
ORDER BY p.first_date;
