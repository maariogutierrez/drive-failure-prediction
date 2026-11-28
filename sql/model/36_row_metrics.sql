-- =============================================================================
-- Modelling: exact row-level metrics in DuckDB (D26), so test's ~117M labelled
-- rows never have to be loaded into Python.
-- Input : {{ predictions }}; rows with label_status positive (y = 1) / negative (y = 0)
-- Same definitions as scikit-learn:
--   pr_auc   = average precision = sum over score thresholds (descending) of
--              (recall_k - recall_{k-1}) * precision_k, ties grouped
--   roc_auc  = P(score_pos > score_neg) + 0.5 * P(tie)  (Mann-Whitney)
--   brier    = mean((p - y)^2)
--   log_loss = -mean(y ln p + (1 - y) ln(1 - p)), p clipped to [1e-12, 1 - 1e-12]
-- =============================================================================
WITH s AS (
    SELECT CAST({{ score }} AS DOUBLE)                   AS p,
           CAST(label_status = 'positive' AS INTEGER)    AS y
    FROM {{ predictions }}
    WHERE label_status IN ('positive', 'negative')
),
clipped AS (                    -- clip p first, then use 1 - p (same rounding as Python)
    SELECT p, y, greatest(least(p, 1 - 1e-12), 1e-12) AS pc FROM s
),
totals AS (
    SELECT count(*) AS n, sum(y) AS npos, count(*) - sum(y) AS nneg,
           avg((p - y) * (p - y)) AS brier,
           -avg(y * ln(pc) + (1 - y) * ln(1 - pc)) AS log_loss
    FROM clipped
),
ties AS (                       -- one row per distinct score
    SELECT p, sum(y) AS tp, count(*) - sum(y) AS fp
    FROM s
    GROUP BY p
),
cum AS (                        -- cumulative counts from the highest score down
    SELECT tp, fp,
           sum(tp) OVER (ORDER BY p DESC ROWS UNBOUNDED PRECEDING) AS ctp,
           sum(fp) OVER (ORDER BY p DESC ROWS UNBOUNDED PRECEDING) AS cfp
    FROM ties
)
SELECT
    sum(c.tp / t.npos * c.ctp / (c.ctp + c.cfp))                       AS pr_auc,
    sum(c.tp * ((t.nneg - c.cfp) + 0.5 * c.fp) / (t.npos * t.nneg))    AS roc_auc,
    any_value(t.brier)                                                  AS brier,
    any_value(t.log_loss)                                               AS log_loss,
    any_value(t.n)                                                      AS labelled_rows,
    any_value(t.npos)                                                   AS positive_rows
FROM cum c CROSS JOIN totals t
