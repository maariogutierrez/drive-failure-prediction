# runs/

Each `dfp` CLI run writes `runs/<UTC timestamp>.json` here (lineage). The JSON files are
git-ignored: they describe local runs. Each one records the git commit, the pinned Iceberg
metadata path and snapshot id, the date range, the cost-table file, row counts per layer and
month, duplicates removed, flagged-row counts, quality-check results and wall time.
