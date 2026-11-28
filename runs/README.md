# runs/

Each `dfp` CLI run writes `runs/<UTC timestamp>.json` here (lineage). The JSON files are
git-ignored: they describe local runs.

**Pipeline runs** (`dfp silver | gold | build | summary`) record the git commit, the pinned
Iceberg metadata path and snapshot id, the date range, the cost-table file, row counts per
layer and month, duplicates removed, flagged-row counts, quality-check results, wall time
and peak memory.

**Modelling runs** (`dfp model sample | train | compare | select | test | report`) are
written by `ModelLineage`, a subclass of the same `Lineage` class. They record the git
commit, the pinned snapshot, the commit that built each Gold month, the cost table and its
SHA-256, the SHA-256 of `config/modeling.yaml`, warnings (for example a forced second test
run), wall time, peak memory and a `modeling` section with the step's results (sample
stats, trained run ids, comparison, selection, test headline).

**Explain runs** (`dfp model explain --part global|local|stability|all`) are modelling runs
too. Their `modeling.explain` section records the part, t*, the reference logit, the
global ranks and the consistency checks (local: alert and miss counts; stability: rank
intervals; agreement: Spearman ρ). `docs/explainability.md` lists every explain lineage
file it draws on.

**MLflow** (D18, D25): every grid point, the val comparison and the test run are also
MLflow runs in the local store `mlruns/` (SQLite `mlruns/mlflow.db`, artifacts in
`mlruns/artifacts/`, git-ignored). Browse them with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

The docs (`docs/model_selection.md`, `docs/test_evaluation.md`) name the lineage file
behind every number they show.
