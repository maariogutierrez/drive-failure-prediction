<div align="center">

# Drive Failure Prediction

**Which hard drives will fail in the next 30 days?**
Replace them on schedule instead of after they break.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-SQL-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Apache Iceberg](https://img.shields.io/badge/Apache_Iceberg-source-4E8EE9?style=for-the-badge&logo=apache&logoColor=white)](https://iceberg.apache.org/)
[![Apache Parquet](https://img.shields.io/badge/Apache_Parquet-storage-50ABF1?style=for-the-badge&logo=apache&logoColor=white)](https://parquet.apache.org/)
<br>
[![scikit-learn](https://img.shields.io/badge/scikit--learn-model-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-benchmark-2E7D32?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)](https://matplotlib.org/)
<br>
[![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/badge/Ruff-lint-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge)](LICENSE)

**Oscar Cuevas Martínez · Lorenzo Danese · Davide Ermellino · Archil Nadaraia · Mario Gutiérrez Delgado**

Universidad Politécnica de Madrid

</div>

---

## Architecture

![Architecture](docs/figures/readme_architecture.svg)

*Figure 1. Data flow from the public source to explained alerts. Numbers mark the four processing steps.*

Daily SMART telemetry from Backblaze flows through a **medallion pipeline** built in DuckDB
SQL. A calibrated model then scores every drive every day and raises an alert when the
risk is high enough to justify a replacement. Each alert comes with an explanation.

## Data

![Data splits](docs/figures/readme_timeline.svg)

*Figure 2. Time-based data splits, December 2023 to January 2026.*

The split is by time, never at random: the model is always tested on data from after the
period it was trained on.

## Results

![Results](docs/figures/readme_results.svg)

*Figure 3. (a) Total cost on 2025 against two baselines. (b) Global drivers of the selected model.*

- **25.5% cheaper** than waiting for drives to fail (95% CI 24.3–26.8%). The model prevents
  38% of failures.
- **Simple rules don't work.** Alerting on any SMART error costs 50% *more* than doing
  nothing, because of false alarms.
- **Simple is enough.** Logistic regression, random forest and LightGBM tie on validation,
  so the simplest model was chosen.
- **Blind spot.** Toshiba, WDC and HGST drives don't report SMART 187/188. The model catches
  only 7–13% of their failures, against 35% for Seagate.

## Quick start

Needs [uv](https://docs.astral.sh/uv/), 16 GB of RAM and about 18 GB of disk. Put
Backblaze's public read-only key
([here](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)) in `.env`.

```bash
uv sync && cp .env.example .env
uv run dfp check-source                                # pin the data snapshot
uv run dfp build --start 2023-12-01 --end 2026-01-31   # Bronze → Gold (~1 h)
uv run dfp model sample && uv run dfp model train --all
uv run dfp model compare && uv run dfp model select
uv run dfp model test                                  # final test, run once
uv run dfp model explain --part all && uv run dfp model report
uv run pytest && uv run ruff check
```

## Documentation

| | |
|---|---|
| [Model card](docs/model_card.md) | one-page summary for operators |
| [Model selection](docs/model_selection.md) | candidates compared on validation |
| [Test evaluation](docs/test_evaluation.md) | final results on 2025 |
| [Explainability](docs/explainability.md) | drivers, per-alert cards, stability |
| [Data dictionary](docs/data_dictionary.md) | every column of every table |
| [Run report](docs/run_report.md) | row counts and data checks |

## Data licence

Data: **Backblaze Drive Stats**, © Backblaze, Inc.
([source](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)). It is
free to use if Backblaze is cited and the data is not sold. No data is stored in this
repository. The code is released under the [MIT licence](LICENSE).
