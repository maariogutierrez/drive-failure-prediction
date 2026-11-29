<div align="center">

# Drive Failure Prediction

**Predicts hard-drive failures 30 days ahead, so drives are replaced before they break.**

Oscar Cuevas Martínez · Lorenzo Danese · Davide Ermellino · Archil Nadaraia · Mario Gutiérrez Delgado
<br>
<sub>Universidad Politécnica de Madrid</sub>

[![Python 3.12](https://img.shields.io/badge/Python_3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/) [![Apache Iceberg](https://img.shields.io/badge/Apache_Iceberg-4E8EE9?logo=apache&logoColor=white)](https://iceberg.apache.org/) [![Apache Parquet](https://img.shields.io/badge/Apache_Parquet-50ABF1?logo=apache&logoColor=white)](https://parquet.apache.org/) [![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/) [![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32)](https://lightgbm.readthedocs.io/) [![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
<br>
[![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/) [![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/) [![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)](https://matplotlib.org/) [![uv](https://img.shields.io/badge/uv-DE5FE9?logo=uv&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/) [![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)](https://pytest.org/) [![License MIT](https://img.shields.io/badge/License_MIT-555555)](LICENSE)

[Architecture](#architecture) · [Data](#data) · [Results](#results) · [Quick start](#quick-start) · [Documentation](#documentation)

</div>

---

A DuckDB pipeline turns 240 million daily SMART records from
[Backblaze](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) into
features. A calibrated model then flags the drives at risk and explains each alert. On 2025
data it **cuts maintenance cost by 25.5%** compared with replacing drives only after they
fail. It is built for storage operators who want to plan replacements.

## Architecture

![Architecture](docs/figures/readme_architecture.svg)

*Figure 1. Data flow from the public source to explained alerts. Numbers mark the four processing steps.*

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
