"""Lineage (runs/<timestamp>.json) and MLflow glue for `dfp model ...` (D18)."""

from __future__ import annotations

import datetime as dt
import os
from typing import Any

from drive_failure.config import MODELING_YAML, PROJECT_ROOT, file_sha256, load_source_pin
from drive_failure.lineage import ModelLineage, current_cost_table, gold_manifest_commits
from drive_failure.pipeline import paths


def start_lineage(command: str, cfg: dict[str, Any], mcfg: dict[str, Any]) -> ModelLineage:
    pin = load_source_pin(cfg)
    p = paths(cfg)
    return ModelLineage(
        command, p["runs"],
        source={k: pin.get(k) for k in ("metadata_path", "snapshot_id", "snapshot_timestamp")},
        gold_commits=gold_manifest_commits(p["gold_daily"]),
        cost_table=current_cost_table(p["costs"], dt.date.today()),
        modeling_config={"file": str(MODELING_YAML.relative_to(PROJECT_ROOT)),
                         "sha256": file_sha256(MODELING_YAML)},
    )


# ------------------------------------------------------------------- MLflow
EXPERIMENT = "wp3-drive-failure"


def mlflow_setup(mcfg: dict[str, Any]) -> None:
    """Local MLflow under mlruns/ (git-ignored): SQLite backend + file artifacts (D25).
    MLflow 3.18 refuses the plain file store unless an opt-out flag is set."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    root = PROJECT_ROOT / mcfg["paths"]["mlruns"]
    root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(root / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def log_mlflow_run(lin: ModelLineage, mcfg: dict[str, Any], run_name: str,
                   params: dict[str, Any], metrics: dict[str, float], tags: dict[str, Any],
                   artifacts: list) -> str:
    """One MLflow run per grid point / evaluation, with the lineage fields of D18."""
    import mlflow

    mlflow_setup(mcfg)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        commits = sorted({c for c in lin.data["gold_manifest_commits"].values() if c})
        mlflow.set_tags({
            **{k: str(v) for k, v in tags.items()},
            "git_commit": lin.data["git"]["commit"],
            "git_dirty": lin.data["git"]["dirty"],
            "source_snapshot_id": lin.data["source"]["snapshot_id"],
            "gold_manifest_commits": ",".join(commits),
            "cost_table": lin.data["cost_table"]["file"],
            "cost_table_sha256": lin.data["cost_table"]["sha256"],
            "modeling_config_sha256": lin.data["modeling_config"]["sha256"],
            "lineage_started_at": lin.data["started_at"],
        })
        mlflow.log_dict(lin.data["gold_manifest_commits"], "gold_manifest_commits.json")
        for a in artifacts:
            mlflow.log_artifact(str(a))
        return run.info.run_id
