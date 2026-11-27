"""Feature sets, leakage guard and train-only encoders (D12, D20).

Feature lists come from config/modeling.yaml only. Building a matrix fails if a
column with role label / label-only / identifier is present.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

ENGINEERED = {"model_train_afr"}


class LeakageError(ValueError):
    pass


# ---------------------------------------------------------------- feature sets
def feature_set(mcfg: dict[str, Any], name: str) -> list[str]:
    """'model_b' or 'model_a' as an ordered list of column names."""
    f = mcfg["features"]
    cols = [c for group in f["model_b"].values() for c in group]
    if name == "model_a":
        cols += [c for group in f["model_a_extra"].values() for c in group]
    elif name != "model_b":
        raise KeyError(f"unknown feature set {name!r} (model_a | model_b)")
    if len(cols) != len(set(cols)):
        raise ValueError(f"duplicate columns in feature set {name}")
    check_no_leakage(cols, mcfg)
    return cols


def gold_columns(mcfg: dict[str, Any]) -> list[str]:
    """Gold columns needed to build any feature set (Model A minus engineered ones)."""
    return [c for c in feature_set(mcfg, "model_a") if c not in ENGINEERED]


def check_no_leakage(columns: list[str] | pd.Index, mcfg: dict[str, Any]) -> None:
    f = mcfg["features"]
    forbidden = set(f["forbidden"])
    bad = [c for c in columns
           if c in forbidden or any(str(c).startswith(p) for p in f["forbidden_prefixes"])]
    if bad:
        raise LeakageError(f"label / label-only / identifier columns in the feature matrix: {bad}")


def feature_projection(columns: list[str], categorical: list[str]) -> str:
    """SQL projection: categoricals as VARCHAR, everything else as FLOAT (float32)."""
    return ",\n    ".join(
        f"CAST({c} AS VARCHAR) AS {c}" if c in categorical else f"CAST({c} AS FLOAT) AS {c}"
        for c in columns)


# ------------------------------------------------------------------- encoders
@dataclass
class TrainEncoders:
    """Fit on the TRAIN window only. Applied unchanged to val/test."""

    categories: dict[str, list[str]] = field(default_factory=dict)
    unseen: str = "__unseen__"
    fleet_afr: float = 0.0
    afr_full: dict[str, float] = field(default_factory=dict)
    afr_oof: dict[int, dict[str, float]] = field(default_factory=dict)
    folds: int = 5
    top_models: list[str] = field(default_factory=list)

    @classmethod
    def fit(cls, afr_stats: pd.DataFrame, train_sample: pd.DataFrame,
            mcfg: dict[str, Any]) -> TrainEncoders:
        """afr_stats: model_clean, fold, drive_days, failures (train split only).
        train_sample: the training rows (for the manufacturer categories)."""
        enc = mcfg["encoding"]
        k = float(enc["afr_smoothing_drive_years"])
        folds = int(enc["afr_oof_folds"])
        stats = afr_stats.copy()
        stats["drive_years"] = stats["drive_days"] / 365.25
        tot = stats[["drive_years", "failures"]].sum()
        fleet = float(tot["failures"] / tot["drive_years"])

        def smooth(failures: pd.Series, years: pd.Series) -> dict[str, float]:
            return ((failures + k * fleet) / (years + k)).astype(float).to_dict()

        per_model = stats.groupby("model_clean")[["drive_years", "failures"]].sum()
        afr_full = smooth(per_model["failures"], per_model["drive_years"])
        afr_oof = {}
        for fold in range(folds):
            other = stats[stats["fold"] != fold].groupby("model_clean")[
                ["drive_years", "failures"]].sum()
            afr_oof[fold] = smooth(other["failures"], other["drive_years"])
        by_exposure = per_model.sort_values(["drive_years"], ascending=False).index.tolist()
        categories = {
            "model_clean": sorted(per_model.index.astype(str)),
            "manufacturer": sorted(train_sample["manufacturer"].dropna().astype(str).unique()),
        }
        return cls(categories=categories, unseen=enc["unseen_category"], fleet_afr=fleet,
                   afr_full=afr_full, afr_oof=afr_oof, folds=folds,
                   top_models=by_exposure[: int(enc["logreg_top_models"])])

    def _category(self, s: pd.Series, col: str) -> pd.Categorical:
        cats = self.categories[col] + [self.unseen]
        v = s.astype("string").fillna(self.unseen)
        v = v.where(v.isin(self.categories[col]), self.unseen)
        return pd.Categorical(v.astype(str), categories=cats)

    def model_train_afr(self, df: pd.DataFrame, oof: bool) -> np.ndarray:
        """Smoothed train AFR of the row's model. oof=True (train rows): each drive's
        rate excludes its own fold, so a drive never sees its own failure (D20)."""
        models = df["model_clean"].astype("string").fillna(self.unseen)
        if not oof:
            return models.map(self.afr_full).fillna(self.fleet_afr).to_numpy(np.float32)
        fold = (df["drive_bucket"].to_numpy() % self.folds).astype(int)
        out = np.empty(len(df), dtype=np.float32)
        for f in range(self.folds):
            m = fold == f
            out[m] = models[m].map(self.afr_oof[f]).fillna(self.fleet_afr).to_numpy(np.float32)
        return out

    def transform(self, df: pd.DataFrame, columns: list[str], mcfg: dict[str, Any],
                  oof: bool = False) -> pd.DataFrame:
        """Feature matrix with exactly `columns`, numerics float32, categoricals fixed."""
        check_no_leakage(columns, mcfg)
        cat_cols = set(mcfg["features"]["categorical"])
        out = {}
        for c in columns:
            if c == "model_train_afr":
                out[c] = self.model_train_afr(df, oof)
            elif c in cat_cols:
                out[c] = self._category(df[c], c)
            else:
                out[c] = df[c].to_numpy(dtype=np.float32, na_value=np.nan)
        X = pd.DataFrame(out, index=df.index)
        check_no_leakage(X.columns, mcfg)
        return X
