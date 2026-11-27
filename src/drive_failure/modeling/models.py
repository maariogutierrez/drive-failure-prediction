"""Candidate models behind one interface (Task 3).

Every candidate takes the feature matrix from TrainEncoders.transform (numerics
float32, categoricals with fixed train categories) and returns a probability in
the SAMPLED space; the prior correction (calibration.py) maps it back.
"""

from __future__ import annotations

import itertools
import os
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

OTHER = "__other__"


def signed_log1p(x):
    """sign(x) * log1p(|x|): tames heavy-tailed counts and deltas before scaling (D22)."""
    return np.sign(x) * np.log1p(np.abs(x))


def grid_points(spec: dict[str, Any]) -> list[dict[str, Any]]:
    grid = spec.get("grid") or {}
    keys = sorted(grid)
    return [dict(zip(keys, vals, strict=True)) for vals in itertools.product(
        *(grid[k] for k in keys))] or [{}]


def run_id(candidate: str, params: dict[str, Any]) -> str:
    abbrev = {"C": "C", "min_samples_leaf": "msl", "num_leaves": "nl",
              "min_child_samples": "mcs"}
    parts = [f"{abbrev.get(k, k)}{v}" for k, v in sorted(params.items())]
    return "-".join([candidate, *parts])


class Candidate:
    """Common interface: fit(X, y, X_es, y_es), predict(X) -> sampled-space probability."""

    family: str = ""
    needs_training = True

    def __init__(self, candidate: str, params: dict[str, Any], spec: dict[str, Any],
                 columns: list[str], mcfg: dict[str, Any], seed: int, encoders=None):
        self.candidate, self.params, self.spec = candidate, params, spec
        self.encoders = encoders
        self.columns, self.mcfg, self.seed = columns, mcfg, seed
        self.categorical = [c for c in columns if c in mcfg["features"]["categorical"]]
        self.info: dict[str, Any] = {}

    def fit(self, X: pd.DataFrame, y: np.ndarray, X_es=None, y_es=None) -> Candidate:
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def save(self, folder) -> None:
        joblib.dump(self, folder / "model.joblib", compress=3)


class RuleModel(Candidate):
    """smart_rule: alert on the first day any_critical_gt0 is true. No training."""

    family, needs_training = "rule", False

    def fit(self, X, y, X_es=None, y_es=None):
        return self

    def predict(self, X):
        return X[self.spec["column"]].to_numpy(dtype=np.float64)


class LogRegModel(Candidate):
    """L2 logistic regression: signed log1p on counts, median imputation (missing flags
    are already features), standardization, one-hot manufacturer and top-N models."""

    family = "logreg"

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        top = set(self.top_models)
        X["model_clean"] = X["model_clean"].astype(str).where(
            X["model_clean"].astype(str).isin(top), OTHER)
        X["manufacturer"] = X["manufacturer"].astype(str)
        return X

    def fit(self, X, y, X_es=None, y_es=None):
        enc = self.encoders
        self.top_models = list(enc.top_models)
        binary = [c for c in self.columns if c.startswith(("is_missing_", "flag_"))
                  or c == "any_critical_gt0"]
        numeric = [c for c in self.columns if c not in self.categorical]
        counts = [c for c in numeric if c not in binary and c != "model_train_afr"]
        plain = [c for c in numeric if c not in counts]
        cats = [sorted(enc.categories["manufacturer"] + [enc.unseen]),
                sorted(self.top_models + [OTHER])]
        slog = (FunctionTransformer(signed_log1p) if self.spec.get("signed_log1p")
                else "passthrough")
        pre = ColumnTransformer([
            ("counts", Pipeline([("slog", slog),
                                 ("impute", SimpleImputer(strategy="median",
                                                          keep_empty_features=True)),
                                 ("scale", StandardScaler())]), counts),
            ("plain", Pipeline([("impute", SimpleImputer(strategy="median",
                                                         keep_empty_features=True)),
                                ("scale", StandardScaler())]), plain),
            ("cat", OneHotEncoder(categories=cats, handle_unknown="ignore",
                                  sparse_output=False), ["manufacturer", "model_clean"]),
        ])
        self.pipe = Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(C=float(self.params["C"]), solver="lbfgs",
                                       max_iter=int(self.spec["max_iter"]),
                                       random_state=self.seed)),
        ])
        self.pipe.fit(self._prep(X), y)
        self.info["n_iter"] = int(self.pipe.named_steps["clf"].n_iter_[0])
        return self

    def predict(self, X):
        return self.pipe.predict_proba(self._prep(X))[:, 1]


def _ordinal(X: pd.DataFrame, categorical: list[str]) -> np.ndarray:
    """Categoricals -> their fixed train codes; numerics as float32."""
    out = X.copy()
    for c in categorical:
        out[c] = out[c].cat.codes.astype(np.float32)
    return out.to_numpy(dtype=np.float32)


class RandomForestModel(Candidate):
    """Random forest: ordinal-encoded categoricals, median imputation of NaN."""

    family = "random_forest"

    def fit(self, X, y, X_es=None, y_es=None):
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        A = self.imputer.fit_transform(_ordinal(X, self.categorical)).astype(np.float32)
        self.clf = RandomForestClassifier(
            n_estimators=int(self.spec["n_estimators"]),
            min_samples_leaf=int(self.params["min_samples_leaf"]),
            max_features=self.spec["max_features"], n_jobs=-1, random_state=self.seed)
        self.clf.fit(A, y)
        return self

    def predict(self, X):
        A = self.imputer.transform(_ordinal(X, self.categorical)).astype(np.float32)
        return self.clf.predict_proba(A)[:, 1]


class LightGBMModel(Candidate):
    """LightGBM: native categoricals and NaN, monotone +1 on critical-signal features,
    early stopping (logloss) on the drive-hash holdout of the training sample (D21)."""

    family = "lightgbm"

    def lgb_params(self) -> dict[str, Any]:
        mono = set(self.mcfg["features"]["monotone_increasing"])
        return {
            "objective": "binary", "metric": "binary_logloss",
            "learning_rate": float(self.spec["learning_rate"]),
            "num_leaves": int(self.params["num_leaves"]),
            "min_child_samples": int(self.params["min_child_samples"]),
            "feature_fraction": float(self.spec["feature_fraction"]),
            "bagging_fraction": float(self.spec["bagging_fraction"]),
            "bagging_freq": int(self.spec["bagging_freq"]),
            "monotone_constraints": [1 if c in mono else 0 for c in self.columns],
            "seed": self.seed, "deterministic": True, "force_row_wise": True,
            "num_threads": os.cpu_count() or 4, "verbosity": -1,
        }

    def fit(self, X, y, X_es=None, y_es=None):
        train = lgb.Dataset(X, y, categorical_feature=self.categorical, free_raw_data=True)
        valid = lgb.Dataset(X_es, y_es, reference=train)
        self.booster = lgb.train(
            self.lgb_params(), train, num_boost_round=int(self.spec["num_boost_round"]),
            valid_sets=[valid], valid_names=["es_holdout"],
            callbacks=[lgb.early_stopping(int(self.spec["early_stopping_rounds"]),
                                          verbose=False)])
        self.info["best_iteration"] = int(self.booster.best_iteration)
        self.info["es_holdout_logloss"] = float(
            self.booster.best_score["es_holdout"]["binary_logloss"])
        return self

    def predict(self, X):
        return self.booster.predict(X, num_iteration=self.booster.best_iteration)


FACTORIES = {"rule": RuleModel, "logreg": LogRegModel, "random_forest": RandomForestModel,
             "lightgbm": LightGBMModel}


def make_candidate(candidate: str, params: dict[str, Any], mcfg: dict[str, Any],
                   columns: list[str], encoders=None) -> Candidate:
    spec = resolved_spec(mcfg, candidate)
    return FACTORIES[spec["kind"]](candidate, params, spec, columns, mcfg, int(mcfg["seed"]),
                                   encoders)


def resolved_spec(mcfg: dict[str, Any], candidate: str) -> dict[str, Any]:
    """A candidate's settings. `params_from: X` inherits X's fixed settings (learning rate,
    fractions, rounds...); its own keys (features) win, and X's grid is not inherited."""
    spec = dict(mcfg["candidates"][candidate])
    src = spec.get("params_from")
    if src:
        base = {k: v for k, v in mcfg["candidates"][src].items() if k not in ("grid",)}
        spec = {**base, **spec}
    return spec
