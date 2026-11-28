"""Explainability of the frozen selected model (D27-D34).

The selected model is a logistic regression: final score = isotonic(prior(σ(w·z + b))).
Both outer maps are monotone, so the alert decision is fully set by the linear logit
w·z + b, and the logit decomposes EXACTLY into per-column contributions against a
reference point (D28): logit = logit_ref + Σ_j w_j (z_j − z_ref,j). Columns are grouped
into feature families (D27) because collinear transforms of one SMART attribute share
credit arbitrarily (Lundberg & Lee, 2017: linear SHAP assumes independent features).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from drive_failure.config import PROJECT_ROOT
from drive_failure.modeling.calibration import prior_correct
from drive_failure.modeling.features import check_no_leakage, feature_set

MODEL_ONE_HOT = ("manufacturer=", "model_clean=")


class FrozenSelectionError(RuntimeError):
    pass


# ================================================================ families (D27)
def families(mcfg: dict[str, Any], secondary: bool = False) -> dict[str, dict[str, Any]]:
    """Family key -> spec (label, members, ...). secondary=True adds the Model A families."""
    ex = mcfg["explain"]
    out = {k: dict(v) for k, v in ex["families"].items()}
    if secondary:
        out.update({k: dict(v) for k, v in ex["secondary_families"].items()})
    return out


def column_family(mcfg: dict[str, Any], secondary: bool = False) -> dict[str, str]:
    out = {}
    for fam, spec in families(mcfg, secondary).items():
        for col in spec["members"]:
            if col in out:
                raise ValueError(f"{col} is in two families: {out[col]} and {fam}")
            out[col] = fam
    return out


def check_families(mcfg: dict[str, Any]) -> None:
    """Families partition Model B (and Model A with the secondary families) exactly,
    contain no forbidden column, and every column has a plain-English label."""
    labels = mcfg["explain"]["labels"]
    for fs, secondary in (("model_b", False), ("model_a", True)):
        cols = feature_set(mcfg, fs)
        mapping = column_family(mcfg, secondary)
        if set(mapping) != set(cols):
            raise ValueError(f"families do not partition {fs}: missing "
                             f"{sorted(set(cols) - set(mapping))}, extra "
                             f"{sorted(set(mapping) - set(cols))}")
        check_no_leakage(list(mapping), mcfg)
        unlabeled = [c for c in cols if c not in labels]
        if unlabeled:
            raise ValueError(f"no plain-English label for {unlabeled}")


# ======================================================= frozen selection guards
def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


@contextmanager
def frozen_files(paths: list[Path]):
    """Fail if any of these files changes inside the block (selection, test records)."""
    before = {p: _sha(p) for p in paths}
    yield
    changed = [str(p) for p in paths if _sha(p) != before[p]]
    if changed:
        raise FrozenSelectionError(f"explain modified frozen files: {changed}")


def check_frozen_config(sel: dict[str, Any], current: dict[str, Any]) -> None:
    """Everything in config/modeling.yaml except `explain:` must equal the config the
    selection was made with (read from git at the selection's commit)."""
    try:
        old_text = subprocess.run(
            ["git", "show", f"{sel['git_commit']}:config/modeling.yaml"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise FrozenSelectionError(f"cannot read the selection's config: {e.stderr}") from e
    if hashlib.sha256(old_text.encode()).hexdigest() != sel["modeling_config_sha256"]:
        raise FrozenSelectionError("config at the selection commit does not match its hash")
    old = yaml.safe_load(old_text)
    now = {k: v for k, v in current.items() if k != "explain"}
    if old != now:
        diff = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
        raise FrozenSelectionError(f"config/modeling.yaml changed outside `explain:`: {diff}")


# ============================================================ logit threshold
def final_score(logit, calibrator, beta: float) -> np.ndarray:
    """Final score from the raw logit: isotonic(prior(σ(logit)))."""
    ps = 1.0 / (1.0 + np.exp(-np.asarray(logit, dtype=np.float64)))
    return calibrator(prior_correct(ps, beta))


def logit_threshold(calibrator, beta: float, tau: float) -> tuple[float, dict[str, Any]]:
    """t* = the smallest raw logit whose final score is >= tau.

    sklearn's isotonic map is non-decreasing and piecewise linear between its knots
    (constant outside them), so the smallest p_prior reaching tau is either a knot or
    a linear interpolation inside one segment. The prior correction and σ are strictly
    increasing and are inverted in closed form."""
    info: dict[str, Any] = {"tau": tau, "beta": beta, "method": calibrator.method}
    iso = getattr(calibrator, "isotonic", None)
    if iso is not None:
        X, Y = np.asarray(iso.X_thresholds_), np.asarray(iso.y_thresholds_)
        if Y[-1] < tau:
            raise ValueError("tau is above the isotonic maximum: no logit reaches it")
        i = int(np.argmax(Y >= tau))
        if i == 0 or Y[i] == tau or Y[i] == Y[i - 1]:
            p_star = float(X[i])
            how = "knot"
        else:
            p_star = float(X[i - 1] + (tau - Y[i - 1]) * (X[i] - X[i - 1]) / (Y[i] - Y[i - 1]))
            how = "interpolated"
        info.update(isotonic_knot=i, isotonic_knots=len(X), how=how,
                    knot_x=[float(X[max(i - 1, 0)]), float(X[i])],
                    knot_y=[float(Y[max(i - 1, 0)]), float(Y[i])])
    else:
        p_star = tau
    if p_star >= 1.0:
        raise ValueError("tau is only reached at probability 1: no finite logit reaches it")
    ps = p_star / (beta + p_star - p_star * beta)        # inverse prior correction
    t_star = float(np.log(ps / (1.0 - ps)))
    info.update(p_prior_star=p_star, p_sampled_star=float(ps), t_star=t_star)
    return t_star, info


# ===================================================== linear decomposition (D28)
@dataclass
class LinearExplainer:
    """Exact logit decomposition of the frozen LogRegModel, grouped by family."""

    names: list[str]              # transformed columns (after preprocessing)
    source: list[str]             # the Model B column each transformed column comes from
    family_of: list[str]          # family key of each transformed column
    family_keys: list[str]
    w: np.ndarray
    b: float
    z_ref: np.ndarray | None = None

    @classmethod
    def from_model(cls, model, mcfg: dict[str, Any]) -> LinearExplainer:
        pre, clf = model.pipe.named_steps["pre"], model.pipe.named_steps["clf"]
        counts, plain = list(pre.transformers_[0][2]), list(pre.transformers_[1][2])
        cat = pre.named_transformers_["cat"]
        names = counts + plain
        source = counts + plain
        for col, cats in zip(["manufacturer", "model_clean"], cat.categories_, strict=True):
            names += [f"{col}={c}" for c in cats]
            source += [col] * len(cats)
        fam = column_family(mcfg)
        family_of = [fam[s] for s in source]
        keys = list(families(mcfg))
        w = np.asarray(clf.coef_[0], dtype=np.float64)
        if len(w) != len(names):
            raise ValueError(f"{len(w)} coefficients but {len(names)} transformed columns")
        return cls(names, source, family_of, keys, w, float(clf.intercept_[0]))

    @property
    def membership(self) -> np.ndarray:
        """(n_columns, n_families) 0/1 matrix."""
        m = np.zeros((len(self.names), len(self.family_keys)))
        for j, f in enumerate(self.family_of):
            m[j, self.family_keys.index(f)] = 1.0
        return m

    @staticmethod
    def transform(model, X: pd.DataFrame) -> np.ndarray:
        """Model B feature matrix -> the transformed matrix the classifier sees."""
        return np.asarray(model.pipe.named_steps["pre"].transform(model._prep(X)),
                          dtype=np.float64)

    def logit(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.w + self.b

    @property
    def logit_ref(self) -> float:
        return float(self.z_ref @ self.w + self.b)

    def column_contributions(self, Z: np.ndarray) -> np.ndarray:
        return (Z - self.z_ref) * self.w

    def contributions(self, Z: np.ndarray) -> np.ndarray:
        """(n_rows, n_families): logit = logit_ref + row sum, exactly."""
        return self.column_contributions(Z) @ self.membership

    def family_columns(self, family: str) -> np.ndarray:
        return np.array([f == family for f in self.family_of])


# =========================================================== counterfactuals (D32)
def counterfactual_fraction(logit: float, t_star: float, contribution: float,
                            eps: float = 1e-9) -> float | None:
    """Smallest fraction λ of a family's distance to the healthy reference that must be
    removed so the logit falls just below t*: logit − λ·c < t*. Moving the family's
    transformed columns z_F → z_F − λ(z_F − z_ref,F) lowers the logit by exactly λ·c.
    None if this family alone cannot bring the drive below t*."""
    margin = logit - t_star
    if margin < 0:
        return 0.0
    if contribution <= margin:
        return None
    return min((margin + eps) / contribution, 1.0)


def headline_value(model, column: str, z_value: float) -> float:
    """Invert the preprocessing of one numeric column: transformed z -> raw units
    (standardization, then the signed log1p for count columns)."""
    pre = model.pipe.named_steps["pre"]
    for idx, name in ((0, "counts"), (1, "plain")):
        cols = list(pre.transformers_[idx][2])
        if column in cols:
            k = cols.index(column)
            sc = pre.named_transformers_[name].named_steps["scale"]
            v = z_value * sc.scale_[k] + sc.mean_[k]
            if name == "counts" and model.spec.get("signed_log1p"):
                v = np.sign(v) * np.expm1(np.abs(v))
            return float(v)
    raise KeyError(f"{column} is not a numeric model input")


# ================================================================= io helpers
def write_json(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default))
    return path


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ===================================================== plain-English cards (D32)
def _num(x) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def family_text(fam: str, spec: dict[str, Any], row: dict[str, Any],
                ref: dict[str, Any], afr: float | None, seen_model: bool) -> str:
    """One plain-English line describing a family's value for this drive."""
    name = spec["label"].split(" (")[0]
    if spec.get("kind") == "smart":
        a = spec["headline"].removesuffix("_raw")
        raw, d7 = _num(row.get(f"{a}_raw")), _num(row.get(f"{a}_delta_7d"))
        if raw is None or row.get(f"is_missing_{a}"):
            return f"{name} not reported by this drive"
        healthy = ref["raw_median"].get(f"{a}_raw") or 0.0
        if d7 and d7 > 0:
            return f"{name} rose from {raw - d7:,.0f} to {raw:,.0f} in 7 days"
        if raw > 0:
            return f"{name} {raw:,.0f} (healthy drives: {healthy:,.0f})"
        return f"{name} 0"
    if fam == "any_critical":
        n = int(_num(row.get("n_critical_gt0")) or 0)
        return f"{n} of 5 critical SMART counters above 0"
    if fam == "age":
        age = _num(row.get("age_years"))
        if age is None:
            return "Age not reported"
        typical = ref["raw_median"].get("age_years") or 0.0
        rel = "older" if age > typical else "younger"
        return f"Age {age:.1f} years ({rel} than the typical {typical:.1f})"
    if fam == "drive_model":
        model = row.get("model_clean")
        if not seen_model:
            return f"Drive model {model} (not seen in training: fleet rate used)"
        return f"Drive model {model} (train failure rate {afr * 100:.1f}%/yr)"
    if fam == "capacity":
        cap = _num(row.get("capacity_tb"))
        return "Capacity unknown" if cap is None else f"Capacity {cap:.0f} TB"
    return spec["label"]


def counterfactual_text(best: str | None, cf: dict[str, Any] | None,
                        spec: dict[str, Any] | None) -> str:
    """The card's "would not have been flagged if ..." sentence (D32)."""
    if best is None:
        return ("No single SMART signal explains this flag on its own: it comes from "
                "several families together.")
    v = int(np.floor(max(cf["value"], 0.0)))
    if spec.get("kind") == "smart_summary":
        return (f"Would not have been flagged if no more than {v} critical SMART counter"
                f"{'' if v == 1 else 's'} had been above 0.")
    name = spec["label"].split(" (")[0].lower()
    return f"Would not have been flagged if {name} had stayed ≤ {v:,}."


def _days(d) -> str:
    return f"{d} day" if d == 1 else f"{d} days"


OUTCOME_TEXT = {
    "tp": "failed {d} later (TP)",
    "early": "failed {d} later: flagged early (replaced too soon)",
    "too_late": "failed {d} later: flagged too late (FN)",
    "fp": "did not fail in the data (FP)",
    "neutral": "failed {d} later, after the window (neutral)",
    "fn": "failed {d} later, not flagged (FN)",
}


def render_card(card: dict[str, Any]) -> str:
    """The explanation card: report text now, dashboard text later (one renderer).

    card: serial, model, age_years, date, kind ('alert' | 'missed'), score, tau,
    outcome, days_to_failure, lines [(text, log_odds)], counterfactual, not_available,
    margin (log-odds above/below the alert line)."""
    age = "age unknown" if card.get("age_years") is None else f"{card['age_years']:.1f} years"
    verb = "flagged" if card["kind"] == "alert" else "last checked"
    out = [f"Drive {card['serial']} · {card['model']} · {age} · {verb} {card['date']}"]
    d = card.get("days_to_failure")
    outcome = OUTCOME_TEXT[card["outcome"]].format(d=_days(d) if d is not None else "")
    out.append(f"Risk score {card['score']:.2f} (alert threshold {card['tau']:.2f}) · "
               f"outcome: {outcome}")
    if card["kind"] == "missed":
        out.append(f"Stayed {-card['margin']:.1f} log-odds below the alert line.")
    else:
        out.append(f"{card['margin']:.1f} log-odds above the alert line.")
    out.append("Why, compared with a typical healthy drive:")
    width = max([len(t) for t, _ in card["lines"]] + [40])
    for i, (text, value) in enumerate(card["lines"]):
        sign = "+" if value >= 0 else "−"
        num = f"{'+' if value >= 0 else '−'}{abs(value):.1f}"
        unit = " log-odds" if i == 0 else ""
        out.append(f"  {sign} {text.ljust(width)}  {num.rjust(5)}{unit}")
    if card.get("counterfactual"):
        out.append(card["counterfactual"])
    if card.get("not_available"):
        out.append("Not available for this drive: " + ", ".join(card["not_available"]) + ".")
    return "\n".join(out)
