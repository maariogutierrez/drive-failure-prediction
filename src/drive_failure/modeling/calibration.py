"""Probability correction for undersampled training (D13) and optional isotonic (D24)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression


def prior_correct(ps, beta: float) -> np.ndarray:
    """Dal Pozzolo et al. (2015): p = beta * ps / (beta * ps - ps + 1).

    ps is the probability from a model trained with negatives kept at rate beta.
    beta = 1 (no undersampling) is the identity; the map is monotone increasing."""
    ps = np.asarray(ps, dtype=np.float64)
    if not 0 < beta <= 1:
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    return beta * ps / (beta * ps - ps + 1.0)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


@dataclass
class Calibrator:
    """Maps a prior-corrected score to the final score (identity or isotonic)."""

    method: str = "prior"                 # "prior" | "prior+isotonic" | "none"
    isotonic: IsotonicRegression | None = None

    def __call__(self, p_prior) -> np.ndarray:
        p = np.asarray(p_prior, dtype=np.float64)
        return self.isotonic.predict(p) if self.isotonic is not None else p


def _fit_iso(p: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)


def choose_calibration(p_prior: np.ndarray, y: np.ndarray, fold: np.ndarray,
                       n_folds: int) -> tuple[Calibrator, dict[str, Any]]:
    """Isotonic on val only if it lowers val Brier OUT OF FOLD (folds by drive, D24).
    An in-sample comparison would always favour isotonic."""
    cross = np.empty_like(p_prior, dtype=np.float64)
    for f in range(n_folds):
        test = fold == f
        cross[test] = _fit_iso(p_prior[~test], y[~test]).predict(p_prior[test])
    b_prior, b_iso = brier(p_prior, y), brier(cross, y)
    use = b_iso < b_prior
    cal = Calibrator("prior+isotonic", _fit_iso(p_prior, y)) if use else Calibrator("prior")
    return cal, {"method": cal.method, "brier_prior": b_prior,
                 "brier_isotonic_crossfit": b_iso, "isotonic_used": bool(use)}


def reliability(p: np.ndarray, y: np.ndarray, bins: int) -> list[dict[str, float]]:
    """Reliability curve on log-spaced bins (scores are tiny: base rate ~0.1%)."""
    p = np.asarray(p, dtype=np.float64)
    lo = max(float(np.quantile(p, 0.001)), 1e-7)
    edges = np.r_[0.0, np.geomspace(lo, max(float(p.max()), lo * 10), bins)]
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum():
            out.append({"mean_pred": float(p[m].mean()), "observed": float(y[m].mean()),
                        "n": int(m.sum())})
    return out
