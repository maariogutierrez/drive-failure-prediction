"""Drive-level daily replay: business cost of an alert policy (D14, D15, D16, D23).

For a window W, each drive's eligible rows are walked in date order. The alert is
the first day with score >= tau; the drive is then replaced and leaves the fleet
(at most one alert per drive). Outcomes, with f = first failure date, a = alert
date, L = min lead days, H = horizon (30):

    TP        alert, f in W,        L <= f - a <= H          cost = price
    early     alert, f - a > H (failure prevented, replacement premature)   = price
    too late  alert, f in W,        f - a < L   (counted as FN)             = price + unplanned
    FP        alert, drive never fails                                     = price
    FN        f in W, no alert at least L days before                       = price + unplanned
    neutral   alert, f after W, f - a <= H (D23: cost and benefit outside W) = 0
    TN        everything else                                              = 0

Never alerting costs exactly (price + unplanned) x failures in W = run to failure.

Only a few numbers per drive are needed: the alert day for a given tau is the
first "record" (a day whose score beats every earlier score of that drive) with
value >= tau. Records are computed once per model and window; every tau, cost
and bootstrap is then cheap.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

NO_FAIL = np.iinfo(np.int64).max // 4
NO_ALERT = -1
EPOCH = dt.date(1970, 1, 1)

TN, TP, EARLY, FP, FN, TOO_LATE, NEUTRAL = range(7)
OUTCOME_NAMES = ["tn", "tp", "early", "fp", "fn", "too_late", "neutral"]


def day_number(values) -> np.ndarray:
    """Dates (python, numpy or pandas) -> int64 days since 1970-01-01."""
    return pd.to_datetime(pd.Series(values)).to_numpy("datetime64[D]").astype(np.int64)


@dataclass(frozen=True)
class Costs:
    price: float
    unplanned: float

    @classmethod
    def from_table(cls, cost_table: dict[str, Any]) -> Costs:
        return cls(float(cost_table["drive_price_usd"]),
                   float(cost_table["unplanned_failure_cost_usd"]))

    @property
    def failure(self) -> float:
        return self.price + self.unplanned

    @property
    def bayes_tau(self) -> float:
        """Single-decision Bayes threshold: alert when p * unplanned > price,
        i.e. p >= price / (price + unplanned)."""
        return self.price / (self.price + self.unplanned)


@dataclass
class Window:
    """The model-independent facts of an evaluation window."""

    start: int
    end: int
    serials: np.ndarray       # sorted, unique
    fail_day: np.ndarray      # first failure day of each drive, NO_FAIL if none

    @classmethod
    def from_frame(cls, df: pd.DataFrame, start: dt.date, end: dt.date) -> Window:
        df = df.sort_values("serial_number").reset_index(drop=True)
        fail = df["first_failure_date"]
        fail_day = np.full(len(df), NO_FAIL, dtype=np.int64)
        has = fail.notna().to_numpy()
        if has.any():
            fail_day[has] = day_number(fail[has])
        return cls(int(day_number([start])[0]), int(day_number([end])[0]),
                   df["serial_number"].to_numpy(dtype=object), fail_day)

    @property
    def n_drives(self) -> int:
        return len(self.serials)

    @property
    def n_days(self) -> int:
        return self.end - self.start + 1

    @property
    def fails_in_window(self) -> np.ndarray:
        return (self.fail_day >= self.start) & (self.fail_day <= self.end)

    def drive_index(self, serials) -> np.ndarray:
        s = np.asarray(serials, dtype=object)
        idx = np.searchsorted(self.serials, s)
        idx = np.clip(idx, 0, self.n_drives - 1)
        if not (self.serials[idx] == s).all():
            raise ValueError("scored rows contain drives outside the window universe")
        return idx.astype(np.int64)


@dataclass
class Records:
    """Running-max records of one model's scores: per drive, the days whose score
    beats every earlier score. Sorted by drive, then day (values strictly increase)."""

    drive: np.ndarray
    day: np.ndarray
    value: np.ndarray

    @classmethod
    def from_frame(cls, df: pd.DataFrame, window: Window) -> Records:
        """df: serial_number, date, score - already records (sql/model/34) or all rows."""
        drive = window.drive_index(df["serial_number"])
        day = day_number(df["date"])
        value = df["score"].to_numpy(dtype=np.float64)
        order = np.lexsort((day, drive))
        drive, day, value = drive[order], day[order], value[order]
        # keep strict running-max records per drive (idempotent on records)
        keep = np.ones(len(drive), dtype=bool)
        if len(drive):
            new_drive = np.r_[True, drive[1:] != drive[:-1]]
            run = value.copy()
            starts = np.flatnonzero(new_drive)
            for a, b in zip(starts, np.r_[starts[1:], len(drive)], strict=True):
                run[a:b] = np.maximum.accumulate(value[a:b])
            prev = np.r_[-np.inf, run[:-1]]
            prev[new_drive] = -np.inf
            keep = value > prev
        return cls(drive[keep], day[keep], value[keep])

    def map_values(self, fn) -> Records:
        """Apply a non-decreasing calibration map; the first day with fn(score) >= tau
        is still the first record with fn(value) >= tau."""
        return Records(self.drive, self.day, np.asarray(fn(self.value), dtype=np.float64))

    def drive_max(self, n_drives: int) -> np.ndarray:
        out = np.full(n_drives, -np.inf)
        np.maximum.at(out, self.drive, self.value)
        return out


def first_alert(records: Records, n_drives: int, tau: float) -> np.ndarray:
    alert = np.full(n_drives, NO_ALERT, dtype=np.int64)
    hit = np.flatnonzero(records.value >= tau)
    if len(hit):
        drives, first = np.unique(records.drive[hit], return_index=True)
        alert[drives] = records.day[hit[first]]
    return alert


def outcomes(window: Window, alert_day: np.ndarray, costs: Costs, lead_days: int,
             horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per drive: outcome code, policy cost, run-to-failure cost."""
    f = window.fail_day
    in_w = window.fails_in_window
    fails = f != NO_FAIL
    alert = alert_day != NO_ALERT
    lead = np.where(alert & fails, f - alert_day, 0)

    code = np.full(window.n_drives, TN, dtype=np.int8)
    code[~alert & in_w] = FN
    code[alert & ~fails] = FP
    af = alert & fails
    code[af & (lead > horizon)] = EARLY
    window_ok = af & (lead <= horizon)
    code[window_ok & in_w & (lead >= lead_days)] = TP
    code[window_ok & in_w & (lead < lead_days)] = TOO_LATE
    code[window_ok & ~in_w] = NEUTRAL     # D23: failure after W, outcome outside W

    cost = np.zeros(window.n_drives)
    cost[np.isin(code, (TP, EARLY, FP))] = costs.price
    cost[np.isin(code, (FN, TOO_LATE))] = costs.failure
    baseline = np.where(in_w, costs.failure, 0.0)
    return code, cost, baseline


def summarize(window: Window, code: np.ndarray, cost: np.ndarray,
              baseline: np.ndarray) -> dict[str, Any]:
    counts = {name: int((code == i).sum()) for i, name in enumerate(OUTCOME_NAMES)}
    failures = int(window.fails_in_window.sum())
    alerts = counts["tp"] + counts["early"] + counts["fp"] + counts["too_late"] + counts["neutral"]
    charged = counts["tp"] + counts["early"] + counts["fp"]
    early_in_w = int(((code == EARLY) & window.fails_in_window).sum())
    total, base = float(cost.sum()), float(baseline.sum())
    return {
        **counts,
        "early_failing_in_window": early_in_w,
        "alerts": alerts,
        "failures_in_window": failures,
        "cost": total,
        "baseline_cost": base,
        "savings": base - total,
        "savings_pct": (base - total) / base if base else 0.0,
        "precision": counts["tp"] / charged if charged else 0.0,
        "recall": counts["tp"] / failures if failures else 0.0,
        "prevented_rate": (counts["tp"] + early_in_w) / failures if failures else 0.0,
        "alerts_per_day": alerts / window.n_days,
    }


def replay(window: Window, records: Records | None, tau: float, costs: Costs,
           lead_days: int, horizon: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray,
                                                  np.ndarray]:
    """Replay one policy. records=None means never alert (run to failure)."""
    alert = (np.full(window.n_drives, NO_ALERT, dtype=np.int64) if records is None
             else first_alert(records, window.n_drives, tau))
    code, cost, baseline = outcomes(window, alert, costs, lead_days, horizon)
    summary = summarize(window, code, cost, baseline)
    summary["tau"] = tau
    return summary, code, cost, baseline


def tau_grid(records: Records, window: Window, n_quantiles: int, extra=()) -> np.ndarray:
    """Coarse grid: quantiles of per-drive max scores, dense toward the top."""
    dmax = records.drive_max(window.n_drives)
    dmax = dmax[np.isfinite(dmax)]
    q = np.unique(np.r_[np.linspace(0, 1, n_quantiles // 2),
                        1 - np.geomspace(0.5, 1e-5, n_quantiles - n_quantiles // 2)])
    grid = np.quantile(dmax, q) if len(dmax) else np.array([])
    return np.unique(np.r_[grid, list(extra), 1.0 + 1e-9])


def threshold_search(window: Window, records: Records, costs: Costs, lead_days: int,
                     horizon: int, n_quantiles: int,
                     fine_points: int) -> tuple[float, pd.DataFrame]:
    """tau minimizing replay cost: coarse quantile grid, then a fine grid around the best."""
    def evaluate(taus) -> list[dict[str, Any]]:
        return [replay(window, records, float(t), costs, lead_days, horizon)[0] for t in taus]

    coarse = tau_grid(records, window, n_quantiles, extra=(costs.bayes_tau,))
    rows = evaluate(coarse)
    i = int(np.argmin([r["cost"] for r in rows]))
    lo, hi = coarse[max(i - 1, 0)], coarse[min(i + 1, len(coarse) - 1)]
    rows += evaluate(np.linspace(lo, hi, fine_points))
    table = (pd.DataFrame(rows).drop_duplicates("tau").sort_values("tau")
             .reset_index(drop=True))
    # ties: the highest tau (fewest alerts) at the minimum cost
    best = table.loc[table["cost"] == table["cost"].min(), "tau"].max()
    return float(best), table


def bootstrap(costs_by_policy: dict[str, np.ndarray], baseline: np.ndarray, resamples: int,
              seed: int, ci: float = 0.95, chunk: int = 50,
              diffs: list[tuple[str, str]] | None = None) -> dict[str, dict[str, Any]]:
    """Percentile CIs by resampling DRIVES with replacement. All policies use the same
    resamples (paired), so their CIs are directly comparable. diffs=[(a, b)] also gives
    the CI of cost(a) - cost(b) on the same resamples (key "a - b")."""
    n = len(baseline)
    rng = np.random.default_rng(seed)
    sums = {k: [] for k in costs_by_policy}
    base_sums = []
    done = 0
    while done < resamples:
        m = min(chunk, resamples - done)
        idx = rng.integers(0, n, size=(m, n))
        base_sums.append(baseline[idx].sum(axis=1))
        for k, c in costs_by_policy.items():
            sums[k].append(c[idx].sum(axis=1))
        done += m
    base = np.concatenate(base_sums)
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    out = {}
    for k, parts in sums.items():
        c = np.concatenate(parts)
        savings = base - c
        pct = np.divide(savings, base, out=np.zeros_like(savings), where=base > 0)
        out[k] = {
            "cost_ci": [float(np.quantile(c, lo_q)), float(np.quantile(c, hi_q))],
            "savings_ci": [float(np.quantile(savings, lo_q)), float(np.quantile(savings, hi_q))],
            "savings_pct_ci": [float(np.quantile(pct, lo_q)), float(np.quantile(pct, hi_q))],
        }
    for a, b in diffs or []:
        delta = np.concatenate(sums[a]) - np.concatenate(sums[b])
        out[f"{a} - {b}"] = {
            "cost_diff_ci": [float(np.quantile(delta, lo_q)), float(np.quantile(delta, hi_q))],
            "p_a_cheaper": float(np.mean(delta < 0))}
    return out
