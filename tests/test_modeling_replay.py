"""Drive-level daily replay, cost, threshold search and bootstrap (D14-D16, D23)."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from drive_failure.modeling.replay import (
    Costs,
    Records,
    Window,
    bootstrap,
    replay,
    threshold_search,
)

W0 = dt.date(2024, 10, 1)          # window: day 0 .. day 59
W1 = W0 + dt.timedelta(days=59)
COSTS = Costs(300.0, 1500.0)


def day(i):
    return W0 + dt.timedelta(days=i)


def case():
    """One drive per outcome. alert_on = day index with score 0.9 (else 0.1)."""
    drives = {
        #  serial     fail day   alert day   expected (L = 3)
        "TP": (30, 20),          # lead 10           -> TP
        "EARLY": (55, 10),       # lead 45 > 30      -> early (prevented, premature)
        "LATE": (40, 39),        # lead 1 < L = 3    -> too late = FN
        "FP": (None, 5),         # never fails       -> FP
        "FN": (50, None),        # fails, no alert   -> FN
        "TN": (None, None),      # nothing           -> TN
        "AFTER": (70, 50),       # fails after W, lead 20 -> neutral, $0 (D23)
    }
    rows, facts = [], []
    for serial, (fail, alert) in drives.items():
        last = 59 if fail is None else min(fail - 1, 59)
        for i in range(last + 1):
            score = 0.9 if i == alert else 0.1
            if serial == "TP" and i == 25:
                score = 0.95                       # a later, higher score: still one alert
            rows.append((serial, day(i), score))
        facts.append((serial, None if fail is None else day(fail)))
    facts.append(("NOROWS", day(0)))              # fails on W's first day, no eligible row
    scores = pd.DataFrame(rows, columns=["serial_number", "date", "score"])
    window = Window.from_frame(pd.DataFrame(facts, columns=["serial_number",
                                                            "first_failure_date"]), W0, W1)
    return window, Records.from_frame(scores, window)


def by_serial(window, code):
    from drive_failure.modeling.replay import OUTCOME_NAMES
    return {s: OUTCOME_NAMES[c] for s, c in zip(window.serials, code, strict=True)}


def test_hand_built_case_exact_counts_and_cost():
    window, rec = case()
    s, code, cost, base = replay(window, rec, 0.5, COSTS, lead_days=3, horizon=30)
    assert by_serial(window, code) == {"TP": "tp", "EARLY": "early", "LATE": "too_late",
                                       "FP": "fp", "FN": "fn", "TN": "tn", "AFTER": "neutral",
                                       "NOROWS": "fn"}
    assert (s["tp"], s["early"], s["too_late"], s["fp"], s["fn"], s["tn"], s["neutral"]) == \
        (1, 1, 1, 1, 2, 1, 1)
    # TP + early + FP at $300; too late + 2 FN at $1,800; neutral $0
    assert s["cost"] == 3 * 300 + 3 * 1800
    # failures in W: TP, EARLY, LATE, FN, NOROWS
    assert s["failures_in_window"] == 5 and s["baseline_cost"] == 5 * 1800
    assert s["precision"] == pytest.approx(1 / 3) and s["recall"] == pytest.approx(1 / 5)
    assert s["prevented_rate"] == pytest.approx(2 / 5)          # TP + early within W


def test_too_late_needs_lead_above_min_lead_days():
    window, rec = case()
    s, code, *_ = replay(window, rec, 0.5, COSTS, lead_days=1, horizon=30)
    assert by_serial(window, code)["LATE"] == "tp" and s["too_late"] == 0


def test_never_alert_reproduces_run_to_failure():
    window, rec = case()
    for records in (None, rec):
        s, code, cost, base = replay(window, records, 1.01, COSTS, lead_days=1, horizon=30)
        assert s["cost"] == s["baseline_cost"] == 5 * 1800
        assert s["alerts"] == 0 and s["fn"] == 5


def test_rule_baseline_matches_hand_count():
    # rule: alert on the first day any_critical_gt0 is true (score 1/0, tau 0.5)
    facts = pd.DataFrame({"serial_number": ["A", "B", "C", "D"],
                          "first_failure_date": [day(20), None, day(45), None]})
    window = Window.from_frame(facts, W0, W1)
    rows = []
    flag_from = {"A": 15, "B": 3, "C": None, "D": None}
    for s, start in flag_from.items():
        for i in range(60):
            if s in ("A", "C") and i >= window.fail_day[window.drive_index([s])[0]] - window.start:
                break
            rows.append((s, day(i), float(start is not None and i >= start)))
    rec = Records.from_frame(pd.DataFrame(rows, columns=["serial_number", "date", "score"]),
                             window)
    s, code, *_ = replay(window, rec, 0.5, COSTS, lead_days=1, horizon=30)
    # A: alert day 15, fails day 20 -> TP; B: FP; C: FN; D: TN
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 1, 1)
    assert s["cost"] == 300 + 300 + 1800


def test_records_are_running_max_records():
    window, rec = case()
    tp = window.drive_index(["TP"])[0]
    m = rec.drive == tp
    assert list(rec.value[m]) == [0.1, 0.9, 0.95]       # day 0, day 20, day 25
    again = Records.from_frame(pd.DataFrame({
        "serial_number": window.serials[rec.drive], "date": pd.to_datetime(rec.day, unit="D"),
        "score": rec.value}), window)
    np.testing.assert_array_equal(again.value, rec.value)  # idempotent on records


def test_threshold_search_finds_cost_minimum():
    window, rec = case()
    tau, table = threshold_search(window, rec, COSTS, 1, 30, n_quantiles=20, fine_points=10)
    assert table["cost"].min() == replay(window, rec, tau, COSTS, 1, 30)[0]["cost"]
    assert table["tau"].max() > 1                        # never-alert is always on the grid


def test_bootstrap_is_reproducible_with_seed():
    rng = np.random.default_rng(0)
    base = np.where(rng.random(2000) < 0.05, 1800.0, 0.0)
    cost = np.where(rng.random(2000) < 0.1, 300.0, 0.0) + base * 0.5
    a = bootstrap({"m": cost}, base, resamples=200, seed=42)
    b = bootstrap({"m": cost}, base, resamples=200, seed=42)
    c = bootstrap({"m": cost}, base, resamples=200, seed=7)
    assert a == b and a != c
    lo, hi = a["m"]["cost_ci"]
    assert lo <= cost.sum() <= hi
