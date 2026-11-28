"""Explainability (D27-D33): families, exact decomposition, t*, counterfactuals, guards."""

import copy

import duckdb
import numpy as np
import pytest
from conftest import make_gold_frame
from sklearn.isotonic import IsotonicRegression

from drive_failure.config import load_modeling_config
from drive_failure.modeling import explain as ex
from drive_failure.modeling.calibration import Calibrator
from drive_failure.modeling.data import afr_stats_query, create_training_sample
from drive_failure.modeling.features import LeakageError, TrainEncoders, feature_set
from drive_failure.modeling.models import grid_points, make_candidate

MCFG = load_modeling_config()


# ------------------------------------------------------------------- families
def test_families_partition_feature_sets_and_have_labels():
    ex.check_families(MCFG)
    mapping = ex.column_family(MCFG)
    assert set(mapping) == set(feature_set(MCFG, "model_b"))
    assert mapping["smart_197_delta_7d"] == "smart_197"
    assert mapping["is_missing_smart_187"] == "smart_187"
    assert mapping["model_train_afr"] == "drive_model"
    assert set(ex.column_family(MCFG, secondary=True)) == set(feature_set(MCFG, "model_a"))


def test_families_reject_overlap_gaps_and_forbidden_columns():
    bad = copy.deepcopy(MCFG)
    bad["explain"]["families"]["age"]["members"].append("smart_5_raw")       # overlap
    with pytest.raises(ValueError, match="two families"):
        ex.check_families(bad)
    bad = copy.deepcopy(MCFG)
    bad["explain"]["families"]["capacity"]["members"].remove("capacity_tb")  # gap
    with pytest.raises(ValueError, match="partition"):
        ex.check_families(bad)
    bad = copy.deepcopy(MCFG)
    bad["explain"]["families"]["capacity"]["members"].append("days_to_failure")
    with pytest.raises((LeakageError, ValueError)):
        ex.check_families(bad)
    bad = copy.deepcopy(MCFG)
    del bad["explain"]["labels"]["smart_5_raw"]
    with pytest.raises(ValueError, match="label"):
        ex.check_families(bad)


# --------------------------------------------------- exact decomposition (D28)
@pytest.fixture(scope="module")
def fitted():
    df = make_gold_frame(n_drives=200, n_days=120, seed=11)
    con = duckdb.connect()
    con.register("gold_df", df)
    create_training_sample(con, "gold_df", {**MCFG, "sample": {**MCFG["sample"], "beta": 0.3}})
    sample = con.execute("SELECT * FROM training_sample").df()
    enc = TrainEncoders.fit(afr_stats_query(con, "gold_df", MCFG), sample, MCFG)
    cols = feature_set(MCFG, "model_b")
    model = make_candidate("logreg_b", grid_points(MCFG["candidates"]["logreg_b"])[0], MCFG,
                           cols, enc)
    X = enc.transform(sample, cols, MCFG, oof=True)
    model.fit(X, sample["label_fail_30d"].to_numpy())
    expl = ex.LinearExplainer.from_model(model, MCFG)
    Z = expl.transform(model, X)
    expl.z_ref = Z[sample["label_status"].to_numpy() == "negative"].mean(axis=0)
    return model, expl, Z, X


def test_lr_decomposition_is_exact(fitted):
    model, expl, Z, X = fitted
    C = expl.contributions(Z)
    decision = model.pipe.decision_function(model._prep(X))
    np.testing.assert_allclose(expl.logit_ref + C.sum(axis=1), decision, atol=1e-6)
    # family sums equal the column sums
    np.testing.assert_allclose(C.sum(axis=1), expl.column_contributions(Z).sum(axis=1),
                               atol=1e-9)
    assert C.shape[1] == len(ex.families(MCFG))


# ------------------------------------------------------------ t* inversion
def _cal(xs, ys):
    iso = IsotonicRegression(out_of_bounds="clip").fit(xs, ys)
    return Calibrator("prior+isotonic", iso)


@pytest.mark.parametrize("tau", [0.05, 0.2, 0.2000001, 0.5, 0.75, 0.89])
def test_t_star_inversion_on_dense_grid(tau):
    # steps (plateaus) and interpolated segments, as sklearn's isotonic map has
    cal = _cal([0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0], [0.0, 0.05, 0.2, 0.2, 0.5, 0.75, 0.9])
    beta = 0.02
    t_star, info = ex.logit_threshold(cal, beta, tau)
    grid = np.linspace(t_star - 3, t_star + 3, 300_001)
    f = ex.final_score(grid, cal, beta)
    assert np.array_equal(f >= tau - 1e-12, grid >= t_star - 1e-9)
    assert ex.final_score([t_star], cal, beta)[0] >= tau - 1e-12


def test_t_star_handles_knot_edges_and_prior_only():
    cal = _cal([0.0, 0.5, 1.0], [0.1, 0.4, 0.4])
    t_star, info = ex.logit_threshold(cal, 0.5, 0.4)          # tau on a plateau start
    assert info["how"] == "knot" and ex.final_score([t_star], cal, 0.5)[0] >= 0.4
    assert ex.final_score([t_star - 1e-6], cal, 0.5)[0] < 0.4
    with pytest.raises(ValueError):
        ex.logit_threshold(cal, 0.5, 0.95)                     # unreachable tau
    with pytest.raises(ValueError, match="probability 1"):
        ex.logit_threshold(_cal([0.0, 1.0], [0.0, 0.9]), 0.5, 0.9)   # only at p = 1
    t_prior, _ = ex.logit_threshold(Calibrator("prior"), 0.02, 0.3)
    assert ex.final_score([t_prior], Calibrator("prior"), 0.02)[0] == pytest.approx(0.3)


# ---------------------------------------------------------- counterfactual
def test_counterfactual_is_exact_and_minimal(fitted):
    _, expl, Z, _ = fitted
    logit = expl.logit(Z)
    C = expl.contributions(Z)
    t_star = float(np.quantile(logit, 0.9))
    row = int(np.argmax(logit))
    for k, fam in enumerate(expl.family_keys):
        lam = ex.counterfactual_fraction(logit[row], t_star, C[row, k])
        if lam is None:
            continue
        cols = expl.family_columns(fam)

        def moved(frac, cols=cols):
            z = Z[row].copy()
            z[cols] -= frac * (z[cols] - expl.z_ref[cols])
            return float(z @ expl.w + expl.b)

        assert moved(lam) < t_star                       # the reported change flips it
        assert moved(lam - 1e-6) >= t_star - 1e-12       # an epsilon smaller one does not
    assert ex.counterfactual_fraction(1.0, 2.0, 5.0) == 0.0         # already below
    assert ex.counterfactual_fraction(3.0, 2.0, 0.5) is None        # family too small


# ------------------------------------------------------------------ guard
def test_frozen_files_guard(tmp_path):
    f = tmp_path / "selection.json"
    f.write_text("{}")
    with ex.frozen_files([f, tmp_path / "absent.json"]):
        pass
    with pytest.raises(ex.FrozenSelectionError):
        with ex.frozen_files([f]):
            f.write_text('{"tau": 0.2}')


def test_frozen_config_ignores_only_the_explain_section(monkeypatch):
    import hashlib
    import subprocess

    import yaml

    base = {k: v for k, v in MCFG.items() if k != "explain"}
    text = yaml.safe_dump(base)
    sel = {"git_commit": "abc", "modeling_config_sha256": hashlib.sha256(text.encode()).hexdigest()}

    class R:
        stdout = text

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    ex.check_frozen_config(sel, MCFG)                          # explain section is allowed
    changed = copy.deepcopy(MCFG)
    changed["sample"]["beta"] = 0.5
    with pytest.raises(ex.FrozenSelectionError, match="sample"):
        ex.check_frozen_config(sel, changed)


# ------------------------------------------------------- global drivers (D30)
def _toy_val(n_drives=300, n_days=40, seed=0):
    """Synthetic val arrays: 2 families, drives sorted by (drive, day)."""
    import datetime as dt

    import pandas as pd

    from drive_failure.modeling.explain_parts import ValArrays
    from drive_failure.modeling.replay import Window

    rng = np.random.default_rng(seed)
    start = dt.date(2024, 10, 1)
    fail = [start + dt.timedelta(days=int(rng.integers(5, n_days))) if rng.random() < 0.1
            else None for _ in range(n_drives)]
    window = Window.from_frame(pd.DataFrame({"serial_number": [f"S{i:04d}" for i in
                                                               range(n_drives)],
                                             "first_failure_date": fail}),
                               start, start + dt.timedelta(days=n_days - 1))
    drive = np.repeat(np.arange(n_drives), n_days)
    day = np.tile(np.arange(n_days), n_drives) + window.start
    risky = np.isin(drive, [i for i, f in enumerate(fail) if f is not None])
    c_signal = np.where(risky, rng.normal(3, 1, len(drive)), rng.normal(0, 1, len(drive)))
    c_const = np.full(len(drive), 0.7)
    contrib = np.c_[c_signal, c_const].astype(np.float32)
    logit = -2.0 + contrib.sum(axis=1)
    y = np.where(risky, 1, 0).astype(np.int8)
    month = (day - window.start) // 20
    v = ValArrays(window, drive, day, month, logit.astype(np.float64), contrib,
                  np.zeros(len(drive), np.float32), y, np.array(["X"] * len(drive)),
                  np.array(["M"] * len(drive)), np.zeros(len(drive), bool),
                  np.zeros(len(drive), bool))
    return v


class _Ctx:
    """The parts of explain_parts.Ctx the permutation code uses."""

    def __init__(self):
        from drive_failure.modeling.replay import Costs

        self.mcfg = MCFG
        self.t_star = 1.5
        self.costs = Costs(300.0, 1500.0)
        self.fam = ["signal", "constant"]
        self.cal = Calibrator("none")
        self.sel = {"beta": 1.0}


def test_permutation_is_deterministic_and_constant_family_is_free():
    from drive_failure.modeling.explain_parts import permutation_importance, pr_auc, replay_cost

    v, ctx = _toy_val(), _Ctx()
    base_cost, _ = replay_cost(ctx, v, v.logit)
    base_auc = pr_auc(ctx, v, v.logit)
    a = permutation_importance(ctx, v, base_cost, base_auc)
    b = permutation_importance(ctx, v, base_cost, base_auc)
    assert a == b                                          # seeded
    assert a["constant"]["delta_cost"] == [0.0, 0.0, 0.0]  # nothing to shuffle
    assert a["constant"]["delta_pr_auc_mean"] == pytest.approx(0.0)
    assert a["signal"]["delta_cost_mean"] > 0              # shuffling the signal hurts


def test_fixed_threshold_alert_equals_replay_records():
    import pandas as pd

    from drive_failure.modeling.explain_parts import first_alert_days
    from drive_failure.modeling.replay import Records, first_alert

    v = _toy_val(seed=3)
    scores = pd.DataFrame({"serial_number": v.window.serials[v.drive],
                           "date": pd.to_datetime(v.day, unit="D"), "score": v.logit})
    rec = Records.from_frame(scores, v.window)
    for t in (0.0, 1.5, 3.0):
        np.testing.assert_array_equal(
            first_alert_days(v.drive, v.day, v.logit, t, v.window.n_drives),
            first_alert(rec, v.window.n_drives, t))


def test_smart_scenarios_are_coherent():
    from drive_failure.modeling.explain_parts import smart_scenario

    v = np.array([0.0, 4.0])
    steady, jump = smart_scenario(197, v, "steady"), smart_scenario(197, v, "jump")
    assert steady["smart_197_delta_7d"].tolist() == [0.0, 0.0]
    assert jump["smart_197_delta_7d"].tolist() == [0.0, 4.0]
    assert np.isnan(steady["smart_197_days_since_first_nonzero"][0])
    assert steady["smart_197_days_since_first_nonzero"][1] == 30.0
    assert jump["smart_197_n_increase_days_30d"].tolist() == [0.0, 1.0]


# ------------------------------------------------------------- card (D32)
CARD = {
    "serial": "ZA1234", "model": "ST12000NM0007", "age_years": 2.1, "date": "2025-03-14",
    "kind": "alert", "score": 0.31, "tau": 0.1771, "outcome": "tp", "days_to_failure": 9,
    "lines": [("Pending sectors rose from 0 to 24 in 7 days", 2.4),
              ("Reallocated sectors 48 (healthy drives: 0)", 1.6),
              ("Drive model ST12000NM0007 (train failure rate 9.8%/yr)", 0.7),
              ("Age 2.1 years (younger than the typical 3.3)", -0.3)],
    "counterfactual": "Would not have been flagged if pending sectors had stayed ≤ 3.",
    "not_available": ["SMART 187", "SMART 188"], "margin": 1.2,
}

GOLDEN = """\
Drive ZA1234 · ST12000NM0007 · 2.1 years · flagged 2025-03-14
Risk score 0.31 (alert threshold 0.18) · outcome: failed 9 days later (TP)
1.2 log-odds above the alert line.
Why, compared with a typical healthy drive:
  + Pending sectors rose from 0 to 24 in 7 days              +2.4 log-odds
  + Reallocated sectors 48 (healthy drives: 0)               +1.6
  + Drive model ST12000NM0007 (train failure rate 9.8%/yr)   +0.7
  − Age 2.1 years (younger than the typical 3.3)             −0.3
Would not have been flagged if pending sectors had stayed ≤ 3.
Not available for this drive: SMART 187, SMART 188."""


def test_card_renderer_golden_string():
    assert ex.render_card(CARD) == GOLDEN


def test_card_for_a_missed_failure():
    card = {**CARD, "kind": "missed", "outcome": "fn", "margin": -2.25, "counterfactual": None}
    text = ex.render_card(card)
    assert "last checked 2025-03-14" in text and "not flagged (FN)" in text
    assert "Stayed 2.2 log-odds below the alert line." in text
    assert "Would not have been flagged" not in text
    assert "failed 1 day later" in ex.render_card({**card, "days_to_failure": 1})


def test_counterfactual_wording():
    fams = ex.families(MCFG)
    assert ex.counterfactual_text("smart_197", {"value": 3.7}, fams["smart_197"]) == \
        "Would not have been flagged if pending sectors had stayed ≤ 3."
    assert ex.counterfactual_text("any_critical", {"value": 1.2}, fams["any_critical"]) == \
        "Would not have been flagged if no more than 1 critical SMART counter had been above 0."
    assert "several families" in ex.counterfactual_text(None, None, None)


# ------------------------------------------------- LightGBM second opinion (D29)
def test_lightgbm_pred_contrib_sums_and_grouping():
    from drive_failure.modeling.models import resolved_spec

    df = make_gold_frame(n_drives=150, n_days=100, seed=21)
    con = duckdb.connect()
    con.register("gold_df", df)
    create_training_sample(con, "gold_df", {**MCFG, "sample": {**MCFG["sample"], "beta": 0.3}})
    sample = con.execute("SELECT * FROM training_sample").df()
    enc = TrainEncoders.fit(afr_stats_query(con, "gold_df", MCFG), sample, MCFG)
    mcfg = copy.deepcopy(MCFG)
    mcfg["candidates"]["lgbm_b"]["num_boost_round"] = 15
    cols = feature_set(mcfg, "model_a")
    params = grid_points(mcfg["candidates"]["lgbm_b"])[0]
    assert resolved_spec(mcfg, "lgbm_a")["features"] == "model_a"
    model = make_candidate("lgbm_a", params, mcfg, cols, enc)
    X = enc.transform(sample, cols, mcfg, oof=True)
    y = sample["label_fail_30d"].to_numpy()
    model.fit(X, y, X, y)
    contrib = model.booster.predict(X, pred_contrib=True)
    raw = model.booster.predict(X, raw_score=True)
    np.testing.assert_allclose(contrib.sum(axis=1), raw, atol=1e-6)
    fam_of = ex.column_family(mcfg, secondary=True)
    keys = list(ex.families(mcfg, secondary=True))
    M = np.zeros((len(cols), len(keys)))
    for j, c in enumerate(cols):
        M[j, keys.index(fam_of[c])] = 1.0
    G = contrib[:, :-1] @ M
    np.testing.assert_allclose(G.sum(axis=1) + contrib[:, -1], raw, atol=1e-6)
    assert G.shape[1] == 9 + 14


def test_spearman_and_ranks():
    from drive_failure.modeling.explain_parts import rank_of, spearman

    r = rank_of({"a": 3.0, "b": 1.0, "c": 2.0})
    assert r == {"a": 1, "c": 2, "b": 3}
    assert spearman(r, r) == pytest.approx(1.0)
    assert spearman(r, {"a": 3, "c": 2, "b": 1}) == pytest.approx(-1.0)
