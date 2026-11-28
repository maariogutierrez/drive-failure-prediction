"""Prior correction (D13), isotonic choice (D24) and the candidate interface."""

import copy

import duckdb
import numpy as np
import pytest
from conftest import make_gold_frame

from drive_failure.config import load_modeling_config
from drive_failure.modeling.calibration import choose_calibration, prior_correct
from drive_failure.modeling.data import afr_stats_query, create_training_sample
from drive_failure.modeling.features import TrainEncoders, feature_set
from drive_failure.modeling.models import grid_points, make_candidate, resolved_spec, run_id

MCFG = load_modeling_config()


def test_prior_correction_known_values():
    # beta = 0.02, ps = 0.5 -> 0.01 / (0.01 - 0.5 + 1) = 0.0196078...
    assert prior_correct([0.5], 0.02)[0] == pytest.approx(0.01 / 0.51)
    assert prior_correct([0.0, 1.0], 0.02) == pytest.approx([0.0, 1.0])
    assert prior_correct([0.3], 0.1)[0] == pytest.approx(0.03 / (0.03 - 0.3 + 1))


def test_prior_correction_is_monotone_and_identity_at_beta_1():
    ps = np.linspace(0, 1, 1001)
    p = prior_correct(ps, 0.02)
    assert np.all(np.diff(p) > 0) and np.all(p <= ps)
    np.testing.assert_allclose(prior_correct(ps, 1.0), ps)
    with pytest.raises(ValueError):
        prior_correct(ps, 0.0)


def test_isotonic_chosen_out_of_fold_only_when_it_helps():
    rng = np.random.default_rng(0)
    n = 40_000
    true_p = rng.uniform(0, 0.05, n)
    y = (rng.random(n) < true_p).astype(int)
    fold = rng.integers(0, 2, n)
    # already calibrated scores: isotonic should not win out of fold
    _, info = choose_calibration(true_p, y, fold, 2)
    assert info["brier_isotonic_crossfit"] >= info["brier_prior"] * 0.999
    # badly mis-scaled scores: isotonic should win
    cal, info = choose_calibration(true_p ** 3 * 400, y, fold, 2)
    assert info["isotonic_used"] and cal.method == "prior+isotonic"


@pytest.fixture(scope="module")
def tiny():
    df = make_gold_frame(n_drives=200, n_days=120, seed=5)
    con = duckdb.connect()
    con.register("gold_df", df)
    create_training_sample(con, "gold_df", {**MCFG, "sample": {**MCFG["sample"], "beta": 0.3}})
    sample = con.execute("SELECT * FROM training_sample").df()
    enc = TrainEncoders.fit(afr_stats_query(con, "gold_df", MCFG), sample, MCFG)
    return sample, enc


@pytest.mark.parametrize("candidate", ["smart_rule", "logreg_b", "rf_b", "lgbm_b", "lgbm_a"])
def test_every_candidate_has_the_same_interface(tiny, candidate):
    sample, enc = tiny
    mcfg = copy.deepcopy(MCFG)
    mcfg["candidates"]["rf_b"]["n_estimators"] = 10           # keep the test fast
    mcfg["candidates"]["lgbm_b"]["num_boost_round"] = 20
    spec = resolved_spec(mcfg, candidate)      # the real path: lgbm_a inherits lgbm_b
    params = (grid_points(mcfg["candidates"][spec["params_from"]])[0]
              if "params_from" in spec else grid_points(spec)[0])
    cols = [spec["column"]] if spec["kind"] == "rule" else feature_set(mcfg, spec["features"])
    model = make_candidate(candidate, params, mcfg, cols, enc)
    X = enc.transform(sample, cols, mcfg, oof=True)
    y = sample["label_fail_30d"].to_numpy()
    model.fit(X, y, X, y)
    p = model.predict(X)
    assert p.shape == (len(X),) and np.all((p >= 0) & (p <= 1))
    assert run_id(candidate, params).startswith(candidate)


def test_params_from_inherits_fixed_settings_but_keeps_own_features():
    spec = resolved_spec(MCFG, "lgbm_a")
    assert spec["features"] == "model_a" and "grid" not in spec
    assert spec["learning_rate"] == MCFG["candidates"]["lgbm_b"]["learning_rate"]


def test_sql_row_metrics_match_sklearn():
    """sql/model/36 (used on test) gives the same numbers as scikit-learn (used on val)."""
    import pandas as pd

    from drive_failure.modeling.data import row_metrics
    from drive_failure.modeling.evaluate import _row_metrics

    rng = np.random.default_rng(1)
    n = 20_000
    y = (rng.random(n) < 0.05).astype(int)
    p = np.clip(rng.beta(1, 30, n) + y * rng.random(n) * 0.2, 0, 1)
    p = np.round(p, 3)                          # many ties, like isotonic output
    p[:5] = [0.0, 1.0, 0.0, 1.0, 0.5]           # clipping at the edges
    df = pd.DataFrame({"score": p, "label_status": np.where(y == 1, "positive", "negative")})
    df = pd.concat([df, pd.DataFrame({"score": [0.3], "label_status": ["censored_removed"]})])
    con = duckdb.connect()
    con.register("preds", df)
    got = row_metrics(con, "preds")
    want = _row_metrics(y, p)
    assert got["labelled_rows"] == n and got["positive_rows"] == int(y.sum())
    for k in ("pr_auc", "roc_auc", "brier", "log_loss"):
        assert got[k] == pytest.approx(want[k], rel=1e-9), k
    # the connection is free for streaming queries afterwards
    assert len(con.sql("SELECT * FROM range(5)").to_arrow_reader(2).read_all()) == 5
