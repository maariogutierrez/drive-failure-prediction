"""Training sample, leakage guard and train-only encoders (D11, D12, D19, D20)."""

import duckdb
import numpy as np
import pandas as pd
import pytest
from conftest import make_gold_frame

from drive_failure.config import load_modeling_config
from drive_failure.modeling.data import afr_stats_query, create_training_sample
from drive_failure.modeling.features import (
    LeakageError,
    TrainEncoders,
    check_no_leakage,
    feature_set,
)

MCFG = load_modeling_config()


def _sample(df: pd.DataFrame, beta: float = 0.02) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("gold_df", df)
    mcfg = {**MCFG, "sample": {**MCFG["sample"], "beta": beta}}
    create_training_sample(con, "gold_df", mcfg)
    return con.execute("SELECT * FROM training_sample ORDER BY serial_number, date").df()


@pytest.fixture(scope="module")
def gold_df():
    return make_gold_frame(n_drives=400, n_days=250, seed=1)


def test_hash_sample_is_deterministic_and_order_independent(gold_df):
    a = _sample(gold_df)
    b = _sample(gold_df.sample(frac=1.0, random_state=7))       # shuffled input
    pd.testing.assert_frame_equal(a, b)
    train = gold_df[gold_df["split"] == "train"]
    assert (a["label_status"] == "positive").sum() == (train["label_status"] == "positive").sum()
    assert set(a["label_status"]) <= {"positive", "negative"}


def test_hash_sample_realized_beta_close_to_target(gold_df):
    train_neg = ((gold_df["split"] == "train") & (gold_df["label_status"] == "negative")).sum()
    for beta in (0.02, 0.1):
        got = (_sample(gold_df, beta)["label_status"] == "negative").sum() / train_neg
        assert abs(got / beta - 1) < 0.15, (beta, got)


@pytest.mark.parametrize("col", MCFG["features"]["forbidden"] + ["label_fail_60d"])
def test_leakage_guard_raises_on_each_forbidden_column(col):
    with pytest.raises(LeakageError):
        check_no_leakage(["smart_5_raw", col], MCFG)


def test_feature_sets_are_clean_and_nested():
    b, a = feature_set(MCFG, "model_b"), feature_set(MCFG, "model_a")
    assert set(b) < set(a) and a[: len(b)] == b
    assert "model_train_afr" in b and "smart_194_raw" in a and "smart_194_raw" not in b
    check_no_leakage(a, MCFG)


def test_transform_refuses_forbidden_columns(gold_df):
    enc = _fit(gold_df)
    with pytest.raises(LeakageError):
        enc.transform(gold_df.head(), ["smart_5_raw", "days_to_failure"], MCFG)


def _fit(df: pd.DataFrame) -> TrainEncoders:
    con = duckdb.connect()
    con.register("gold_df", df)
    stats = afr_stats_query(con, "gold_df", MCFG)
    sample = _sample(df)
    return TrainEncoders.fit(stats, sample, MCFG)


def test_encoders_fit_on_train_only(gold_df):
    enc = _fit(gold_df)
    changed = gold_df.copy()
    val = changed["split"] == "val"
    # flip every val label: failures everywhere, and a model never seen in train
    changed.loc[val, "label_status"] = "excluded_failure_day"
    changed.loc[val, "model_clean"] = "NEW MODEL X"
    assert _fit(changed) == enc


def test_unseen_category_and_fleet_rate(gold_df):
    enc = _fit(gold_df)
    val = gold_df[gold_df["split"] == "val"].head(3).copy()
    val["model_clean"] = ["NEW MODEL X", None, val["model_clean"].iloc[2]]
    X = enc.transform(val, feature_set(MCFG, "model_b"), MCFG)
    assert list(X["model_clean"].astype(str))[:2] == ["__unseen__", "__unseen__"]
    assert X["model_train_afr"].iloc[0] == pytest.approx(enc.fleet_afr)
    assert X["smart_5_raw"].dtype == np.float32
    assert list(X.columns) == feature_set(MCFG, "model_b")


def test_out_of_fold_afr_excludes_own_drive():
    # one rare model with a single drive that fails: OOF must not see that failure
    df = make_gold_frame(n_drives=200, n_days=120, seed=3)
    df.loc[df["serial_number"] == "SN00000", "model_clean"] = "RARE MODEL"
    df.loc[(df["serial_number"] == "SN00000") & (df["date"] == df["date"].min()
           + pd.Timedelta(days=20)), "label_status"] = "excluded_failure_day"
    enc = _fit(df)
    row = df[df["serial_number"] == "SN00000"].head(1).copy()
    row["drive_bucket"] = duckdb.connect().execute(
        "SELECT CAST(md5_number('SN00000') % 100 AS INTEGER)").fetchone()[0]
    oof = enc.model_train_afr(row, oof=True)[0]
    full = enc.model_train_afr(row, oof=False)[0]
    assert full > oof                       # the full-train rate includes its own failure
    assert oof == pytest.approx(enc.fleet_afr, rel=1e-6)   # no other drive of that model
