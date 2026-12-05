"""SQL features, label lag, cross-validation folds and the bootstrap, on synthetic data (no network)."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from recession.data import FRED_SERIES, load_frames
from recession.evaluate import block_bootstrap_mean, calibration, compare, scores
from recession.features import ALL, build_features
from recession.models import LABEL_LAG, blocked_folds, choose_c, training_set

MONTHS = pd.date_range("1960-01-01", "1999-12-01", freq="MS")


def synthetic(seed: int = 0, usrec: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = len(MONTHS)
    levels = {"GS10": 6 + rng.normal(0, 0.3, n).cumsum() * 0.1, "TB3MS": 5 + rng.normal(0, 0.3, n).cumsum() * 0.1,
              "BAA": 8 + rng.normal(0, 0.2, n).cumsum() * 0.1, "FEDFUNDS": 5 + rng.normal(0, 0.3, n).cumsum() * 0.1,
              "UNRATE": 5 + np.abs(rng.normal(0, 0.2, n).cumsum()) * 0.1,
              "PAYEMS": 50000 * np.exp(rng.normal(0.001, 0.002, n).cumsum()),
              "INDPRO": 40 * np.exp(rng.normal(0.002, 0.005, n).cumsum()),
              "PERMIT": 1500 * np.exp(rng.normal(0, 0.05, n).cumsum()),
              "USREC": usrec if usrec is not None else (rng.random(n) < 0.15).astype(float)}
    fred = pd.concat([pd.DataFrame({"series": s, "date": MONTHS, "value": levels[s]}) for s in FRED_SERIES])
    days = pd.bdate_range(MONTHS[0], MONTHS[-1] + pd.offsets.MonthEnd(0))
    spx = pd.DataFrame({"date": days, "close": 100 * np.exp(rng.normal(0.0003, 0.01, len(days)).cumsum())})
    return fred, spx


def features_of(fred: pd.DataFrame, spx: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    load_frames(con, fred, spx)
    return build_features(con)


@pytest.fixture(scope="module")
def base():
    fred, spx = synthetic()
    return fred, spx, features_of(fred, spx)


def test_feature_definitions_match_pandas(base):
    fred, spx, f = base
    w = fred.pivot(index="date", columns="series", values="value")
    t = pd.Timestamp("1980-06-01")
    assert f.at[t, "term"] == pytest.approx(w.at[t, "GS10"] - w.at[t, "TB3MS"])
    assert f.at[t, "credit"] == pytest.approx(w.at[t, "BAA"] - w.at[t, "GS10"])
    prev12 = t - pd.DateOffset(months=12)
    assert f.at[t, "ff_change"] == pytest.approx(w.at[t, "FEDFUNDS"] - w.at[prev12, "FEDFUNDS"])
    month_close = spx.set_index("date")["close"].resample("MS").last()
    assert f.at[t, "stocks"] == pytest.approx(np.log(month_close[t] / month_close[prev12]))
    # macro features are lagged one month
    t1 = t - pd.DateOffset(months=1)
    six = t1 - pd.DateOffset(months=6)
    assert f.at[t, "payrolls"] == pytest.approx(np.log(w.at[t1, "PAYEMS"] / w.at[six, "PAYEMS"]))
    u3 = w["UNRATE"].rolling(3).mean()
    assert f.at[t, "sahm"] == pytest.approx(u3[t1] - u3.shift(1).rolling(12).min()[t1])
    # target: any recession month in the next 12
    nxt = w["USREC"].loc[t + pd.DateOffset(months=1): t + pd.DateOffset(months=12)]
    assert len(nxt) == 12 and f.at[t, "y"] == nxt.max()
    assert f.at[t, "y12"] == w.at[t + pd.DateOffset(months=12), "USREC"]


def test_features_never_use_later_data(base):
    fred, spx, f = base
    cut = pd.Timestamp("1985-01-01")
    fred2 = fred.copy()
    later = fred2["date"] > cut
    fred2.loc[later, "value"] = fred2.loc[later, "value"] * 1.7 + 3.0
    spx2 = spx.copy()
    spx2.loc[spx2["date"] > cut + pd.offsets.MonthEnd(0), "close"] *= 0.3
    g = features_of(fred2, spx2)
    cols = list(ALL)
    pd.testing.assert_frame_equal(f.loc[:cut, cols], g.loc[:cut, cols])


def test_target_is_missing_until_twelve_months_are_known(base):
    _, _, f = base
    assert f["y"].iloc[-12:].isna().all() and f["y"].iloc[-13:-12].notna().all()


def test_training_set_respects_the_label_lag(base):
    _, _, f = base
    t = pd.Timestamp("1990-03-01")
    tr = training_set(f, t, f.index[0])
    assert tr.index.max() == t - pd.DateOffset(months=LABEL_LAG)
    assert tr[list(ALL)].notna().all(axis=None) and tr["y"].notna().all()


def test_blocked_folds_embargo_and_cover():
    folds = blocked_folds(100, 5, 12)
    assert sorted(np.concatenate([va for _, va in folds]).tolist()) == list(range(100))
    for tr, va in folds:
        assert np.min(np.abs(tr[:, None] - va[None, :])) > 12


def test_choose_c_keeps_the_default_on_noise():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(400, 4)), (rng.random(400) < 0.2).astype(int)
    assert choose_c(x, y).chosen == 1.0 or choose_c(x, y).overruled


def test_block_bootstrap_centres_on_the_mean():
    d = np.random.default_rng(2).normal(0.5, 1.0, 600)
    boot = block_bootstrap_mean(d, 24, 500, 0)
    assert boot.shape == (500,) and abs(boot.mean() - d.mean()) < 0.05


def test_scores_and_compare():
    y = np.array([0, 0, 1, 1, 0, 1] * 50, float)
    good, bad = np.where(y == 1, 0.8, 0.2), np.full(len(y), 0.5)
    s = scores(y, good, bad)
    assert s["auc"] == 1.0 and s["brier"] == pytest.approx(0.04) and s["brier_skill"] > 0
    c = compare(y, good, bad, block=6, n_boot=200)
    assert c["brier_diff"] < 0 and c["brier_hi90"] < 0
    cal = calibration(y, good)
    assert cal["months"].sum() == len(y)
