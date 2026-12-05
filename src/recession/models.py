"""The four models and the expanding-window, label-lagged walk-forward (docs/preregistration.md).

At forecast month t every model is trained on months s with s <= t - LABEL_LAG (= 24 months: the 12-month
target window of s must have ended 12 months before t, NBER's announcement margin) and predicts y_t from the
features of month t.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import ALL, FINANCIAL

LABEL_LAG = 24
C_GRID = (0.01, 0.1, 1.0, 10.0)
C_DEFAULT = 1.0
EPS = 1e-6


# -- purged blocked cross-validation for C -------------------------------------------------------
def blocked_folds(n: int, k: int = 5, embargo: int = 12) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, validation) positions: k contiguous validation blocks, training minus ``embargo`` either side."""
    pos = np.arange(n)
    out = []
    for block in np.array_split(pos, k):
        lo, hi = block[0] - embargo, block[-1] + embargo
        out.append((pos[(pos < lo) | (pos > hi)], block))
    return out


def log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-observation log loss with probabilities clipped to [EPS, 1 - EPS]."""
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _logit(c: float) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=1000)


def _fit_predict_logit(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, c: float) -> np.ndarray:
    """Standardise on the training rows, fit, predict P(y=1). A one-class training set predicts its rate."""
    if len(np.unique(y_tr)) < 2:
        return np.full(len(x_te), float(y_tr.mean()) if len(y_tr) else 0.0)
    sc = StandardScaler().fit(x_tr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _logit(c).fit(sc.transform(x_tr), y_tr)
    return model.predict_proba(sc.transform(x_te))[:, 1]


@dataclass(frozen=True)
class CChoice:
    chosen: float
    best: float
    overruled: bool
    margin: float
    se: float


def choose_c(x: np.ndarray, y: np.ndarray, grid: Sequence[float] = C_GRID, default: float = C_DEFAULT,
             k: int = 5, embargo: int = 12) -> CChoice:
    """Default-unless-clearly-better on fold scores = minus mean validation log loss."""
    folds = blocked_folds(len(y), k, embargo)
    scores = np.array([[-log_loss(y[va], _fit_predict_logit(x[tr], y[tr], x[va], c)).mean() for c in grid]
                       for tr, va in folds])
    means = scores.mean(axis=0)
    d = list(grid).index(default)
    b = d if means[d] >= means.max() else int(np.argmax(means))
    diff = scores[:, b] - scores[:, d]
    margin, se = float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff)))
    over = bool(b != d and margin > se)
    return CChoice(grid[b] if over else default, grid[b], over, margin, se)


# -- models ---------------------------------------------------------------------------------------
def predict_baseline(train: pd.DataFrame, row: pd.DataFrame) -> float:
    """M1: unregularised logit on the term spread."""
    y = train["y"].to_numpy(int)
    if len(np.unique(y)) < 2:
        return float(y.mean())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegression(C=np.inf, max_iter=1000).fit(train[["term"]].to_numpy(), y)
    return float(m.predict_proba(row[["term"]].to_numpy())[0, 1])


def predict_logit_cv(train: pd.DataFrame, row: pd.DataFrame, cols: Sequence[str]) -> tuple[float, CChoice]:
    """M2 / M2f: L2 logit, C by purged blocked CV on the training window."""
    x, y = train[list(cols)].to_numpy(float), train["y"].to_numpy(int)
    choice = choose_c(x, y)
    p = _fit_predict_logit(x, y, row[list(cols)].to_numpy(float), choice.chosen)
    return float(p[0]), choice


def predict_gbm(train: pd.DataFrame, row: pd.DataFrame, cols: Sequence[str] = ALL) -> float:
    """M3: fixed gradient-boosted trees."""
    y = train["y"].to_numpy(int)
    if len(np.unique(y)) < 2:
        return float(y.mean())
    m = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                       l2_regularization=1.0, random_state=0)
    m.fit(train[list(cols)].to_numpy(float), y)
    return float(m.predict_proba(row[list(cols)].to_numpy(float))[0, 1])


def logit_contributions(train: pd.DataFrame, row: pd.DataFrame, cols: Sequence[str], c: float) -> pd.Series:
    """Coefficient x standardised value per feature for one row, plus the intercept (log-odds units)."""
    sc = StandardScaler().fit(train[list(cols)].to_numpy(float))
    m = _logit(c).fit(sc.transform(train[list(cols)].to_numpy(float)), train["y"].to_numpy(int))
    z = sc.transform(row[list(cols)].to_numpy(float))[0]
    out = pd.Series(m.coef_[0] * z, index=list(cols))
    out["intercept"] = float(m.intercept_[0])
    return out


# -- walk-forward ---------------------------------------------------------------------------------
def first_complete_month(df: pd.DataFrame, cols: Sequence[str] = ALL) -> pd.Timestamp:
    return df.index[df[list(cols)].notna().all(axis=1)][0]


def training_set(df: pd.DataFrame, t: pd.Timestamp, start: pd.Timestamp, cols: Sequence[str] = ALL) -> pd.DataFrame:
    """Months s in [start, t - LABEL_LAG] with a known label and complete features."""
    last = t - pd.DateOffset(months=LABEL_LAG)
    tr = df.loc[(df.index >= start) & (df.index <= last)]
    return tr.dropna(subset=[*cols, "y"])


def walk_forward(df: pd.DataFrame, first_forecast: str = "1975-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Probabilities of every model for every month from ``first_forecast`` to the last month with features.

    Returns (forecasts, c_log): forecasts has columns climatology, baseline, logit, gbm, logit_fin, y, y12.
    """
    start = first_complete_month(df)
    rows, clog = [], []
    for t in df.index[df.index >= pd.Timestamp(first_forecast)]:
        row = df.loc[[t]]
        if row[list(ALL)].isna().any(axis=None):
            continue
        tr = training_set(df, t, start)
        p_logit, ch = predict_logit_cv(tr, row, ALL)
        p_fin, ch_fin = predict_logit_cv(tr, row, FINANCIAL)
        rows.append({"month": t, "climatology": float(tr["y"].mean()), "baseline": predict_baseline(tr, row),
                     "logit": p_logit, "gbm": predict_gbm(tr, row), "logit_fin": p_fin,
                     "y": row["y"].iloc[0], "y12": row["y12"].iloc[0], "n_train": len(tr),
                     "train_positives": int(tr["y"].sum())})
        clog.append({"month": t, "logit_c": ch.chosen, "logit_best": ch.best, "logit_overruled": ch.overruled,
                     "fin_c": ch_fin.chosen, "fin_best": ch_fin.best, "fin_overruled": ch_fin.overruled})
    return pd.DataFrame(rows).set_index("month"), pd.DataFrame(clog).set_index("month")


def evaluation_end(df: pd.DataFrame) -> pd.Timestamp:
    """Last forecast month whose label is known with the 12-month announcement margin."""
    last_usrec = df.index[df["usrec"].notna()][-1]
    return last_usrec - pd.DateOffset(months=LABEL_LAG)
