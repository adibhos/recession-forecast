"""The pre-registered study (docs/preregistration.md), end to end. Writes docs/results/.

Usage:  python scripts/run_study.py [--skip-download]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# One thread for the tree model: results are identical, and OpenMP threads oversubscribe a busy machine badly.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from recession.data import FRED_SERIES, download_fred, download_spx, load_db
from recession.evaluate import calibration, compare, scores
from recession.features import ALL, FINANCIAL, build_features
from recession.models import evaluation_end as eval_end_of
from recession.models import (
    first_complete_month,
    logit_contributions,
    training_set,
    walk_forward,
)

OUT = Path("docs/results")
CHALLENGERS = {"logit": "M2 regularised logistic", "gbm": "M3 gradient boosting",
               "logit_fin": "M2f financial-only logistic (robustness)"}
MODELS = {"climatology": "M0 climatology", "baseline": "M1 term spread (baseline)", **CHALLENGERS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if not args.skip_download:
        for s in FRED_SERIES:
            download_fred(s)
        download_spx()
    con = load_db()
    df = build_features(con)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "features.csv", float_format="%.6g")

    fc, clog = walk_forward(df)
    end = eval_end_of(df)
    fc.to_csv(OUT / "forecasts.csv", float_format="%.6g")
    clog.to_csv(OUT / "c_choices.csv")
    ev = fc.loc[fc.index <= end].dropna(subset=["y"])
    y = ev["y"].to_numpy(float)

    score_rows = {MODELS[m]: scores(y, ev[m], ev["climatology"]) for m in MODELS}
    score_tab = pd.DataFrame(score_rows).T
    score_tab.to_csv(OUT / "scores.csv", float_format="%.5f")
    y12 = ev.dropna(subset=["y12"])
    score12 = pd.DataFrame({MODELS[m]: scores(y12["y12"], y12[m], y12["climatology"]) for m in MODELS}).T
    score12.to_csv(OUT / "scores_y12.csv", float_format="%.5f")

    comp, verdicts = {}, {}
    for m, label in CHALLENGERS.items():
        c = compare(y, ev[m].to_numpy(), ev["baseline"].to_numpy(), block=24, n_boot=2000, seed=0)
        comp[label] = c
        verdicts[label] = {"brier_lower_interval_below_0": bool(c["brier_hi90"] < 0),
                           "log_loss_lower": bool(c["log_loss_diff"] < 0)}
        verdicts[label]["beats_the_yield_curve"] = all(verdicts[label].values())
    pd.DataFrame(comp).T.to_csv(OUT / "comparison.csv", float_format="%.5f")
    cal = pd.concat({MODELS[m]: calibration(y, ev[m]) for m in ("baseline", "logit", "gbm")})
    cal.to_csv(OUT / "calibration.csv", float_format="%.4f")

    # latest month: every model's probability and M2's log-odds contributions
    latest = fc.index[-1]
    start = first_complete_month(df)
    tr = training_set(df, latest, start)
    c_latest = float(clog.loc[latest, "logit_c"])
    contrib = logit_contributions(tr, df.loc[[latest]], ALL, c_latest)
    contrib.to_csv(OUT / "latest_contributions.csv", header=["log_odds"], float_format="%.4f")

    recessions = df.index[(df["usrec"] == 1) & (df["usrec"].shift(1) == 0)]
    summary = {
        "first_feature_month": str(start.date()), "first_forecast": str(fc.index[0].date()),
        "evaluation_end": str(ev.index[-1].date()), "months_evaluated": int(len(ev)),
        "positive_months": int(y.sum()), "base_rate": float(y.mean()),
        "recession_starts_in_evaluation": [str(d.date()) for d in recessions
                                           if fc.index[0] <= d <= ev.index[-1] + pd.DateOffset(months=12)],
        "scores": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in score_rows.items()},
        "comparison_vs_baseline": comp, "verdicts": verdicts,
        "c_choices": {"logit": clog["logit_c"].value_counts().to_dict(),
                      "logit_overruled_share": float(clog["logit_overruled"].mean()),
                      "fin": clog["fin_c"].value_counts().to_dict()},
        "latest_month": str(latest.date()),
        "latest_probabilities": {MODELS[m]: float(fc.loc[latest, m]) for m in MODELS},
        "latest_training_months": int(len(tr)),
        "features": list(ALL), "financial_features": list(FINANCIAL),
        "data_last_month": {c: str(df[c].last_valid_index().date()) for c in [*ALL, "usrec"]},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item()
                                                 if isinstance(o, np.generic) else str(o)))
    print(score_tab.round(4).to_string())
    print(pd.DataFrame(comp).T.round(5).to_string())
    print(json.dumps(verdicts, indent=1))
    print("latest", latest.date(), {k: round(v, 3) for k, v in summary["latest_probabilities"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
