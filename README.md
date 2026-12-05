# Can machine learning beat the yield curve at forecasting US recessions?

A pre-registered, out-of-sample test of whether a regularised logistic regression or gradient-boosted trees, given
eight standard macro and market indicators, forecast US recessions better than the classic term-spread model.

**Result: not reliably.** Over 599 monthly forecasts from 1975 to 2024 (six recessions), the regularised logistic
model ranks months much better (ROC AUC 0.84 against 0.69) and has a lower Brier score (0.140 against 0.154), but the
90% bootstrap interval of the Brier difference, [−0.060, +0.022], includes zero, so it fails the pre-registered test.
Gradient boosting does no better on Brier score than the term spread. Every model, the richer ones most, gave high
probabilities through the 2022–2024 inversion when no recession followed. Full write-up: [`docs/results.md`](docs/results.md);
paper: [`docs/paper.pdf`](docs/paper.pdf); dashboard: [`docs/dashboard.html`](docs/dashboard.html).

![Out-of-sample probabilities](docs/results/probabilities.png)

## How it works

- **Protocol first.** [`docs/preregistration.md`](docs/preregistration.md) fixed the target, features, models,
  scores and verdict before any data was downloaded (first commit). One later change is logged there.
- **Data:** nine FRED series (no API key) and the S&P 500 from Yahoo, loaded into **DuckDB**. The monthly feature
  table is built in **SQL** ([`src/recession/features.sql`](src/recession/features.sql)): window functions for
  growth rates, a Sahm-style unemployment gap, publication lags, and the forward-looking target.
- **No look-ahead.** Macro features are lagged a month (their publication delay), and at each forecast month the
  models train only on months whose outcome NBER would already have announced (a 24-month label lag). A test changes
  every later value and checks that no earlier feature moves.
- **Models**, refitted every month on an expanding window: the term-spread logit (baseline); an L2 logistic regression
  whose penalty is chosen inside each training window by purged, embargoed blocked cross-validation with a
  default-unless-clearly-better rule; fixed gradient-boosted trees; and a financial-only logistic model as the check
  on data revisions.
- **Evaluation:** Brier score, log loss, ROC AUC, calibration, and a 24-month moving-block bootstrap of the loss
  differences.

## Reproduce

```bash
pip install -e ".[dev,data]"
python scripts/run_study.py      # downloads the data (~1 minute), runs the study (~7 minutes on one core)
python scripts/charts.py
python scripts/dashboard.py
pytest                           # synthetic data only, no network
```

Python 3.11+. The downloaded data and the DuckDB file stay in `data/` (git-ignored).

## Limits

The macro data are revised, not real-time vintages; the evaluation assumes NBER has not dated a recession in 2025;
and six recessions make every comparison noisy. Details in [`docs/results.md`](docs/results.md#what-was-not-checked).

Author: Adib Hossain. MIT licence.
