# Pre-registration: can a small machine-learning model beat the yield curve at forecasting US recessions?

Written and committed on 2026-12-05, **before any data was downloaded**. No statistic in this study has
been computed. Any later change is logged at the bottom with its date and reason; every pre-registered
result is reported, whatever it shows.

## Question

The spread between long and short Treasury yields is the classic recession predictor: a probit or logit on
the term spread alone (Estrella and Mishkin 1998, not read for this study; no number is quoted from it). The
question here is whether adding a handful of standard macro and market indicators, in a regularised logistic
regression or a gradient-boosted tree model, gives **better-calibrated probabilities** of a recession in
the next 12 months than the term spread alone, out of sample and with only information available at the time.

## Target

`USREC` (FRED; NBER recession indicator, monthly). For forecast month t:

    y_t = 1 if any month in t+1 .. t+12 is a recession month, else 0.

Secondary target, reported only: `y12_t = USREC_{t+12}` (recession exactly 12 months ahead).

## Data (FRED `fredgraph.csv`, no key; Yahoo for the stock index)

| Feature | Definition (month t) | Source series | Known at end of t? |
|---|---|---|---|
| `term` | 10-year minus 3-month yield, monthly averages | GS10, TB3MS | yes (lag 0) |
| `credit` | Baa corporate minus 10-year Treasury yield | BAA, GS10 | yes (lag 0) |
| `ff_change` | Fed funds rate minus its value 12 months earlier | FEDFUNDS | yes (lag 0) |
| `stocks` | 12-month log change of the S&P 500 (last close of the month) | Yahoo ^GSPC | yes (lag 0) |
| `sahm` | 3-month average unemployment rate minus its minimum over the previous 12 months | UNRATE | lag 1 |
| `payrolls` | 6-month log growth of nonfarm payrolls | PAYEMS | lag 1 |
| `indpro` | 6-month log growth of industrial production | INDPRO | lag 1 |
| `permits` | 12-month log growth of housing permits | PERMIT | lag 1 |

"Lag 1" means the forecast made at the end of month t uses the value for month t−1 (the month-t value is
published during month t+1). Data are **revised** series as downloaded today, not real-time vintages: payrolls,
industrial production, permits and unemployment are revised after first release, so the macro features are
somewhat better than what was known at the time. A **financial-only** model (term, credit, ff_change,
stocks: series that are not revised) is reported as the robustness check for this.

The raw data and the DuckDB file stay out of git (`data/`); a script downloads them. The feature pipeline is
SQL in DuckDB (`src/recession/features.sql`).

**Label availability.** NBER announces turning points months to more than a year late. At forecast month t a
model is trained only on months s with s + 12 + 12 <= t: the 12-month target window of s must have ended at
least 12 months before t. The features of month t are used only to predict.

## Models

All refitted every month on an expanding window starting with the first month where every feature exists.

- **M0 climatology:** the share of positive labels in the training set (for skill scores only).
- **M1 baseline:** logistic regression on `term` only, unregularised.
- **M2 regularised logistic:** all eight features, standardised on the training set, L2 penalty. C is chosen at
  each refit by purged blocked 5-fold cross-validation on the training set (contiguous blocks, 12-month embargo
  on each side; score = log loss), from {0.01, 0.1, 1, 10}, keeping the default C = 1 unless another value beats
  it by more than one standard error of the paired fold differences.
- **M3 gradient boosting:** `HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=200,
  min_samples_leaf=20, l2_regularization=1.0, random_state=0)`, all eight features. Fixed: not tuned.
- **M2f financial-only logistic (robustness):** as M2 on `term, credit, ff_change, stocks`.

## Evaluation

- **Out-of-sample period:** forecasts made from 1975-01 to the last month t for which y_t is known with the
  same 12-month announcement margin (t + 12 + 12 <= last month of USREC). Recessions starting in it: 1980,
  1981, 1990, 2001, 2007, 2020 (by NBER's dating; the 1973–75 one is in progress at the start).
- **Scores:** Brier score, log loss (probabilities clipped to [1e-6, 1 − 1e-6]), ROC AUC, Brier skill score
  against M0; calibration table in five probability bins.
- **Inference:** monthly loss differences (challenger minus M1), moving-block bootstrap with 24-month blocks,
  B = 2,000, seed 0; 90% percentile interval of the mean difference.

**Verdict.** A challenger (M2, M3) "beats the yield curve" if **both**: (1) its mean Brier score is lower than
M1's with the 90% bootstrap interval of the difference entirely below zero; (2) its log loss is lower than M1's.
Each challenger is judged separately and both are reported; M2f is reported as a robustness check with the same
statistics, and its verdict is not a headline.

Also reported, descriptive only: the probabilities over time with recessions shaded; each model's probability
for the latest month; for M2, each feature's contribution to the latest log-odds (coefficient × standardised
value).

## What will not be done

No feature, model, hyperparameter, period or criterion is added or changed after seeing results without being
logged below, with the pre-registered version reported next to it. The out-of-sample forecasts are never used
to choose anything.

## Changes

- **2026-12-05, after the first full run (results seen):** FRED's UNRATE has no value for 2025-10 (not published
  because of the US federal government shutdown). The `sahm` feature required all 3 months of the average and all
  12 months of the trailing minimum, so it was missing from 2025-10 onward and the last forecast available was
  2025-10. **Changed:** the 3-month average now needs at least 2 published months and the trailing minimum at least
  11 of 12. Before 2025-10 UNRATE has no gaps, so every feature value used in training or evaluation is unchanged
  (checked: the feature table is identical from 1961-02, the first month used, through 2025-09; the only other
  difference is two 1949 `sahm` values that become defined, years before any month the models use). Scores and
  verdicts are identical; only the descriptive latest-month readings move. Both runs' latest readings are reported.
