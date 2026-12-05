# Can machine learning beat the yield curve? A pre-registered out-of-sample test of US recession forecasts

*Adib Hossain, Independent · December 2026 · code, SQL pipeline and every number below:
[github.com/adibhos/recession-forecast](https://github.com/adibhos/recession-forecast)*

## Abstract

The spread between long and short Treasury yields is the best-known single predictor of US recessions. I ask whether
eight standard indicators (the term and credit spreads, the change in the federal funds rate, stock returns, an
unemployment gap, payrolls, industrial production and housing permits), in a regularised logistic regression or
gradient-boosted trees, give better probabilities of a recession in the next 12 months than the term spread alone.
Target, features, models, scores and the verdict were pre-registered before any data was downloaded; models are
refitted monthly on an expanding window using only outcomes NBER would already have announced. **Over 599 monthly
forecasts from 1975 to 2024, covering six recessions, neither challenger passes the pre-registered test.** The
regularised logistic model ranks months much better (ROC AUC 0.84 against 0.69) and has a lower Brier score (0.140
against 0.154), but the 90% bootstrap interval of the Brier difference, [−0.060, +0.022], includes zero. Gradient
boosting has the same AUC and a worse Brier score than the baseline. All models, the richer ones most, put high
probabilities on a recession during the 2022–2024 yield-curve inversion, and none had begun by the end of the data.

## 1. Question and design

Recession probability models are used by central banks, investors and risk managers, and the term-spread probit is
their usual benchmark. Adding more indicators is easy; showing that they help out of sample, with information that
was actually available at the time, is harder. Three design choices address that:

- **Pre-registration.** `docs/preregistration.md` was the repository's first commit, before any download. It fixes the
  target, the eight features and their publication lags, four models, the scores, the bootstrap and the verdict rule.
  One change was needed afterwards and is logged (section 5).
- **No look-ahead.** Market series (yields, spreads, the fed funds rate, the S&P 500) are known at the end of the month;
  macro series are lagged one month, the delay before they are published. NBER announces recessions late, so at
  forecast month t a model trains only on months s with s + 24 <= t: the 12-month target window of s ended at least
  12 months before t.
- **One honest test.** A challenger "beats the yield curve" only if its Brier score is lower with the 90% block-bootstrap
  interval of the difference entirely below zero, and its log loss is also lower. Each challenger is judged separately.

**Target:** y_t = 1 if any month in t+1..t+12 is an NBER recession month (FRED `USREC`).

**Models**, all refitted every month: **M1**, an unregularised logit on the term spread (the baseline); **M2**, an L2
logistic regression on all eight standardised features, whose penalty C is chosen inside each training window by
purged blocked 5-fold cross-validation (12-month embargo, log-loss score) from {0.01, 0.1, 1, 10}, keeping C = 1 unless
another value wins by more than one standard error of the paired fold differences; **M3**, gradient-boosted trees with
fixed, untuned settings (depth 2, 200 rounds, learning rate 0.05); and **M2f**, M2 on the four financial series only,
which are never revised, as a check on the use of revised macro data. A climatology forecast (the training base rate)
gives skill scores.

**Data and pipeline.** Nine FRED series (no API key) and the S&P 500 from Yahoo are loaded into DuckDB, and the monthly
feature table is built in SQL with window functions (growth rates, a Sahm-style gap of the 3-month unemployment average
over its trailing 12-month minimum, the publication lags and the forward-looking target). A unit test changes every
value after a cut-off date and checks that no feature before it moves.

## 2. Results

| Model | Brier | Log loss | ROC AUC | Brier skill vs climatology |
|---|---|---|---|---|
| Climatology | 0.177 | 0.542 | 0.29 | 0 |
| **M1 term spread** | **0.154** | 0.521 | 0.69 | 0.13 |
| M2 regularised logistic | 0.140 | 0.473 | 0.84 | 0.21 |
| M3 gradient boosting | 0.158 | 0.496 | 0.84 | 0.11 |
| M2f financial-only logistic | 0.153 | 0.478 | 0.82 | 0.14 |

*Forecasts made 1975-01 to 2024-11: 599 months, 126 followed by a recession within 12 months. Recession starts
covered: 1980-02, 1981-08, 1990-08, 2001-04, 2008-01, 2020-03.*

| Challenger minus M1 | Brier difference [90% interval] | Log-loss difference | Verdict |
|---|---|---|---|
| M2 regularised logistic | −0.014 [−0.060, +0.022] | −0.048 | does not beat |
| M3 gradient boosting | +0.004 [−0.055, +0.045] | −0.025 | does not beat |
| M2f financial-only | −0.001 [−0.047, +0.044] | −0.043 | does not beat (robustness) |

*Moving-block bootstrap of the monthly loss differences, 24-month blocks, 2,000 resamples.*

![Out-of-sample probabilities with NBER recessions shaded](results/probabilities.png)

## 3. What the extra indicators do

**They improve ranking more than calibration.** The richer models separate months before a recession from other months
far better (AUC 0.84 against 0.69), but they are also more confident, and their confident mistakes cost more under the
Brier score. In the top probability bin, [0.75, 1.00], recessions followed in 58% of M1's months, 56% of M2's and 54% of
M3's, against average forecasts of 0.86 to 0.92. At the bottom the picture reverses: when M2 or M3 said less than 10%,
a recession followed in 2–3% of months; when M1 did, in 14%.

**2022–2024 is where they lose.** After the curve inverted in 2022 the average probability from July 2022 to November 2024
was 0.68 for the term spread, 0.80 for M2, 0.81 for M2f and 0.88 for gradient boosting. No recession followed by the
end of the data, and the models that added labour-market and activity indicators were the most wrong.

**A year out, the term spread is best.** For the secondary target, a recession exactly 12 months ahead, M1's Brier
score is 0.106 against 0.169 for M2 and 0.183 for M3. The added indicators carry information about the near term.

**Gradient boosting is unstable.** It matches M2's AUC but its probabilities pile up near 0 and 1, and its latest
reading moved from 0.77 (data to October 2025) to 0.23 (data to November 2026).

![Calibration of the out-of-sample forecasts](results/calibration.png)

**Shrinkage.** Cross-validation chose C = 0.1, ten times the default penalty, in 396 of 623 monthly refits and
overruled the default in 66% of them.

## 4. The latest reading

With data to the end of November 2026, the probability of a recession starting within 12 months is 0.26 from the term
spread, 0.23 from M2 and M3 and 0.21 from M2f, close to the historical base rate of 0.23. In M2 the term spread raises the
log-odds most (+0.78), housing permits next (+0.35), and the credit spread lowers them (−0.37). The repository's static
dashboard (`docs/dashboard.html`) shows these numbers and charts.

## 5. Deviations and limits

**One change after pre-registration.** The October 2025 unemployment rate was never published (US federal government
shutdown), so the Sahm-style feature, which required every month, was missing from then on and the latest forecast
stopped at October 2025. The 3-month average now needs 2 of 3 months and the trailing minimum 11 of 12. The feature
table is identical from February 1961, the first month used, through September 2025, so scores and verdicts are
unchanged; both runs' latest readings are reported.

**Not checked.** Macro data are today's revised values, not real-time vintages; the financial-only model, which does
not depend on revisions, does about as well, but that is not a vintage test. The evaluation assumes NBER has not dated a
recession in 2025; if it does, the late labels and every score change. Six recessions are a small sample, and a
block bootstrap may still overstate how much it can tell us. The baseline is a logit, not the classic probit. The tree
model was not tuned, by design. No number from the published literature is compared, because none was read for this
study.

## 6. Conclusion

A regularised logistic model with eight familiar indicators ranks recession risk much better than the yield curve alone,
but over fifty years and six recessions it does not deliver probabilities that are reliably better, and gradient
boosting does not help. The most recent false alarm, 2022–2024, hurt the richer models most. The result is a useful null:
for a calibrated 12-month probability, the term spread is a benchmark that more data and a more flexible model do not
clearly beat.
