# Results: can a small machine-learning model beat the yield curve at forecasting US recessions?

Protocol: `docs/preregistration.md` (committed before any data was downloaded; one logged change, below).
Every number here is from `docs/results/` (`summary.json`, `scores.csv`, `comparison.csv`, `calibration.csv`,
`forecasts.csv`), produced by `scripts/run_study.py`. Data downloaded 2026-12-05.

## Verdict

**No challenger beats the term spread under the pre-registered test.** Every challenger has a lower log loss than the
term-spread model, but none has a Brier score that is lower with the 90% block-bootstrap interval entirely below zero.
The regularised logistic model (M2) comes closest: a lower Brier score (0.140 against 0.154), much better ranking (AUC
0.84 against 0.69), and a 90% interval for the Brier difference of [−0.060, +0.022]. Six recessions in fifty years
are too few to tell the two apart with confidence.

| Pre-registered criterion | M2 regularised logistic | M3 gradient boosting |
|---|---|---|
| Brier lower than M1, 90% interval below 0 | −0.014 [−0.060, +0.022]: **no** | +0.004 [−0.055, +0.045]: **no** |
| Log loss lower than M1 | −0.048: **yes** | −0.025: **yes** |
| Beats the yield curve | **No** | **No** |

Robustness, financial-only logistic (M2f, series that are never revised): Brier −0.001 [−0.047, +0.044], log loss
−0.043. Also not a win.

## Scores, out of sample (forecasts made 1975-01 to 2024-11, 599 months, 126 with a recession in the next 12 months)

| Model | Brier | Log loss | ROC AUC | Brier skill vs climatology |
|---|---|---|---|---|
| M0 climatology (training base rate) | 0.177 | 0.542 | 0.29 | 0 |
| **M1 term spread (baseline)** | **0.154** | 0.521 | 0.69 | 0.13 |
| M2 regularised logistic (8 features) | 0.140 | 0.473 | 0.84 | 0.21 |
| M3 gradient boosting (8 features) | 0.158 | 0.496 | 0.84 | 0.11 |
| M2f financial-only logistic | 0.153 | 0.478 | 0.82 | 0.14 |

Recession starts covered (first NBER recession month): 1980-02, 1981-08, 1990-08, 2001-04, 2008-01, 2020-03.

![Out-of-sample probabilities](results/probabilities.png)

## What the numbers say

- **The extra indicators help with ranking more than with calibration.** AUC rises from 0.69 to 0.84 (M2) or 0.84
  (M3): the richer models put recession months above non-recession months far more often. But they are also more
  confident, and when they are wrong they are wrong by more, which the Brier score punishes.
- **2022–2024 is the hardest stretch for every model.** The yield curve inverted deeply in 2022 and no recession
  followed (as of the data's last NBER month). Average probabilities over 2022-07 to 2024-11: M1 0.68, M2 0.80,
  M3 0.88, M2f 0.81. The richer models were *more* sure of a recession that did not come.
- **Overconfidence at the top.** In the [0.75, 1.00] bin the observed frequency is 0.58 for M1 (26 months), 0.56 for
  M2 (79 months) and 0.54 for M3 (107 months), against mean forecasts of 0.86–0.92 (`calibration.csv`).
  At the bottom, M2 and M3 are well calibrated ([0, 0.10): observed 0.02 and 0.03), while M1 is not (observed 0.14
  against 0.04 forecast): the term spread alone gives low probabilities in too many months that precede a recession.
- **Gradient boosting is worse calibrated than the logistic model** despite equal AUC: its probabilities cluster
  near 0 and 1.
- **Exactly 12 months ahead** (secondary target, `scores_y12.csv`) the term spread is best: Brier 0.106 against
  0.169 (M2) and 0.183 (M3). The extra indicators mostly carry information about the near term, not about a
  recession a full year away.
- **Cross-validation of the penalty.** M2 overruled the default C = 1 in 66% of months, choosing C = 0.1 in 396 of
  623 refits (`c_choices.csv`): stronger shrinkage than the default.

![Calibration](results/calibration.png)

## Latest reading (descriptive only)

Forecast made with data to the end of 2026-11 (`summary.json`): probability of a recession starting within 12
months: M1 term spread 0.26, M2 0.23, M3 0.23, M2f 0.21; the training base rate is 0.23. All four sit close to the
historical base rate. In M2 the term spread pushes the probability up most (+0.78 in log-odds) and housing permits
next (+0.35); the credit spread pushes it down (−0.37) (`latest_contributions.csv`). The dashboard
(`docs/dashboard.html`) shows the same numbers.

The first full run stopped at 2025-10 because one unemployment reading was never published (see the change below).
Its 2025-10 readings were M1 0.40, M2 0.30, M3 0.77, M2f 0.30: gradient boosting's reading moved from 0.77 to 0.23
in 13 months, the kind of instability its calibration table shows.

## Changes after the pre-registration

1. **2025-10 unemployment not published** (US government shutdown). The `sahm` feature needed every month, so the last
   forecast was 2025-10. The averages now need 2 of 3 and 11 of 12 months. The feature table is identical from 1961-02
   (the first month used) through 2025-09, so scores and verdicts did not change; only the latest readings did.

## What was not checked

- **Real-time data.** Macro series are today's revised values, not what was published at the time (no ALFRED vintages:
  they need an API key). The financial-only model, built from series that are not revised, did as well as M2 on log
  loss and AUC, which suggests revisions are not what drives M2's ranking, but this is not a vintage test.
- **NBER dating after 2024.** The evaluation assumes no recession began through 2025-11 (FRED's USREC shows none).
  If NBER later dates one in 2025, the 2023–2024 labels and every score change.
- **Six recessions.** All inference rests on six recession starts; the block bootstrap (24-month blocks) treats the
  sample as more informative than it may be. The intervals are wide for that reason, and an honest reading is "not
  distinguishable", not "equal".
- **One fixed tree configuration.** M3's hyperparameters were set in advance and not tuned (by design); a tuned
  version might do better or worse.
- **Probit vs logit.** The classic term-spread model is a probit; this study uses a logit. They give very similar
  probabilities in practice, but this was not checked here.
- **Literature numbers.** No result from Estrella and Mishkin (1998) or later papers is compared, because none was read
  for this study.
