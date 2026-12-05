"""Charts for the results document and the dashboard (reads docs/results/)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RES = Path("docs/results")
COLOURS = {"baseline": "#7f7f7f", "logit": "#1f4e79", "gbm": "#d4a017", "logit_fin": "#2e8b57"}
LABELS = {"baseline": "Term spread only (M1)", "logit": "Regularised logistic (M2)", "gbm": "Gradient boosting (M3)",
          "logit_fin": "Financial-only logistic (M2f)"}


def shade_recessions(ax, usrec: pd.Series) -> None:
    on = usrec.fillna(0).astype(int)
    starts = on.index[(on == 1) & (on.shift(1, fill_value=0) == 0)]
    ends = on.index[(on == 1) & (on.shift(-1, fill_value=0) == 0)]
    for s, e in zip(starts, ends, strict=True):
        ax.axvspan(s, e + pd.offsets.MonthEnd(0), color="#c0392b", alpha=0.15, lw=0)


def main() -> int:
    fc = pd.read_csv(RES / "forecasts.csv", index_col=0, parse_dates=True)
    feats = pd.read_csv(RES / "features.csv", index_col=0, parse_dates=True)
    usrec = feats["usrec"].loc[fc.index[0]:]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    for ax, models in zip(axes, (("baseline", "logit"), ("baseline", "gbm")), strict=True):
        shade_recessions(ax, usrec)
        for m in models:
            ax.plot(fc.index, fc[m], color=COLOURS[m], lw=1.1, label=LABELS[m])
        ax.set_ylim(0, 1)
        ax.set_ylabel("P(recession within 12 months)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_title("Out-of-sample probabilities, 1975 onward (NBER recessions shaded)")
    fig.tight_layout()
    fig.savefig(RES / "probabilities.png", dpi=130)
    plt.close(fig)

    cal = pd.read_csv(RES / "calibration.csv", index_col=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls=":")
    keys = {"M1 term spread (baseline)": "baseline", "M2 regularised logistic": "logit",
            "M3 gradient boosting": "gbm"}
    for label, g in cal.groupby(level=0):
        g = g.dropna(subset=["mean_forecast"])
        ax.plot(g["mean_forecast"], g["observed"], marker="o", lw=1.2, label=LABELS[keys[label]],
                color=COLOURS[keys[label]])
    ax.set_xlabel("Mean forecast probability (bin)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration, out of sample")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "calibration.png", dpi=130)
    plt.close(fig)

    contrib = pd.read_csv(RES / "latest_contributions.csv", index_col=0)["log_odds"].drop("intercept")
    contrib = contrib.sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(contrib.index, contrib.to_numpy(), color=["#2e8b57" if v < 0 else "#c0392b" for v in contrib])
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_xlabel("Contribution to log-odds of recession (M2)")
    ax.set_title(f"What drives the latest reading ({fc.index[-1]:%B %Y})")
    fig.tight_layout()
    fig.savefig(RES / "latest_contributions.png", dpi=130)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
