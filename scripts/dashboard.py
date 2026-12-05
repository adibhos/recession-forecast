"""Static, self-contained HTML dashboard of the latest recession probabilities (reads docs/results/).

Writes docs/dashboard.html: no server, no JavaScript, charts embedded as images. Re-run after
``scripts/run_study.py`` and ``scripts/charts.py`` to refresh it.
"""

from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

import pandas as pd

RES = Path("docs/results")
OUT = Path("docs/dashboard.html")
NAMES = {"term": "Term spread (10y − 3m)", "credit": "Credit spread (Baa − 10y)",
         "ff_change": "Fed funds, 12-month change", "stocks": "S&P 500, 12-month return",
         "sahm": "Unemployment (Sahm gap)", "payrolls": "Payrolls, 6-month growth",
         "indpro": "Industrial production, 6-month growth", "permits": "Housing permits, 12-month growth"}


def img(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img alt="{html.escape(path.stem)}" src="data:image/png;base64,{data}">'


def main() -> int:
    s = json.loads((RES / "summary.json").read_text())
    feats = pd.read_csv(RES / "features.csv", index_col=0, parse_dates=True)
    contrib = pd.read_csv(RES / "latest_contributions.csv", index_col=0)["log_odds"]
    latest = pd.Timestamp(s["latest_month"])
    row = feats.loc[latest]
    probs = "".join(f"<tr><td>{html.escape(k)}</td><td class=num>{v:.0%}</td></tr>"
                    for k, v in s["latest_probabilities"].items())
    drivers = "".join(
        f"<tr><td>{html.escape(NAMES[k])}</td><td class=num>{row[k]:.3g}</td><td class=num>{contrib[k]:+.2f}</td></tr>"
        for k in contrib.drop("intercept").abs().sort_values(ascending=False).index)
    verdicts = "".join(f"<li>{html.escape(k)}: <b>{'beats' if v['beats_the_yield_curve'] else 'does not beat'}</b> "
                       f"the term-spread model (pre-registered test)</li>" for k, v in s["verdicts"].items())
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>US recession probability</title>
<style>
body {{ font-family: Georgia, serif; max-width: 980px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
h1 {{ font-size: 1.6rem; margin-bottom: .2rem; }} .sub {{ color: #666; margin-top: 0; }}
table {{ border-collapse: collapse; margin: .6rem 0 1.2rem; }} td, th {{ padding: .25rem .8rem;
border-bottom: 1px solid #ddd; text-align: left; }} .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }} img {{ max-width: 100%; }}
.note {{ font-size: .85rem; color: #555; }}
</style></head><body>
<h1>Probability of a US recession within 12 months</h1>
<p class=sub>Forecast made with data to the end of {latest:%B %Y}. Models trained only on months whose outcome was known
at the time (24-month label lag). Source: <code>docs/results/summary.json</code>.</p>
<div class=grid><div><h2>Latest probabilities</h2><table><tr><th>Model</th><th class=num>P</th></tr>{probs}</table>
<h2>Out-of-sample verdicts</h2><ul>{verdicts}</ul></div>
<div><h2>What drives the regularised logistic model</h2>
<table><tr><th>Indicator</th><th class=num>Value</th><th class=num>Log-odds</th></tr>{drivers}</table>
<p class=note>Contribution = coefficient × standardised value; positive pushes the probability up.
Intercept {contrib['intercept']:+.2f}.</p></div></div>
{img(RES / "probabilities.png")}
<div class=grid><div>{img(RES / "calibration.png")}</div><div>{img(RES / "latest_contributions.png")}</div></div>
<p class=note>Revised (not real-time) macro data; the financial-only model is the check on that. A research exercise,
not investment advice. Method and limits: <code>docs/results.md</code>.</p>
</body></html>
"""
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
