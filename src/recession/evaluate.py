"""Scores, calibration and the moving-block bootstrap of loss differences."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .models import log_loss


def scores(y: np.ndarray, p: np.ndarray, p_clim: np.ndarray) -> dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    brier = float(((p - y) ** 2).mean())
    brier_clim = float(((np.asarray(p_clim, float) - y) ** 2).mean())
    return {"brier": brier, "log_loss": float(log_loss(y, p).mean()),
            "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "brier_skill": 1.0 - brier / brier_clim if brier_clim > 0 else float("nan"),
            "mean_prob": float(p.mean()), "base_rate": float(y.mean())}


def calibration(y: np.ndarray, p: np.ndarray, edges=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    """Observed frequency against mean forecast in five probability bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        m = b == i
        rows.append({"bin": f"[{edges[i]:.2f}, {edges[i + 1]:.2f})", "months": int(m.sum()),
                     "mean_forecast": float(p[m].mean()) if m.any() else np.nan,
                     "observed": float(y[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def block_bootstrap_mean(d: np.ndarray, block: int = 24, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Means of moving-block bootstrap resamples (blocks of ``block`` consecutive months, random starts)."""
    d = np.asarray(d, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    return d[idx].mean(axis=1)


def compare(y: np.ndarray, p: np.ndarray, p_base: np.ndarray, block: int = 24, n_boot: int = 2000,
            seed: int = 0) -> dict[str, float]:
    """Challenger minus baseline: mean Brier and log-loss differences with 90% block-bootstrap intervals."""
    y = np.asarray(y, float)
    out = {}
    for name, f in (("brier", lambda q: (np.asarray(q, float) - y) ** 2), ("log_loss", lambda q: log_loss(y, q))):
        d = f(p) - f(p_base)
        boot = block_bootstrap_mean(d, block, n_boot, seed)
        out[f"{name}_diff"] = float(d.mean())
        out[f"{name}_lo90"], out[f"{name}_hi90"] = (float(v) for v in np.quantile(boot, [0.05, 0.95]))
    return out
