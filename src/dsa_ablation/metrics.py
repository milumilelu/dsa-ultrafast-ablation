"""Error metrics and paired statistical tests (bootstrap CI and Wilcoxon)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon

from .config import N_BOOTSTRAP


def rmse(y_true, y_pred) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true, y_pred) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))


def r2(y_true, y_pred) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = max(float(np.sum((yt - np.mean(yt)) ** 2)), 1e-12)
    return float(1.0 - np.sum((yt - yp) ** 2) / denom)


def paired_bootstrap_ci(
    y_true,
    pred_a,
    pred_b,
    clusters: Optional[np.ndarray] = None,
    n_boot: int = N_BOOTSTRAP,
    seed: int = 42,
) -> Tuple[float, float, float, float, float]:
    """Paired bootstrap CI for RMSE(a) - RMSE(b) plus two-sided Wilcoxon p-value.

    Negative delta_rmse favors model A over model B. When ``clusters`` is given,
    resampling is performed at the pass-count series level.
    """
    yt = np.asarray(y_true, dtype=float)
    ea2 = (yt - np.asarray(pred_a, dtype=float)) ** 2
    eb2 = (yt - np.asarray(pred_b, dtype=float)) ** 2
    diff_obs = math.sqrt(float(np.mean(ea2))) - math.sqrt(float(np.mean(eb2)))
    rng = np.random.default_rng(seed)

    if clusters is None:
        n = len(yt)
        idx = rng.integers(0, n, size=(n_boot, n))
        diffs = np.sqrt(np.mean(ea2[idx], axis=1)) - np.sqrt(np.mean(eb2[idx], axis=1))
    else:
        cl = np.asarray(clusters)
        uniq = np.unique(cl)
        groups = [np.where(cl == u)[0] for u in uniq]
        ng = len(groups)
        diffs = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            pick = rng.integers(0, ng, size=ng)
            idx = np.concatenate([groups[i] for i in pick])
            diffs[b] = math.sqrt(float(np.mean(ea2[idx]))) - math.sqrt(float(np.mean(eb2[idx])))

    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    if np.allclose(diffs, 0.0):
        p_boot = float("nan")
    else:
        p_boot = 2.0 * min(float(np.mean(diffs >= 0.0)), float(np.mean(diffs <= 0.0)))
    try:
        _, p_wilc = wilcoxon(np.abs(yt - np.asarray(pred_a, dtype=float)), np.abs(yt - np.asarray(pred_b, dtype=float)))
    except Exception:
        p_wilc = float("nan")
    return diff_obs, ci_lo, ci_hi, p_boot, float(p_wilc)
