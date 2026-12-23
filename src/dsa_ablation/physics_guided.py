"""Feature representations and probabilistic/ensemble regressors (Section 2.2)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import LassoCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_feature_matrix(
    mode: str,
    tau_fs,
    f_khz,
    v_mm_s,
    h_um,
    n_passes,
    sea_out: Optional[Dict[str, np.ndarray]] = None,
    dsa_out: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """Construct feature matrix for raw, engineered, log-linearized, or physics-guided models.

    Primary representation ``"PG_DSA"`` matches Eq. (12) of the manuscript:
        x_PG = [D_DSA, ln(1 + D_DSA), ln(tau), ln(1 + f), ln(v), 1/h, N_p].
    """
    tau = np.asarray(tau_fs, dtype=float)
    f = np.asarray(f_khz, dtype=float)
    v = np.asarray(v_mm_s, dtype=float)
    h = np.asarray(h_um, dtype=float)
    n_p = np.asarray(n_passes, dtype=float)

    log_tau = np.log(np.maximum(tau, 1.0))
    log1p_f = np.log1p(np.maximum(f, 0.0))
    log_v = np.log(np.maximum(v, 1e-6))
    inv_h = 1.0 / np.maximum(h, 1e-9)
    z_log = np.column_stack([log_tau, log1p_f, log_v, inv_h, n_p])

    if mode == "Raw":
        return np.column_stack([tau, f, v, h, n_p])
    if mode == "Eng":
        return np.column_stack([
            tau, f, v, h, n_p,
            f / np.maximum(v, 1e-6),
            n_p / np.maximum(h, 1e-6),
            inv_h,
            log1p_f,
            np.log1p(np.maximum(v, 0.0)),
            np.log1p(1.0 / np.maximum(v, 1e-6)),
        ])
    if mode == "SparseSR":
        base = np.column_stack([tau, f, v, h, n_p])
        logs = np.column_stack([log_tau, log1p_f, np.log1p(v), np.log1p(h), np.log1p(n_p)])
        sqrts = np.sqrt(np.maximum(base, 0.0))
        invs = np.column_stack([1.0 / np.maximum(v, 1e-6), inv_h, f / np.maximum(v, 1e-6), n_p / np.maximum(h, 1e-6)])
        pairs = [logs[:, i] * logs[:, j] for i in range(5) for j in range(i + 1, 5)]
        return np.column_stack([base, logs, sqrts, invs, np.column_stack(pairs)])
    if mode == "Log":
        return z_log
    if mode == "Geom":
        s_tot = sea_out["s"]
        return np.column_stack([s_tot, np.log1p(np.maximum(s_tot, 0.0)), z_log])
    if mode == "PG_LIN":
        x_ideal = sea_out["X"]
        return np.column_stack([x_ideal, np.log1p(np.maximum(x_ideal, 0.0)), z_log])
    if mode == "PG_SEA":
        d_sea = sea_out["D"]
        return np.column_stack([d_sea, np.log1p(np.maximum(d_sea, 0.0)), z_log])
    if mode == "PG_DSA":
        d_dsa = dsa_out["D"]
        return np.column_stack([d_dsa, np.log1p(np.maximum(d_dsa, 0.0)), z_log])
    if mode == "PG_DSA_NoFreqTau":
        d_dsa = dsa_out["D"]
        return np.column_stack([d_dsa, np.log1p(np.maximum(d_dsa, 0.0)), log_v, inv_h, n_p])
    raise ValueError(f"Unknown feature mode: {mode}")


def make_regressor(name: str, n_features: int, seed: int = 42, gpr_restarts: int = 3):
    """Instantiate ARD-RBF Gaussian process or benchmark regression model."""
    if name == "GPR":
        kernel = (
            ConstantKernel(1.0, (1e-2, 1e3))
            * RBF(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e3))
            + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e2))
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("gpr", GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                n_restarts_optimizer=gpr_restarts,
                random_state=seed,
            )),
        ])
    if name == "GBDT":
        return GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=3,
            subsample=0.85,
            random_state=seed,
        )
    if name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "MLP":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=800, random_state=seed)),
        ])
    if name == "SparseSR":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("lasso", LassoCV(cv=5, max_iter=5000, random_state=seed)),
        ])
    raise ValueError(f"Unknown regressor: {name}")
