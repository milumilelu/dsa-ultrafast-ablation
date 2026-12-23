"""Analytical ablation laws (Table 2) and multi-start bounded NLLS fitters.

Implements all seven competing analytical models sharing the single-pulse
Gaussian volume skeleton (Eqs. 1-3) plus the asymptotic no-within-pass-compression
limit (L_in -> infinity):
  - LIN : Shallow linear volume conservation (3p)
  - DEF : Paraxial Gaussian beam defocusing (3p)
  - SAT : Rigid exponential saturation ceiling (4p)
  - FLA : Exponential floor-fluence attenuation (4p)
  - SEA : Single-scale efficiency attenuation (4p)
  - INC : Jee multi-pulse threshold incubation + SEA (5p)
  - DSA : Proposed nested dual-scale attenuation (5p)
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from .config import (
    BOUNDS_BASE_HI,
    BOUNDS_BASE_LO,
    D_INF_BOUNDS,
    INCUBATION_S_BOUNDS,
    LENGTH_BOUNDS,
    P_AVG_W,
    TAU_REF_FS,
    W0_UM,
    ZR_UM,
)


def common_kinematics(
    tau_fs: np.ndarray,
    f_khz: np.ndarray,
    v_mm_s: np.ndarray,
    h_um: np.ndarray,
    n_passes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute peak fluence Phi_0 (J/cm^2), single-pass coverage s_1, total coverage s,
    and dimensionless pulse-duration ratio tau / tau_0 (Eqs. 1 and 3)."""
    tau = np.asarray(tau_fs, dtype=float)
    f = np.asarray(f_khz, dtype=float)
    v = np.asarray(v_mm_s, dtype=float)
    h = np.asarray(h_um, dtype=float)
    n_p = np.asarray(n_passes, dtype=float)

    phi0 = 2.0 * P_AVG_W / (math.pi * (W0_UM * 1e-4) ** 2 * np.maximum(f * 1e3, 1e-6))
    s1 = math.pi * (W0_UM ** 2) * f / (4.0 * np.maximum(v, 1e-9) * np.maximum(h, 1e-9))
    s_tot = s1 * n_p
    tau_ratio = np.maximum(tau, 10.0) / TAU_REF_FS
    return phi0, s1, s_tot, tau_ratio


# -----------------------------------------------------------------------------
# Forward Analytical Models
# -----------------------------------------------------------------------------
def eval_lin(p, tau, f, v, h, n_p) -> np.ndarray:
    """LIN (3p): D = X = delta_eff * s * a^2."""
    delta_nm, phi_th0, kappa = p
    phi0, _, s_tot, tau_r = common_kinematics(tau, f, v, h, n_p)
    a = np.maximum(np.log(np.maximum(phi0 / (phi_th0 * tau_r ** kappa), 1.0)), 0.0)
    return (delta_nm * 1e-3) * s_tot * (a ** 2)


def eval_def(p, tau, f, v, h, n_p, n_steps: int = 20) -> np.ndarray:
    """DEF (3p): Paraxial Gaussian defocusing dD/ds = delta_eff * u * [a - ln u]_+^2."""
    delta_nm, phi_th0, kappa = p
    delta_um = delta_nm * 1e-3
    phi0, _, s_tot, tau_r = common_kinematics(tau, f, v, h, n_p)
    a = np.maximum(np.log(np.maximum(phi0 / (phi_th0 * tau_r ** kappa), 1.0)), 0.0)
    depth = np.zeros_like(s_tot, dtype=float)
    ds = s_tot / n_steps
    inv_zr2 = 1.0 / (ZR_UM ** 2)

    def rhs(d_val: np.ndarray) -> np.ndarray:
        u = 1.0 + (d_val ** 2) * inv_zr2
        m = np.maximum(a - np.log(u), 0.0)
        return delta_um * u * (m ** 2)

    for _ in range(n_steps):
        k1 = rhs(depth)
        k2 = rhs(depth + 0.5 * ds * k1)
        k3 = rhs(depth + 0.5 * ds * k2)
        k4 = rhs(depth + ds * k3)
        depth = depth + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return depth


def eval_sat(p, tau, f, v, h, n_p) -> np.ndarray:
    """SAT (4p): Rigid exponential saturation D = D_inf * [1 - exp(-X / D_inf)]."""
    delta_nm, phi_th0, kappa, d_inf = p
    delta_um = delta_nm * 1e-3
    phi0, _, s_tot, tau_r = common_kinematics(tau, f, v, h, n_p)
    a = np.maximum(np.log(np.maximum(phi0 / (phi_th0 * tau_r ** kappa), 1.0)), 0.0)
    x_ideal = delta_um * s_tot * (a ** 2)
    return d_inf * (-np.expm1(-np.minimum(x_ideal / d_inf, 50.0)))


def eval_fla(p, tau, f, v, h, n_p) -> np.ndarray:
    """FLA (4p): Exponential floor-fluence attenuation D = X / (1 + delta_eff * s * a / L_E)."""
    delta_nm, phi_th0, kappa, l_e = p
    delta_um = delta_nm * 1e-3
    phi0, _, s_tot, tau_r = common_kinematics(tau, f, v, h, n_p)
    a = np.maximum(np.log(np.maximum(phi0 / (phi_th0 * tau_r ** kappa), 1.0)), 0.0)
    x_ideal = delta_um * s_tot * (a ** 2)
    return x_ideal / (1.0 + delta_um * s_tot * a / l_e)


def eval_sea(p, tau, f, v, h, n_p) -> Dict[str, np.ndarray]:
    """SEA (4p): Single-scale efficiency attenuation D = L * ln(1 + X / L) (Eq. 8)."""
    delta_nm, phi_th0, kappa, length = p
    delta_um = delta_nm * 1e-3
    phi0, s1, s_tot, tau_r = common_kinematics(tau, f, v, h, n_p)
    a = np.maximum(np.log(np.maximum(phi0 / (phi_th0 * tau_r ** kappa), 1.0)), 0.0)
    q1 = delta_um * s1 * (a ** 2)
    x_ideal = q1 * np.asarray(n_p, dtype=float)
    d_full = length * np.log1p(x_ideal / length)
    d1 = length * np.log1p(q1 / length)
    return {"D": d_full, "d1": d1, "q1": q1, "X": x_ideal, "s": s_tot, "a": a}


def eval_inc(p, tau, f, v, h, n_p) -> np.ndarray:
    """INC (5p): Jee multi-pulse incubation coupled with SEA."""
    delta_nm, phi_th0, kappa, s_inc, length = p
    delta_um = delta_nm * 1e-3
    phi0, _, s_tot, tau_r = common_kinematics(tau, f, v, h, n_p)
    n_eff = np.maximum(s_tot, 1.0)
    phi_th = phi_th0 * (tau_r ** kappa) * (n_eff ** (s_inc - 1.0))
    a = np.maximum(np.log(np.maximum(phi0 / np.maximum(phi_th, 1e-9), 1.0)), 0.0)
    x_ideal = delta_um * s_tot * (a ** 2)
    return length * np.log1p(x_ideal / length)


def eval_dsa(p, tau, f, v, h, n_p) -> Dict[str, np.ndarray]:
    """DSA (5p): Proposed nested dual-scale attenuation law (Eqs. 5 and 7).

    Parameters
    ----------
    p : sequence of 5 floats
        ``[delta_eff (nm), Phi_th0 (J/cm^2), kappa, L_in (um), L_pass (um)]``.
    """
    delta_nm, phi_th0, kappa, l_in, l_pass = p
    delta_um = delta_nm * 1e-3
    phi0, s1, s_tot, tau_r = common_kinematics(tau, f, v, h, n_p)
    a = np.maximum(np.log(np.maximum(phi0 / (phi_th0 * tau_r ** kappa), 1.0)), 0.0)
    q1 = delta_um * s1 * (a ** 2)
    d1 = l_in * np.log1p(q1 / l_in)
    ratio = d1 / l_pass
    n_arr = np.asarray(n_p, dtype=float)
    d_full = np.where(
        ratio < 30.0,
        l_pass * np.log1p(n_arr * np.expm1(np.minimum(ratio, 30.0))),
        d1 + l_pass * np.log(np.maximum(n_arr, 1.0)),
    )
    return {"D": d_full, "d1": d1, "q1": q1, "X": q1 * n_arr, "s": s_tot, "a": a}


def eval_dsa_pass_allocation(
    x_ideal: float | np.ndarray,
    n_passes: float | np.ndarray,
    l_in: float,
    l_pass: float,
) -> np.ndarray:
    """Evaluate DSA depth at fixed cumulative ideal removal X = N_p * q_1 (Eq. 9)."""
    x_arr = np.asarray(x_ideal, dtype=float)
    n_arr = np.asarray(n_passes, dtype=float)
    u = x_arr / (n_arr * l_in)
    r = l_in / l_pass
    return l_pass * np.log1p(n_arr * ((1.0 + u) ** r - 1.0))


def eval_lin_inf_limit(p, tau, f, v, h, n_p) -> np.ndarray:
    """Asymptotic no-within-pass-compression limit (L_in -> inf, d_1 = q_1, finite L_pass)."""
    delta_um, phi_th0, kappa, l_pass = p
    phi0, s1, _, tau_r = common_kinematics(tau, f, v, h, n_p)
    a = np.maximum(np.log(np.maximum(phi0 / (phi_th0 * tau_r ** kappa), 1e-12)), 0.0)
    q1 = delta_um * s1 * (a ** 2)
    z = np.clip(q1 / l_pass, 0.0, 50.0)
    return l_pass * np.log1p(np.asarray(n_p, dtype=float) * np.expm1(z))


# -----------------------------------------------------------------------------
# Bounded Multi-Start Nonlinear Least-Squares Fitters (Eq. 13)
# -----------------------------------------------------------------------------
def fit_lin(tau, f, v, h, n_p, y) -> np.ndarray:
    best = None
    for x0 in [[20.0, 0.5, 0.5], [100.0, 2.0, 0.2], [5.0, 0.15, 0.8]]:
        res = least_squares(
            lambda p: eval_lin(p, tau, f, v, h, n_p) - y,
            x0,
            bounds=(BOUNDS_BASE_LO, BOUNDS_BASE_HI),
            max_nfev=400,
        )
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def fit_def(tau, f, v, h, n_p, y) -> np.ndarray:
    best = None
    for x0 in [[20.0, 0.5, 0.5], [100.0, 2.0, 0.2], [5.0, 0.15, 0.8]]:
        res = least_squares(
            lambda p: eval_def(p, tau, f, v, h, n_p) - y,
            x0,
            bounds=(BOUNDS_BASE_LO, BOUNDS_BASE_HI),
            max_nfev=300,
        )
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def fit_sat(tau, f, v, h, n_p, y) -> np.ndarray:
    starts = [
        [20.0, 0.5, 0.6, 80.0],
        [100.0, 1.5, 0.5, 100.0],
        [60.0, 0.15, 0.7, 150.0],
        [300.0, 0.2, 0.5, 120.0],
    ]
    best = None
    for x0 in starts:
        res = least_squares(
            lambda p: eval_sat(p, tau, f, v, h, n_p) - y,
            x0,
            bounds=((*BOUNDS_BASE_LO, D_INF_BOUNDS[0]), (*BOUNDS_BASE_HI, D_INF_BOUNDS[1])),
            max_nfev=600,
        )
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def fit_fla(tau, f, v, h, n_p, y) -> np.ndarray:
    starts = [
        [20.0, 0.5, 0.5, 15.0],
        [120.0, 2.0, 0.5, 30.0],
        [50.0, 0.15, 0.7, 50.0],
        [300.0, 0.2, 0.5, 40.0],
    ]
    best = None
    for x0 in starts:
        res = least_squares(
            lambda p: eval_fla(p, tau, f, v, h, n_p) - y,
            x0,
            bounds=((*BOUNDS_BASE_LO, LENGTH_BOUNDS[0]), (*BOUNDS_BASE_HI, LENGTH_BOUNDS[1])),
            max_nfev=500,
        )
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def fit_sea(tau, f, v, h, n_p, y) -> np.ndarray:
    starts = [
        [15.0, 1.0, 0.6, 15.0],
        [100.0, 2.0, 0.5, 20.0],
        [60.0, 0.15, 0.7, 40.0],
        [300.0, 0.2, 0.5, 45.0],
    ]
    best = None
    for x0 in starts:
        res = least_squares(
            lambda p: eval_sea(p, tau, f, v, h, n_p)["D"] - y,
            x0,
            bounds=((*BOUNDS_BASE_LO, LENGTH_BOUNDS[0]), (*BOUNDS_BASE_HI, LENGTH_BOUNDS[1])),
            max_nfev=600,
        )
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def fit_inc(tau, f, v, h, n_p, y, p_sea: Optional[np.ndarray] = None) -> np.ndarray:
    if p_sea is None:
        p_sea = fit_sea(tau, f, v, h, n_p, y)
    starts = [
        [p_sea[0], p_sea[1], p_sea[2], 0.99, p_sea[3]],
        [p_sea[0], max(0.2, p_sea[1]), p_sea[2], 0.85, p_sea[3]],
        [p_sea[0] * 0.7, max(1.0, p_sea[1] * 2.0), p_sea[2], 0.75, p_sea[3] * 1.1],
        [50.0, 2.0, 0.6, 0.80, 25.0],
    ]
    best = None
    for x0 in starts:
        res = least_squares(
            lambda p: eval_inc(p, tau, f, v, h, n_p) - y,
            x0,
            bounds=(
                (*BOUNDS_BASE_LO, INCUBATION_S_BOUNDS[0], LENGTH_BOUNDS[0]),
                (*BOUNDS_BASE_HI, INCUBATION_S_BOUNDS[1], LENGTH_BOUNDS[1]),
            ),
            max_nfev=800,
        )
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def fit_dsa(tau, f, v, h, n_p, y, p_sea: Optional[np.ndarray] = None) -> np.ndarray:
    if p_sea is None:
        p_sea = fit_sea(tau, f, v, h, n_p, y)
    starts = [
        [p_sea[0], p_sea[1], p_sea[2], p_sea[3], p_sea[3]],
        [p_sea[0], p_sea[1], p_sea[2], max(1.5, p_sea[3] * 0.5), min(450.0, p_sea[3] * 2.5)],
        [p_sea[0] * 0.8, max(0.11, p_sea[1] * 0.5), p_sea[2], max(1.5, p_sea[3] * 0.4), min(450.0, p_sea[3] * 4.0)],
        [p_sea[0], p_sea[1], p_sea[2], min(450.0, p_sea[3] * 2.0), max(1.5, p_sea[3] * 0.5)],
    ]
    best = None
    for x0 in starts:
        res = least_squares(
            lambda p: eval_dsa(p, tau, f, v, h, n_p)["D"] - y,
            x0,
            bounds=(
                (*BOUNDS_BASE_LO, LENGTH_BOUNDS[0], LENGTH_BOUNDS[0]),
                (*BOUNDS_BASE_HI, LENGTH_BOUNDS[1], LENGTH_BOUNDS[1]),
            ),
            max_nfev=800,
        )
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def fit_lin_inf_limit(tau, f, v, h, n_p, y) -> np.ndarray:
    lb = np.array([1e-4, 0.1, -0.3, 1.0])
    ub = np.array([2.0, 100.0, 0.9, 500.0])
    inits = [
        [0.08, 0.5, 0.3, 30.0],
        [0.35, 0.15, 0.5, 60.0],
        [0.02, 1.0, 0.6, 20.0],
    ]
    best = None
    for x0 in inits:
        res = least_squares(
            lambda p: eval_lin_inf_limit(p, tau, f, v, h, n_p) - y,
            np.clip(x0, lb + 1e-6, ub - 1e-6),
            bounds=(lb, ub),
            max_nfev=2000,
        )
        if best is None or res.cost < best.cost:
            best = res
    return best.x
