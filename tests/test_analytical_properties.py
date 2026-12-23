"""Unit tests for the exact mathematical properties of DSA (Section 2.1)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dsa_ablation.analytical_models import (
    eval_dsa,
    eval_dsa_pass_allocation,
    eval_lin,
    eval_lin_inf_limit,
    eval_sea,
)


def test_dsa_strictly_nests_sea_when_scales_coincide():
    """Property 1: When L_in == L_pass == L, DSA reduces identically to SEA (Eq. 8)."""
    tau = np.array([223.0, 500.0, 1000.0, 2000.0, 4000.0])
    f = np.array([2.0, 10.0, 20.0, 40.0, 200.0])
    v = np.array([0.2, 5.0, 10.0, 25.0, 150.0])
    h = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    n_p = np.array([1.0, 2.0, 4.0, 6.0, 10.0])

    p_sea = [85.0, 0.35, 0.65, 22.5]
    p_dsa = [85.0, 0.35, 0.65, 22.5, 22.5]

    d_sea = eval_sea(p_sea, tau, f, v, h, n_p)["D"]
    d_dsa = eval_dsa(p_dsa, tau, f, v, h, n_p)["D"]
    np.testing.assert_allclose(d_dsa, d_sea, rtol=1e-12, atol=1e-12)


def test_dsa_shallow_limit_recovers_linear_conservation():
    """Property 1 (shallow limit): For X << L_in, L_pass, DSA approaches LIN."""
    p_lin = [50.0, 0.5, 0.5]
    p_dsa = [50.0, 0.5, 0.5, 1e6, 1e6]
    d_lin = eval_lin(p_lin, [1000.0], [20.0], [10.0], [5.0], [3.0])
    d_dsa = eval_dsa(p_dsa, [1000.0], [20.0], [10.0], [5.0], [3.0])["D"]
    np.testing.assert_allclose(d_dsa, d_lin, rtol=1e-4)


def test_pass_allocation_theorem_direction():
    """Property 2 (Eq. 9): At fixed X > 0, depth increases with N_p iff L_pass > L_in."""
    n_grid = np.array([1.0, 2.0, 4.0, 8.0])
    x_fixed = 40.0

    # L_pass > L_in => strictly increasing with N_p
    d_inc = eval_dsa_pass_allocation(x_fixed, n_grid, l_in=10.0, l_pass=30.0)
    assert np.all(np.diff(d_inc) > 0.0)

    # L_pass == L_in => strictly invariant
    d_eq = eval_dsa_pass_allocation(x_fixed, n_grid, l_in=10.0, l_pass=10.0)
    np.testing.assert_allclose(d_eq, d_eq[0], rtol=1e-12)

    # L_pass < L_in => strictly decreasing with N_p
    d_dec = eval_dsa_pass_allocation(x_fixed, n_grid, l_in=30.0, l_pass=10.0)
    assert np.all(np.diff(d_dec) < 0.0)


def test_pass_allocation_exact_endpoints():
    """Property 2 (Eq. 10): Fixed-X endpoints equal F(X, L_in) at N_p=1 and F(X, L_pass) as N_p->inf."""
    x_fixed = 45.0
    for l_in, l_pass in [(8.0, 32.0), (20.0, 20.0), (35.0, 12.0)]:
        f_in = l_in * np.log1p(x_fixed / l_in)
        f_pass = l_pass * np.log1p(x_fixed / l_pass)
        d_1 = eval_dsa_pass_allocation(x_fixed, 1.0, l_in=l_in, l_pass=l_pass)
        d_inf = eval_dsa_pass_allocation(x_fixed, 1e8, l_in=l_in, l_pass=l_pass)
        np.testing.assert_allclose(d_1, f_in, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(d_inf, f_pass, rtol=1e-6, atol=1e-6)
        n_grid = np.array([1.0, 2.0, 5.0, 20.0, 100.0, 1e5])
        d_seq = eval_dsa_pass_allocation(x_fixed, n_grid, l_in=l_in, l_pass=l_pass)
        span = abs(f_pass - f_in)
        assert np.all(np.abs(d_seq - f_in) <= span + 1e-10)


def test_asymptotic_lin_infinity_limit():
    """Property 3: Large L_in approaches the no-within-pass-compression limit (d_1 = q_1)."""
    tau, f, v, h, n_p = [1000.0], [40.0], [15.0], [8.0], [5.0]
    d_dsa = eval_dsa([80.0, 0.3, 0.5, 1e7, 25.0], tau, f, v, h, n_p)["D"]
    d_lim = eval_lin_inf_limit([0.080, 0.3, 0.5, 25.0], tau, f, v, h, n_p)
    np.testing.assert_allclose(d_dsa, d_lim, rtol=1e-5)


def test_strict_concavity_and_vh_invariance():
    """Property 4 (Eq. 11): DSA is strictly concave in N_p and depends on (v, h) only via v*h."""
    p = [86.3, 0.12, 0.90, 6.01, 39.03]
    n_grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    d_seq = eval_dsa(p, np.full_like(n_grid, 1000.0), np.full_like(n_grid, 40.0),
                     np.full_like(n_grid, 15.0), np.full_like(n_grid, 10.0), n_grid)["D"]
    second_diffs = np.diff(d_seq, n=2)
    assert np.all(second_diffs < 0.0), "DSA must be strictly concave in pass count for d_1 > 0."

    # Matched v*h = 150 um*mm/s: (v=15, h=10) vs (v=25, h=6)
    d_path1 = eval_dsa(p, [1000.0], [40.0], [15.0], [10.0], [4.0])["D"]
    d_path2 = eval_dsa(p, [1000.0], [40.0], [25.0], [6.0], [4.0])["D"]
    np.testing.assert_allclose(d_path1, d_path2, rtol=1e-12, atol=1e-12)
