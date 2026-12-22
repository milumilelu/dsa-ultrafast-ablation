"""Tier 1: Standalone analytical model benchmarks (Tables 3, 4, A.1, and A.6).

Reproduces:
  1. Seven competing analytical laws (LIN, DEF, SAT, FLA, INC, SEA, DSA) on
     the 154-pocket held-out pass-count series (30 series: ZrO2 80 + AlSiC 74)
     with series-clustered paired bootstrap tests against DSA (Table 3).
  2. Standalone 5-fold x 5-repeat CV across Diamond, ZrO2, and AlSiC (Table 3).
  3. 25-fold calibrated DSA and SEA parameters, fold-wise CVs, bound-hit rates,
     median L_pass/L_in, and median q_1/L_in (Table 4 and Table A.1).
  4. Asymptotic no-within-pass-compression limit (L_in -> inf, d_1 = q_1) CV
     audit (Table A.6).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dsa_ablation.analytical_models import (
    common_kinematics,
    eval_def,
    eval_dsa,
    eval_fla,
    eval_inc,
    eval_lin,
    eval_lin_inf_limit,
    eval_sat,
    eval_sea,
    fit_def,
    fit_dsa,
    fit_fla,
    fit_inc,
    fit_lin,
    fit_lin_inf_limit,
    fit_sat,
    fit_sea,
)
from dsa_ablation.config import CV_SEEDS, MATERIALS, N_FOLDS, OUTPUT_DIR, W0_UM
from dsa_ablation.data_loader import load_datasets
from dsa_ablation.metrics import mae, paired_bootstrap_ci, r2, rmse

LAWS = ("LIN", "DEF", "SAT", "FLA", "INC", "SEA", "DSA")


def _extract_arrays(df: pd.DataFrame):
    return [df[c].values.astype(float) for c in ("tau_fs", "f_kHz", "v_mm_s", "h_um", "N", "depth_um")]


def run_tier1(output_dir: Path = OUTPUT_DIR) -> None:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    mats, _ = load_datasets()

    # ------------------------------------------------------------------
    # 1. Standalone 5-fold x 5-repeat CV (all 7 laws + L_in -> inf limit)
    # ------------------------------------------------------------------
    cv_rows = []
    param_rows = []
    lin_inf_rows = []

    for mat in MATERIALS:
        df = mats[mat]
        tau, f, v, h, n_p, y = _extract_arrays(df)
        preds = {law: np.zeros((len(CV_SEEDS), len(y))) for law in (*LAWS, "LIN_INF")}
        sea_ps, dsa_ps, inc_s_vals = [], [], []

        for ri, seed in enumerate(CV_SEEDS):
            kf = KFold(N_FOLDS, shuffle=True, random_state=seed)
            for tr, te in kf.split(y):
                p_lin = fit_lin(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
                p_def = fit_def(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
                p_sat = fit_sat(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
                p_fla = fit_fla(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
                p_sea = fit_sea(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
                p_inc = fit_inc(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr], p_sea=p_sea)
                p_dsa = fit_dsa(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr], p_sea=p_sea)
                p_inf = fit_lin_inf_limit(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])

                preds["LIN"][ri, te] = eval_lin(p_lin, tau[te], f[te], v[te], h[te], n_p[te])
                preds["DEF"][ri, te] = eval_def(p_def, tau[te], f[te], v[te], h[te], n_p[te])
                preds["SAT"][ri, te] = eval_sat(p_sat, tau[te], f[te], v[te], h[te], n_p[te])
                preds["FLA"][ri, te] = eval_fla(p_fla, tau[te], f[te], v[te], h[te], n_p[te])
                preds["INC"][ri, te] = eval_inc(p_inc, tau[te], f[te], v[te], h[te], n_p[te])
                preds["SEA"][ri, te] = eval_sea(p_sea, tau[te], f[te], v[te], h[te], n_p[te])["D"]
                preds["DSA"][ri, te] = eval_dsa(p_dsa, tau[te], f[te], v[te], h[te], n_p[te])["D"]
                preds["LIN_INF"][ri, te] = eval_lin_inf_limit(p_inf, tau[te], f[te], v[te], h[te], n_p[te])

                sea_ps.append(p_sea)
                dsa_ps.append(p_dsa)
                inc_s_vals.append(p_inc[3])

        for law in LAWS:
            p_avg = preds[law].mean(axis=0)
            rep_rmses = [rmse(y, preds[law][ri]) for ri in range(len(CV_SEEDS))]
            cv_rows.append({
                "material": mat,
                "n": len(y),
                "law": law,
                "oof_rmse_um": rmse(y, p_avg),
                "oof_mae_um": mae(y, p_avg),
                "oof_r2": r2(y, p_avg),
                "rep_rmse_mean_um": float(np.mean(rep_rmses)),
                "rep_rmse_sd_um": float(np.std(rep_rmses, ddof=1)),
            })

        p_inf_avg = preds["LIN_INF"].mean(axis=0)
        lin_inf_rows.append({
            "material": mat,
            "n": len(y),
            "lin_inf_oof_rmse_um": rmse(y, p_inf_avg),
            "lin_inf_oof_r2": r2(y, p_inf_avg),
            "inc_S_mean": float(np.mean(inc_s_vals)),
        })

        # Parameter summary (Table 4 & Table A.1)
        for tag, arr, names, lo_b, hi_b in (
            ("SEA", np.asarray(sea_ps), ["delta_nm", "phi_th0_Jcm2", "kappa", "L_um"],
             [0.1, 0.1, -0.3, 1.0], [2000.0, 100.0, 0.9, 500.0]),
            ("DSA", np.asarray(dsa_ps), ["delta_nm", "phi_th0_Jcm2", "kappa", "L_in_um", "L_pass_um"],
             [0.1, 0.1, -0.3, 1.0, 1.0], [2000.0, 100.0, 0.9, 500.0, 500.0]),
        ):
            rec = {"material": mat, "n": len(y), "model": tag}
            for j, pn in enumerate(names):
                vals = arr[:, j]
                rec[f"{pn}_mean"] = float(np.mean(vals))
                rec[f"{pn}_cv_pct"] = float(100.0 * np.std(vals, ddof=1) / max(abs(np.mean(vals)), 1e-12))
                hit_lo = float(np.mean(np.isclose(vals, lo_b[j], rtol=1e-3, atol=1e-3)) * 100.0)
                hit_hi = float(np.mean(np.isclose(vals, hi_b[j], rtol=1e-3, atol=1e-3)) * 100.0)
                rec[f"{pn}_hit_bound_pct"] = hit_lo + hit_hi
            if tag == "DSA":
                rec["L_pass_over_L_in_med"] = float(np.median(arr[:, 4] / np.maximum(arr[:, 3], 1e-9)))
                # Median q_1 / L_in and effective crater diameter 2*r_th using mean calibrated DSA params
                mean_p = np.mean(arr, axis=0)
                dsa_all = eval_dsa(mean_p, tau, f, v, h, n_p)
                rec["q1_over_L_in_med"] = float(np.median(dsa_all["q1"] / mean_p[3]))
                rth_diam = 2.0 * W0_UM * np.sqrt(dsa_all["a"] / 2.0)
                rec["two_r_th_min_um"] = float(np.min(rth_diam))
                rec["two_r_th_max_um"] = float(np.max(rth_diam))
            param_rows.append(rec)

    # ------------------------------------------------------------------
    # 2. Held-out 154-pocket pass-count series (ZrO2 80 + AlSiC 74; Table 3)
    # ------------------------------------------------------------------
    series_rows = []
    pooled = {scope: {"y": [], "cl": [], **{law: [] for law in LAWS}} for scope in ("disjoint_design", "all_design")}

    for mat in ("ZrO2", "AlSiC"):
        df = mats[mat]
        tr_all = (df["block"] == "design").values
        te = (df["block"] == "ladder").values
        series_conds = set(df.loc[te, "cond_id"].unique())
        tr_disj = tr_all & (~df["cond_id"].isin(series_conds).values)

        tau, f, v, h, n_p, y = _extract_arrays(df)
        cl_te = (mat + "_" + df.loc[te, "cond_id"].astype(str)).values

        for scope, tr_mask in (("disjoint_design", tr_disj), ("all_design", tr_all)):
            p_lin = fit_lin(tau[tr_mask], f[tr_mask], v[tr_mask], h[tr_mask], n_p[tr_mask], y[tr_mask])
            p_def = fit_def(tau[tr_mask], f[tr_mask], v[tr_mask], h[tr_mask], n_p[tr_mask], y[tr_mask])
            p_sat = fit_sat(tau[tr_mask], f[tr_mask], v[tr_mask], h[tr_mask], n_p[tr_mask], y[tr_mask])
            p_fla = fit_fla(tau[tr_mask], f[tr_mask], v[tr_mask], h[tr_mask], n_p[tr_mask], y[tr_mask])
            p_sea = fit_sea(tau[tr_mask], f[tr_mask], v[tr_mask], h[tr_mask], n_p[tr_mask], y[tr_mask])
            p_inc = fit_inc(tau[tr_mask], f[tr_mask], v[tr_mask], h[tr_mask], n_p[tr_mask], y[tr_mask], p_sea=p_sea)
            p_dsa = fit_dsa(tau[tr_mask], f[tr_mask], v[tr_mask], h[tr_mask], n_p[tr_mask], y[tr_mask], p_sea=p_sea)

            pdict = {
                "LIN": eval_lin(p_lin, tau[te], f[te], v[te], h[te], n_p[te]),
                "DEF": eval_def(p_def, tau[te], f[te], v[te], h[te], n_p[te]),
                "SAT": eval_sat(p_sat, tau[te], f[te], v[te], h[te], n_p[te]),
                "FLA": eval_fla(p_fla, tau[te], f[te], v[te], h[te], n_p[te]),
                "INC": eval_inc(p_inc, tau[te], f[te], v[te], h[te], n_p[te]),
                "SEA": eval_sea(p_sea, tau[te], f[te], v[te], h[te], n_p[te])["D"],
                "DSA": eval_dsa(p_dsa, tau[te], f[te], v[te], h[te], n_p[te])["D"],
            }
            pooled[scope]["y"].append(y[te])
            pooled[scope]["cl"].append(cl_te)
            for law, yp in pdict.items():
                pooled[scope][law].append(yp)
                diff, lo, hi, pb, _ = paired_bootstrap_ci(y[te], pdict["DSA"], yp, clusters=cl_te)
                series_rows.append({
                    "material": mat,
                    "train_scope": scope,
                    "n_train": int(tr_mask.sum()),
                    "n_test": int(te.sum()),
                    "law": law,
                    "rmse_um": rmse(y[te], yp),
                    "mae_um": mae(y[te], yp),
                    "r2": r2(y[te], yp),
                    "dsa_minus_law_um": diff,
                    "ci95_lo_um": lo,
                    "ci95_hi_um": hi,
                    "p_boot_vs_dsa": pb,
                })

    for scope in ("disjoint_design", "all_design"):
        py = np.concatenate(pooled[scope]["y"])
        pcl = np.concatenate(pooled[scope]["cl"])
        p_dsa = np.concatenate(pooled[scope]["DSA"])
        n_tr_tot = sum(
            r["n_train"] for r in series_rows
            if r["train_scope"] == scope and r["law"] == "DSA" and r["material"] in ("ZrO2", "AlSiC")
        )
        for law in LAWS:
            yp = np.concatenate(pooled[scope][law])
            diff, lo, hi, pb, _ = paired_bootstrap_ci(py, p_dsa, yp, clusters=pcl)
            series_rows.append({
                "material": "Pooled_154",
                "train_scope": scope,
                "n_train": int(n_tr_tot),
                "n_test": len(py),
                "law": law,
                "rmse_um": rmse(py, yp),
                "mae_um": mae(py, yp),
                "r2": r2(py, yp),
                "dsa_minus_law_um": diff,
                "ci95_lo_um": lo,
                "ci95_hi_um": hi,
                "p_boot_vs_dsa": pb,
            })

    pd.DataFrame(cv_rows).to_csv(output_dir / "tier1_analytical_cv.csv", index=False)
    pd.DataFrame(param_rows).to_csv(output_dir / "tier1_parameters_25fold.csv", index=False)
    pd.DataFrame(series_rows).to_csv(output_dir / "tier1_heldout_series_154.csv", index=False)
    pd.DataFrame(lin_inf_rows).to_csv(output_dir / "tier1_lin_inf_limit.csv", index=False)

    print(f"[Tier 1] Completed in {time.time() - t0:.1f}s -> {output_dir}")


if __name__ == "__main__":
    run_tier1()
