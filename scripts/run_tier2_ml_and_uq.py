"""Tier 2: Physics-guided prediction, generalization, and UQ (Tables 5, A.2-A.6).

Reproduces:
  1. Complete 5-fold x 5-repeat CV across all benchmark representations and
     model families + paired bootstrap & Wilcoxon tests (Tables 5, A.2, A.3).
  2. Condition-grouped five-fold holdout (GroupKFold) on ZrO2 and AlSiC (Table 5).
  3. Pass-1 (N_p = 1) vs. multi-pass (N_p >= 2) OOF RMSE decomposition (Table A.6).
  4. Small-sample learning curves (n_train = 15..38 on Diamond; 15 on ZrO2/AlSiC)
     and strictly interior leave-one-pulse-duration-out holdouts (Fig. 7, Sec. 4.4).
  5. Matched-area-scan-rate ZrO2 multi-path GroupKFold case study (Fig. 5, Sec. 4.2).
  6. Scarce-sample diamond stratified residuals, strictly out-of-fold (M = 5)
     95% PI empirical coverage (both M-1 and exact finite-mixture M divisors),
     and 25-model forecasts for the 8 unmeasured pockets (Tables A.4, A.5, Fig. 8, Fig. A.2).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dsa_ablation.analytical_models import eval_dsa, eval_inc, eval_sea, fit_dsa, fit_inc, fit_sea
from dsa_ablation.config import CV_SEEDS, MATERIALS, N_FOLDS, OUTPUT_DIR
from dsa_ablation.data_loader import load_datasets
from dsa_ablation.metrics import mae, paired_bootstrap_ci, r2, rmse
from dsa_ablation.physics_guided import build_feature_matrix, make_regressor

MODEL_SPECS = [
    ("SEA (standalone)", None, None),
    ("INC (standalone)", None, None),
    ("DSA (standalone)", None, None),
    ("GPR (Raw)", "Raw", "GPR"),
    ("GBDT (Raw)", "Raw", "GBDT"),
    ("MLP (Raw)", "Raw", "MLP"),
    ("GPR (Eng)", "Eng", "GPR"),
    ("GBDT (Eng)", "Eng", "GBDT"),
    ("Sparse-SR", "SparseSR", "SparseSR"),
    ("GPR (Log)", "Log", "GPR"),
    ("GPR (Geom)", "Geom", "GPR"),
    ("PG-GPR (LIN)", "PG_LIN", "GPR"),
    ("PG-GPR (SEA)", "PG_SEA", "GPR"),
    ("PG-GPR (DSA)", "PG_DSA", "GPR"),
    ("PG-GBDT (DSA)", "PG_DSA", "GBDT"),
    ("PG-ET (DSA)", "PG_DSA", "ExtraTrees"),
    ("PG-GPR (DSA, no f/tau)", "PG_DSA_NoFreqTau", "GPR"),
    ("Res-GPR (DSA)", "Log", "RES_DSA_GPR"),
    ("Res-GBDT (DSA)", "Log", "RES_DSA_GBDT"),
]


def _extract_arrays(df: pd.DataFrame):
    return [df[c].values.astype(float) for c in ("tau_fs", "f_kHz", "v_mm_s", "h_um", "N", "depth_um")]


def run_tier2(output_dir: Path = OUTPUT_DIR) -> None:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    mats, dm_unmeasured = load_datasets()

    # ------------------------------------------------------------------
    # 1. Full 19-scheme 5-fold x 5-repeat CV + paired tests + Pass-1 split
    # ------------------------------------------------------------------
    summary_rows = []
    sig_rows = []
    pass1_rows = []
    strat_rows = []

    dm_models_25 = []
    dm_oof_mu = np.zeros((len(CV_SEEDS), len(mats["Diamond"])))
    dm_oof_sd = np.zeros((len(CV_SEEDS), len(mats["Diamond"])))

    for mat in MATERIALS:
        tm0 = time.time()
        df = mats[mat]
        tau, f, v, h, n_p, y = _extract_arrays(df)
        oofs = {m[0]: np.zeros((len(CV_SEEDS), len(y))) for m in MODEL_SPECS}

        for ri, seed in enumerate(CV_SEEDS):
            kf = KFold(N_FOLDS, shuffle=True, random_state=seed)
            for fi, (tr, te) in enumerate(kf.split(y)):
                p_sea = fit_sea(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
                p_inc = fit_inc(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr], p_sea=p_sea)
                p_dsa = fit_dsa(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr], p_sea=p_sea)

                sea_tr = eval_sea(p_sea, tau[tr], f[tr], v[tr], h[tr], n_p[tr])
                sea_te = eval_sea(p_sea, tau[te], f[te], v[te], h[te], n_p[te])
                dsa_tr = eval_dsa(p_dsa, tau[tr], f[tr], v[tr], h[tr], n_p[tr])
                dsa_te = eval_dsa(p_dsa, tau[te], f[te], v[te], h[te], n_p[te])

                oofs["SEA (standalone)"][ri, te] = sea_te["D"]
                oofs["INC (standalone)"][ri, te] = eval_inc(p_inc, tau[te], f[te], v[te], h[te], n_p[te])
                oofs["DSA (standalone)"][ri, te] = dsa_te["D"]

                for m_name, fmode, reg in MODEL_SPECS:
                    if fmode is None:
                        continue
                    x_tr = build_feature_matrix(fmode, tau[tr], f[tr], v[tr], h[tr], n_p[tr], sea_tr, dsa_tr)
                    x_te = build_feature_matrix(fmode, tau[te], f[te], v[te], h[te], n_p[te], sea_te, dsa_te)
                    if reg == "RES_DSA_GPR":
                        mdl = make_regressor("GPR", x_tr.shape[1], seed=seed + fi, gpr_restarts=2)
                        mdl.fit(x_tr, y[tr] - dsa_tr["D"])
                        oofs[m_name][ri, te] = dsa_te["D"] + mdl.predict(x_te)
                    elif reg == "RES_DSA_GBDT":
                        mdl = make_regressor("GBDT", x_tr.shape[1], seed=seed + fi)
                        mdl.fit(x_tr, y[tr] - dsa_tr["D"])
                        oofs[m_name][ri, te] = dsa_te["D"] + mdl.predict(x_te)
                    else:
                        restarts = 3 if (
                            mat == "Diamond" or m_name in ("PG-GPR (DSA)", "PG-GPR (SEA)", "GPR (Log)", "GPR (Raw)")
                        ) else 2
                        mdl = make_regressor(reg, x_tr.shape[1], seed=seed + fi, gpr_restarts=restarts)
                        mdl.fit(x_tr, y[tr])
                        if mat == "Diamond" and m_name == "PG-GPR (DSA)":
                            x_te_sc = mdl.named_steps["scaler"].transform(x_te)
                            mu, sd_pred = mdl.named_steps["gpr"].predict(x_te_sc, return_std=True)
                            oofs[m_name][ri, te] = mu
                            dm_oof_mu[ri, te] = mu
                            dm_oof_sd[ri, te] = sd_pred
                            dm_models_25.append((p_dsa, mdl))
                        else:
                            oofs[m_name][ri, te] = mdl.predict(x_te)

        # CV summary (Table 5 & Table A.2)
        for m_name, _, _ in MODEL_SPECS:
            arr = oofs[m_name]
            p_avg = arr.mean(axis=0)
            rep_rmses = [rmse(y, arr[ri]) for ri in range(len(CV_SEEDS))]
            summary_rows.append({
                "material": mat,
                "n": len(y),
                "model": m_name,
                "oof_rmse_um": rmse(y, p_avg),
                "oof_mae_um": mae(y, p_avg),
                "oof_r2": r2(y, p_avg),
                "rep_rmse_mean_um": float(np.mean(rep_rmses)),
                "rep_rmse_sd_um": float(np.std(rep_rmses, ddof=1)),
            })

        # Pass-1 vs Multi-pass breakdown (Table A.6)
        for m_name in ("DSA (standalone)", "GPR (Raw)", "PG-GPR (DSA)"):
            p_avg = oofs[m_name].mean(axis=0)
            m1 = n_p == 1
            mm = n_p >= 2
            sse_all = float(np.sum((y - p_avg) ** 2))
            sse_1 = float(np.sum((y[m1] - p_avg[m1]) ** 2))
            pass1_rows.append({
                "material": mat,
                "model": m_name,
                "rmse_all_um": rmse(y, p_avg),
                "n_pass1": int(m1.sum()),
                "rmse_pass1_um": rmse(y[m1], p_avg[m1]),
                "pass1_sse_pct": 100.0 * sse_1 / sse_all,
                "n_multipass": int(mm.sum()),
                "rmse_multipass_um": rmse(y[mm], p_avg[mm]),
            })

        # Paired significance tests (Table A.3)
        if mat in ("Diamond", "ZrO2"):
            for base_name in (
                "GPR (Raw)",
                "GPR (Eng)",
                "GPR (Log)",
                "GPR (Geom)",
                "PG-GPR (SEA)",
                "Res-GPR (DSA)",
                "PG-GPR (DSA, no f/tau)",
            ):
                pa = oofs["PG-GPR (DSA)"].mean(axis=0)
                pb = oofs[base_name].mean(axis=0)
                d_obs, lo, hi, p_b, p_w = paired_bootstrap_ci(y, pa, pb)
                rep_diffs = [rmse(y, oofs["PG-GPR (DSA)"][ri]) - rmse(y, oofs[base_name][ri]) for ri in range(len(CV_SEEDS))]
                sig_rows.append({
                    "material": mat,
                    "baseline": base_name,
                    "delta_rmse_um": d_obs,
                    "ci95_lo_um": lo,
                    "ci95_hi_um": hi,
                    "p_boot": p_b,
                    "p_wilc": p_w,
                    "rep_diff_mean_um": float(np.mean(rep_diffs)),
                    "rep_diff_sd_um": float(np.std(rep_diffs, ddof=1)),
                    "wins_of_5": int(sum(d < 0 for d in rep_diffs)),
                })

        # Stratified diamond residuals (Table A.4)
        if mat == "Diamond":
            p_pg = oofs["PG-GPR (DSA)"].mean(axis=0)
            p_raw = oofs["GPR (Raw)"].mean(axis=0)
            dm_eval = df.copy()
            dm_eval["pred_pg"] = p_pg
            dm_eval["pred_raw"] = p_raw
            dm_eval["res_pg"] = p_pg - y
            for lo_b, hi_b, lbl in ((-1, 10, "<=10"), (10, 30, "10-30"), (30, 60, "30-60"), (60, 90, "60-90"), (90, 999, ">90")):
                s = dm_eval[(dm_eval["depth_um"] > lo_b) & (dm_eval["depth_um"] <= hi_b)]
                strat_rows.append({
                    "stratification": "Depth bin",
                    "regime": lbl,
                    "n": len(s),
                    "mean_bias_um": float(s["res_pg"].mean()),
                    "mae_um": mae(s["depth_um"], s["pred_pg"]),
                    "rmse_pg_um": rmse(s["depth_um"], s["pred_pg"]),
                    "rmse_raw_um": rmse(s["depth_um"], s["pred_raw"]),
                })
            for fk, s in dm_eval.groupby("f_kHz"):
                strat_rows.append({
                    "stratification": "Repetition rate",
                    "regime": f"{int(fk)} kHz",
                    "n": len(s),
                    "mean_bias_um": float(s["res_pg"].mean()),
                    "mae_um": mae(s["depth_um"], s["pred_pg"]),
                    "rmse_pg_um": rmse(s["depth_um"], s["pred_pg"]),
                    "rmse_raw_um": rmse(s["depth_um"], s["pred_raw"]),
                })

        print(
            f"  [CV {mat:7s}] {time.time() - tm0:5.1f}s | "
            f"Raw-GPR={rmse(y, oofs['GPR (Raw)'].mean(0)):.2f}, "
            f"PG-GPR(DSA)={rmse(y, oofs['PG-GPR (DSA)'].mean(0)):.2f} um",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Condition-grouped 5-fold holdout (GroupKFold; Table 5)
    # ------------------------------------------------------------------
    grp_rows = []
    grp_specs = [
        ("DSA (standalone)", None, None),
        ("GPR (Raw)", "Raw", "GPR"),
        ("GPR (Log)", "Log", "GPR"),
        ("GPR (Geom)", "Geom", "GPR"),
        ("PG-GPR (SEA)", "PG_SEA", "GPR"),
        ("PG-GPR (DSA)", "PG_DSA", "GPR"),
        ("PG-GBDT (DSA)", "PG_DSA", "GBDT"),
    ]
    for mat in ("ZrO2", "AlSiC"):
        df = mats[mat]
        tau, f, v, h, n_p, y = _extract_arrays(df)
        groups = df["cond_id"].astype(str).values
        gkf = GroupKFold(n_splits=N_FOLDS)
        gp = {m[0]: np.zeros(len(y)) for m in grp_specs}
        for fi, (tr, te) in enumerate(gkf.split(y, y, groups)):
            p_sea = fit_sea(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
            p_dsa = fit_dsa(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr], p_sea=p_sea)
            sea_tr, sea_te = eval_sea(p_sea, tau[tr], f[tr], v[tr], h[tr], n_p[tr]), eval_sea(p_sea, tau[te], f[te], v[te], h[te], n_p[te])
            dsa_tr, dsa_te = eval_dsa(p_dsa, tau[tr], f[tr], v[tr], h[tr], n_p[tr]), eval_dsa(p_dsa, tau[te], f[te], v[te], h[te], n_p[te])
            gp["DSA (standalone)"][te] = dsa_te["D"]
            for m_name, fmode, reg in grp_specs:
                if fmode is None:
                    continue
                x_tr = build_feature_matrix(fmode, tau[tr], f[tr], v[tr], h[tr], n_p[tr], sea_tr, dsa_tr)
                x_te = build_feature_matrix(fmode, tau[te], f[te], v[te], h[te], n_p[te], sea_te, dsa_te)
                mdl = make_regressor(reg, x_tr.shape[1], seed=42 + fi, gpr_restarts=2)
                mdl.fit(x_tr, y[tr])
                gp[m_name][te] = mdl.predict(x_te)
        for m_name, _, _ in grp_specs:
            grp_rows.append({
                "material": mat,
                "n": len(y),
                "n_groups": int(len(np.unique(groups))),
                "model": m_name,
                "group_oof_rmse_um": rmse(y, gp[m_name]),
                "group_oof_r2": r2(y, gp[m_name]),
            })

    # ------------------------------------------------------------------
    # 3. Matched-area-scan-rate ZrO2 case study (Sec. 4.2, Fig. 5)
    # ------------------------------------------------------------------
    dfz = mats["ZrO2"].copy()
    tau, f, v, h, n_p, y = _extract_arrays(dfz)
    groups_diag = dfz.apply(lambda r: f"{r.tau_fs:g}|{r.f_kHz:g}|{r.v_mm_s:g}|{r.h_um:g}", axis=1).values
    gkf = GroupKFold(n_splits=N_FOLDS)
    p_dsa_d, p_pg_d, p_log_d, p_raw_d = [np.zeros(len(y)) for _ in range(4)]
    for tr, te in gkf.split(dfz, y, groups=groups_diag):
        p_dsa = fit_dsa(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
        dsa_tr = eval_dsa(p_dsa, tau[tr], f[tr], v[tr], h[tr], n_p[tr])
        dsa_te = eval_dsa(p_dsa, tau[te], f[te], v[te], h[te], n_p[te])
        p_dsa_d[te] = dsa_te["D"]
        for mode, out_arr in (("PG_DSA", p_pg_d), ("Log", p_log_d), ("Raw", p_raw_d)):
            x_tr = build_feature_matrix(mode, tau[tr], f[tr], v[tr], h[tr], n_p[tr], dsa_out=dsa_tr)
            x_te = build_feature_matrix(mode, tau[te], f[te], v[te], h[te], n_p[te], dsa_out=dsa_te)
            mdl = make_regressor("GPR", x_tr.shape[1], seed=42, gpr_restarts=3)
            mdl.fit(x_tr, y[tr])
            out_arr[te] = mdl.predict(x_te)

    pair_rows = []
    for h_val, v_val in ((6.0, 25.0), (10.0, 15.0)):
        m = (tau == 1000.0) & (f == 40.0) & (h == h_val) & (v == v_val)
        d1_obs = float(y[m & (n_p == 1)][0])
        d2_obs = float(y[m & (n_p == 2)][0])
        d1_pg = float(p_pg_d[m & (n_p == 1)][0])
        d2_pg = float(p_pg_d[m & (n_p == 2)][0])
        pair_rows.append({
            "h_um": h_val,
            "v_mm_s": v_val,
            "n_series": int(m.sum()),
            "A_obs_um": d2_obs - 2.0 * d1_obs,
            "A_pg_gkf_um": d2_pg - 2.0 * d1_pg,
            "rmse_dsa_um": rmse(y[m], p_dsa_d[m]),
            "rmse_pg_gpr_um": rmse(y[m], p_pg_d[m]),
            "rmse_log_gpr_um": rmse(y[m], p_log_d[m]),
            "rmse_raw_gpr_um": rmse(y[m], p_raw_d[m]),
        })

    # ------------------------------------------------------------------
    # 4. Learning curves & strictly interior pulse-width holdouts (Sec. 4.4, Fig. 7)
    # ------------------------------------------------------------------
    lc_rows = []
    lc_budgets = {"Diamond": (15, 20, 25, 30, 38), "ZrO2": (15,), "AlSiC": (15,)}
    lc_models = [
        ("DSA (standalone)", None, None),
        ("GPR (Raw)", "Raw", "GPR"),
        ("GPR (Geom)", "Geom", "GPR"),
        ("PG-GPR (DSA)", "PG_DSA", "GPR"),
        ("GBDT (Raw)", "Raw", "GBDT"),
        ("PG-GBDT (DSA)", "PG_DSA", "GBDT"),
    ]
    for mat, budgets in lc_budgets.items():
        df = mats[mat]
        tau, f, v, h, n_p, y = _extract_arrays(df)
        n_rep = 25 if mat == "Diamond" else 15
        for n_tr in budgets:
            rng = np.random.default_rng(1000 + n_tr)
            scores = {m[0]: [] for m in lc_models}
            for rep in range(n_rep):
                perm = rng.permutation(len(y))
                tr, te = perm[:n_tr], perm[n_tr:]
                p_sea = fit_sea(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
                p_dsa = fit_dsa(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr], p_sea=p_sea)
                sea_tr, sea_te = eval_sea(p_sea, tau[tr], f[tr], v[tr], h[tr], n_p[tr]), eval_sea(p_sea, tau[te], f[te], v[te], h[te], n_p[te])
                dsa_tr, dsa_te = eval_dsa(p_dsa, tau[tr], f[tr], v[tr], h[tr], n_p[tr]), eval_dsa(p_dsa, tau[te], f[te], v[te], h[te], n_p[te])
                scores["DSA (standalone)"].append(rmse(y[te], dsa_te["D"]))
                for m_name, fmode, reg in lc_models:
                    if fmode is None:
                        continue
                    x_tr = build_feature_matrix(fmode, tau[tr], f[tr], v[tr], h[tr], n_p[tr], sea_tr, dsa_tr)
                    x_te = build_feature_matrix(fmode, tau[te], f[te], v[te], h[te], n_p[te], sea_te, dsa_te)
                    mdl = make_regressor(reg, x_tr.shape[1], seed=42 + rep, gpr_restarts=1)
                    mdl.fit(x_tr, y[tr])
                    scores[m_name].append(rmse(y[te], mdl.predict(x_te)))
            for m_name, vals in scores.items():
                lc_rows.append({
                    "material": mat,
                    "n_train": n_tr,
                    "n_test": len(y) - n_tr,
                    "model": m_name,
                    "rmse_mean_um": float(np.mean(vals)),
                    "rmse_q25_um": float(np.percentile(vals, 25)),
                    "rmse_q75_um": float(np.percentile(vals, 75)),
                })

    lopo_rows = []
    for mat in MATERIALS:
        df = mats[mat]
        tau, f, v, h, n_p, y = _extract_arrays(df)
        interior_taus = sorted(np.unique(tau))[1:-1]
        for hold_tau in interior_taus:
            tr = tau != hold_tau
            te = tau == hold_tau
            p_dsa = fit_dsa(tau[tr], f[tr], v[tr], h[tr], n_p[tr], y[tr])
            dsa_tr, dsa_te = eval_dsa(p_dsa, tau[tr], f[tr], v[tr], h[tr], n_p[tr]), eval_dsa(p_dsa, tau[te], f[te], v[te], h[te], n_p[te])
            rec = {"material": mat, "holdout_tau_fs": float(hold_tau), "n_test": int(te.sum())}
            for label, mode in (("GPR (Raw)", "Raw"), ("PG-GPR (DSA)", "PG_DSA")):
                x_tr = build_feature_matrix(mode, tau[tr], f[tr], v[tr], h[tr], n_p[tr], dsa_out=dsa_tr)
                x_te = build_feature_matrix(mode, tau[te], f[te], v[te], h[te], n_p[te], dsa_out=dsa_te)
                mdl = make_regressor("GPR", x_tr.shape[1], seed=42, gpr_restarts=3)
                mdl.fit(x_tr, y[tr])
                rec[label] = rmse(y[te], mdl.predict(x_te))
            lopo_rows.append(rec)

    # ------------------------------------------------------------------
    # 5. Strictly OOF (M=5) Diamond PI coverage & 8 unmeasured forecasts
    # ------------------------------------------------------------------
    y_dm = mats["Diamond"]["depth_um"].values.astype(float)
    ens_mean_oof = dm_oof_mu.mean(axis=0)
    sd_sample = np.sqrt(np.mean(dm_oof_sd ** 2, axis=0) + np.var(dm_oof_mu, axis=0, ddof=1))
    sd_exact = np.sqrt(np.mean(dm_oof_sd ** 2, axis=0) + np.var(dm_oof_mu, axis=0, ddof=0))
    cov95_sample = np.abs(y_dm - ens_mean_oof) <= 1.96 * sd_sample
    cov95_exact = np.abs(y_dm - ens_mean_oof) <= 1.96 * sd_exact
    cov68_sample = np.abs(y_dm - ens_mean_oof) <= 1.00 * sd_sample
    uq_summary = {
        "n_measured_diamond": int(len(y_dm)),
        "oof_rmse_um": rmse(y_dm, ens_mean_oof),
        "coverage_95_ddof1_pct": round(100.0 * float(np.mean(cov95_sample)), 1),
        "coverage_95_ddof1_count": int(np.sum(cov95_sample)),
        "mean_pi95_width_ddof1_um": round(float(np.mean(2.0 * 1.96 * sd_sample)), 2),
        "coverage_95_ddof0_pct": round(100.0 * float(np.mean(cov95_exact)), 1),
        "coverage_95_ddof0_count": int(np.sum(cov95_exact)),
        "mean_pi95_width_ddof0_um": round(float(np.mean(2.0 * 1.96 * sd_exact)), 2),
        "coverage_1sigma_ddof1_pct": round(100.0 * float(np.mean(cov68_sample)), 1),
        "coverage_1sigma_ddof1_count": int(np.sum(cov68_sample)),
    }

    tau_m, f_m, v_m, h_m, n_m = [dm_unmeasured[c].values.astype(float) for c in ("tau_fs", "f_kHz", "v_mm_s", "h_um", "N")]
    m_means = np.zeros((len(dm_models_25), len(dm_unmeasured)))
    m_sds = np.zeros((len(dm_models_25), len(dm_unmeasured)))
    for k, (p_dsa, mdl) in enumerate(dm_models_25):
        dsa_m = eval_dsa(p_dsa, tau_m, f_m, v_m, h_m, n_m)
        x_m = build_feature_matrix("PG_DSA", tau_m, f_m, v_m, h_m, n_m, dsa_out=dsa_m)
        x_m_sc = mdl.named_steps["scaler"].transform(x_m)
        mu_k, sd_k = mdl.named_steps["gpr"].predict(x_m_sc, return_std=True)
        m_means[k] = mu_k
        m_sds[k] = sd_k

    mean_8 = m_means.mean(axis=0)
    tot_sd_8 = np.sqrt(np.mean(m_sds ** 2, axis=0) + np.var(m_means, axis=0, ddof=1))
    unmeas_rows = []
    for i in range(len(dm_unmeasured)):
        unmeas_rows.append({
            "run_id": int(dm_unmeasured["run_id"].iloc[i]),
            "tau_fs": int(tau_m[i]),
            "f_kHz": int(f_m[i]),
            "v_mm_s": float(v_m[i]),
            "h_um": float(h_m[i]),
            "N": int(n_m[i]),
            "pred_mean_um": float(mean_8[i]),
            "total_sd_um": float(tot_sd_8[i]),
            "pi95_lo_um": float(mean_8[i] - 1.96 * tot_sd_8[i]),
            "pi95_hi_um": float(mean_8[i] + 1.96 * tot_sd_8[i]),
        })

    pd.DataFrame(summary_rows).to_csv(output_dir / "tier2_cv_19schemes.csv", index=False)
    pd.DataFrame(sig_rows).to_csv(output_dir / "tier2_paired_significance.csv", index=False)
    pd.DataFrame(grp_rows).to_csv(output_dir / "tier2_grouped_holdout.csv", index=False)
    pd.DataFrame(pass1_rows).to_csv(output_dir / "tier2_pass1_vs_multipass.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(output_dir / "tier2_zro2_matched_vh_case.csv", index=False)
    pd.DataFrame(lc_rows).to_csv(output_dir / "tier2_learning_curves.csv", index=False)
    pd.DataFrame(lopo_rows).to_csv(output_dir / "tier2_lopo_pulse_width.csv", index=False)
    pd.DataFrame(strat_rows).to_csv(output_dir / "tier2_diamond_stratified_residuals.csv", index=False)
    pd.DataFrame(unmeas_rows).to_csv(output_dir / "tier2_diamond_8unmeasured_uq.csv", index=False)
    (output_dir / "tier2_diamond_pi_coverage.json").write_text(json.dumps(uq_summary, indent=2), encoding="utf-8")

    print(f"[Tier 2] Completed in {time.time() - t0:.1f}s -> {output_dir}")


if __name__ == "__main__":
    run_tier2()
