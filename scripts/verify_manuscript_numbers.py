"""Verify reproduced CSV/JSON outputs against every headline number in the manuscript."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def _assert_close(label: str, actual: float, expected: float, tol: float = 0.02) -> None:
    diff = abs(actual - expected)
    status = "OK" if diff <= tol else "MISMATCH"
    print(f"  [{status:8s}] {label:<44s} actual={actual:.3f}  expected={expected:.3f}")
    if diff > tol:
        raise AssertionError(f"{label}: actual={actual:.4f} vs expected={expected:.4f} (tol={tol})")


def verify_all(output_dir: Path = OUTPUT_DIR) -> None:
    print("\n[Verify] Checking reproduced metrics against manuscript Tables 3-5 & A.1-A.6...")

    # Table 3: Held-out 154-pocket pass-count series (disjoint main-design calibration)
    s154 = pd.read_csv(output_dir / "tier1_heldout_series_154.csv")
    disj = s154[s154["train_scope"] == "disjoint_design"]
    _assert_close("Table 3: DSA Pooled 154 RMSE (um)", float(disj[(disj.material == "Pooled_154") & (disj.law == "DSA")].rmse_um.iloc[0]), 8.43)
    _assert_close("Table 3: DSA Pooled 154 R2", float(disj[(disj.material == "Pooled_154") & (disj.law == "DSA")].r2.iloc[0]), 0.742, tol=0.005)
    _assert_close("Table 3: DSA ZrO2 80-pocket RMSE (um)", float(disj[(disj.material == "ZrO2") & (disj.law == "DSA")].rmse_um.iloc[0]), 7.93)
    _assert_close("Table 3: SEA ZrO2 80-pocket RMSE (um)", float(disj[(disj.material == "ZrO2") & (disj.law == "SEA")].rmse_um.iloc[0]), 9.25)
    _assert_close("Table 3: DSA AlSiC 74-pocket RMSE (um)", float(disj[(disj.material == "AlSiC") & (disj.law == "DSA")].rmse_um.iloc[0]), 8.94)

    # Table 4: DSA attenuation lengths & ratios
    params = pd.read_csv(output_dir / "tier1_parameters_25fold.csv")
    dsa_p = params[params["model"] == "DSA"].set_index("material")
    _assert_close("Table 4: Diamond L_pass/L_in median", float(dsa_p.loc["Diamond", "L_pass_over_L_in_med"]), 2.35, tol=0.03)
    _assert_close("Table 4: ZrO2 L_pass/L_in median", float(dsa_p.loc["ZrO2", "L_pass_over_L_in_med"]), 6.61, tol=0.05)
    _assert_close("Table 4: AlSiC L_pass/L_in median", float(dsa_p.loc["AlSiC", "L_pass_over_L_in_med"]), 0.95, tol=0.03)
    _assert_close("Table 4: Diamond median q1/L_in", float(dsa_p.loc["Diamond", "q1_over_L_in_med"]), 17.47, tol=0.02)
    _assert_close("Table 4: AlSiC median q1/L_in", float(dsa_p.loc["AlSiC", "q1_over_L_in_med"]), 0.084, tol=0.005)

    # Table A.6: L_in -> inf limit
    lin_inf = pd.read_csv(output_dir / "tier1_lin_inf_limit.csv").set_index("material")
    _assert_close("Table A.6: Diamond L_in->inf RMSE (um)", float(lin_inf.loc["Diamond", "lin_inf_oof_rmse_um"]), 17.77, tol=0.05)
    _assert_close("Table A.6: ZrO2 L_in->inf RMSE (um)", float(lin_inf.loc["ZrO2", "lin_inf_oof_rmse_um"]), 15.46, tol=0.05)
    _assert_close("Table A.6: AlSiC L_in->inf RMSE (um)", float(lin_inf.loc["AlSiC", "lin_inf_oof_rmse_um"]), 7.76, tol=0.05)

    # Table 5: Repeated 5x5 CV & GroupKFold
    cv = pd.read_csv(output_dir / "tier2_cv_19schemes.csv")
    _assert_close("Table 5: Diamond GPR (Raw) CV RMSE", float(cv[(cv.material == "Diamond") & (cv.model == "GPR (Raw)")].oof_rmse_um.iloc[0]), 11.40)
    _assert_close("Table 5: Diamond PG-GPR (SEA) CV RMSE", float(cv[(cv.material == "Diamond") & (cv.model == "PG-GPR (SEA)")].oof_rmse_um.iloc[0]), 6.82)
    _assert_close("Table 5: Diamond PG-GPR (DSA) CV RMSE", float(cv[(cv.material == "Diamond") & (cv.model == "PG-GPR (DSA)")].oof_rmse_um.iloc[0]), 5.33)
    _assert_close("Table 5: ZrO2 PG-GPR (DSA) CV RMSE", float(cv[(cv.material == "ZrO2") & (cv.model == "PG-GPR (DSA)")].oof_rmse_um.iloc[0]), 4.11)
    _assert_close("Table 5: AlSiC PG-ET (DSA) CV RMSE", float(cv[(cv.material == "AlSiC") & (cv.model == "PG-ET (DSA)")].oof_rmse_um.iloc[0]), 5.63)

    grp = pd.read_csv(output_dir / "tier2_grouped_holdout.csv")
    _assert_close("Table 5: ZrO2 PG-GPR (SEA) GroupKFold", float(grp[(grp.material == "ZrO2") & (grp.model == "PG-GPR (SEA)")].group_oof_rmse_um.iloc[0]), 4.95)
    _assert_close("Table 5: ZrO2 PG-GPR (DSA) GroupKFold", float(grp[(grp.material == "ZrO2") & (grp.model == "PG-GPR (DSA)")].group_oof_rmse_um.iloc[0]), 4.51)
    _assert_close("Table 5: AlSiC GPR (Geom) GroupKFold", float(grp[(grp.material == "AlSiC") & (grp.model == "GPR (Geom)")].group_oof_rmse_um.iloc[0]), 6.29)

    # Section 4.2 & 4.4: Matched-area-scan-rate ZrO2 pair & Diamond UQ coverage
    pair = pd.read_csv(output_dir / "tier2_zro2_matched_vh_case.csv").set_index("h_um")
    _assert_close("Sec. 4.2: ZrO2 h=6 DSA GroupKFold RMSE", float(pair.loc[6.0, "rmse_dsa_um"]), 15.72)
    _assert_close("Sec. 4.2: ZrO2 h=6 PG-GPR GroupKFold RMSE", float(pair.loc[6.0, "rmse_pg_gpr_um"]), 1.12, tol=0.05)
    _assert_close("Sec. 4.2: ZrO2 h=10 DSA GroupKFold RMSE", float(pair.loc[10.0, "rmse_dsa_um"]), 6.84)
    _assert_close("Sec. 4.2: ZrO2 h=10 PG-GPR GroupKFold RMSE", float(pair.loc[10.0, "rmse_pg_gpr_um"]), 2.89, tol=0.05)

    uq = json.loads((output_dir / "tier2_diamond_pi_coverage.json").read_text(encoding="utf-8"))
    _assert_close("Sec. 4.4: Diamond 95% PI coverage (M-1)", float(uq["coverage_95_ddof1_pct"]), 96.2, tol=0.1)
    _assert_close("Sec. 4.4: Diamond 95% PI coverage (M)", float(uq["coverage_95_ddof0_pct"]), 94.2, tol=0.1)

    print("  All manuscript headline metrics verified within tolerance.")


if __name__ == "__main__":
    verify_all()
