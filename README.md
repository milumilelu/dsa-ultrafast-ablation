# Dual-Scale Analytical Ablation Modeling (DSA) and Physics-Guided Depth Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](requirements.txt)

Official reproducible code and three-material micro-pocket benchmark accompanying the manuscript:

> **Dual-Scale Analytical Ablation Modeling and Physics-Guided Depth Prediction for Ultrafast Laser Micro-Pocketing**  
> Ziwei Ren, Shijin Zhang, Ming Chen\*, and Chuangrui Zheng  
> *Northwestern Polytechnical University* — Submitted to *Optics & Laser Technology*

---

## Overview

In fixed-focus ultrafast laser raster micro-pocketing, cumulative removal depth depends on coupled pulse-scale absorption, intra-pass plume/crater interference, and inter-pass cavity attenuation. This repository provides:

1. **Dual-Scale Attenuation (DSA)** — a five-parameter semi-empirical analytical ablation law decoupling effective intra-pass compression ($L_{\mathrm{in}}$) and inter-pass cavity attenuation ($L_{\mathrm{pass}}$):
   $$d_1 = L_{\mathrm{in}} \ln\!\left(1 + \frac{q_1}{L_{\mathrm{in}}}\right), \qquad D_{\mathrm{DSA}} = L_{\mathrm{pass}} \ln\!\left[1 + N_p \left(e^{d_1/L_{\mathrm{pass}}} - 1\right)\right]$$
   which strictly nests single-scale efficiency attenuation (SEA, $L_{\mathrm{in}} = L_{\mathrm{pass}}$), transitions monotonically at fixed cumulative ideal removal $X = N_p q_1$ between two exact single-scale endpoints $D_{\mathrm{DSA}}(X, 1) = F(X, L_{\mathrm{in}})$ and $\lim_{N_p \to \infty} D_{\mathrm{DSA}}(X, N_p) = F(X, L_{\mathrm{pass}})$ where $F(X, L) \equiv L\ln(1 + X/L)$, and characterizes two explicit structural boundaries (strict pass-count concavity and matched area-scan-rate $vh$ path equivalence).
2. **Physics-Guided Gaussian Process Regression (`PG-GPR (DSA)`)** — combines strictly fold-calibrated analytical depths $(D_{\mathrm{DSA}}, \ln(1+D_{\mathrm{DSA}}))$ with separate transformed process coordinates $[\ln\tau, \ln(1+f), \ln v, 1/h, N_p]$ inside an ARD-RBF Gaussian process without requiring a numerical simulator.
3. **Three-Material Micro-Pocket Dataset ($n = 441$ valid + $8$ unmeasured diamond cases)** fabricated on a unified $1030~\mathrm{nm}$ Yb:KGW femtosecond laser platform across single-crystal diamond, polycrystalline $\mathrm{ZrO_2}$, and particle-reinforced $\mathrm{AlSiC}$.

---

## Repository Structure

```text
dsa-ultrafast-ablation/
├── data/
│   ├── README.md                        # Optical setup & column schema
│   ├── diamond_pockets.csv              # 52 valid + 8 reference-plane-missing pockets
│   ├── zro2_pockets.csv                 # 200 pockets (120 design + 80 across 15 pass series)
│   └── alsic_pockets.csv                # 189 pockets (115 design + 74 across 15 pass series)
├── src/dsa_ablation/
│   ├── config.py                        # Shared PHAROS optics, CV seeds, uniform bounds
│   ├── data_loader.py                   # Relative-path CSV loader
│   ├── analytical_models.py             # All 7 analytical laws (LIN, DEF, SAT, FLA, SEA, INC, DSA) + L_in->inf limit
│   ├── physics_guided.py                # Feature builders & ARD-RBF GPR / GBDT / ET / MLP / Sparse-SR
│   └── metrics.py                       # RMSE, MAE, R2, paired bootstrap (sample & series-clustered), Wilcoxon
├── scripts/
│   ├── reproduce_all.py                 # Master one-command reproduction & verification runner
│   ├── run_tier1_analytical.py          # Tier 1: Tables 3, 4, A.1, and A.6 (L_in -> inf audit)
│   ├── run_tier2_ml_and_uq.py           # Tier 2: Tables 5, A.2-A.6, Figs. 5-8 & A.2, ZrO2 matched-vh case, UQ
│   └── verify_manuscript_numbers.py     # Automated check against every headline manuscript number
├── tests/
│   └── test_analytical_properties.py    # Unit tests for Eqs. (7)-(11) mathematical properties
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Quickstart

### 1. Install Dependencies

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Verify Analytical Theorems (Unit Tests)

```bash
pytest -v
```

### 3. Reproduce All Manuscript Tables and Verify Headline Numbers

```bash
# Fast analytical benchmark only (~40 s on CPU; Tables 3, 4, A.1, and A.6 limit)
python scripts/run_tier1_analytical.py

# Complete end-to-end reproduction & automated verification (~15 min on CPU)
python scripts/reproduce_all.py
```

All generated tables and JSON summaries are written to `outputs/` and checked automatically against the manuscript values by `scripts/verify_manuscript_numbers.py`.

---

## Manuscript-to-Code Reproduction Map

| Manuscript Element | Script | Generated Output (`outputs/`) |
| :--- | :--- | :--- |
| Mathematical properties (Eqs. 8–11) | `tests/test_analytical_properties.py` | `pytest -v` |
| Table 3 & Fig. 4b (7 laws, 154-pocket held-out series & CV) | `scripts/run_tier1_analytical.py` | `tier1_heldout_series_154.csv`, `tier1_analytical_cv.csv` |
| Table 4, Fig. 4c–d & Table A.1 (25-fold parameters, $L_{\mathrm{pass}}/L_{\mathrm{in}}$, $q_1/L_{\mathrm{in}}$) | `scripts/run_tier1_analytical.py` | `tier1_parameters_25fold.csv` |
| Fig. 4a & Table A.6 ($L_{\mathrm{in}} \to \infty$ limit & Pass-1 vs. multi-pass errors) | `run_tier1_analytical.py` + `run_tier2_ml_and_uq.py` | `tier1_lin_inf_limit.csv`, `tier2_pass1_vs_multipass.csv` |
| Fig. 5 & Sec. 4.2 (Matched-area-scan-rate $\mathrm{ZrO_2}$ case study) | `scripts/run_tier2_ml_and_uq.py` | `tier2_zro2_matched_vh_case.csv` |
| Table 5, Fig. 6a & Table A.2 (19-scheme 5×5 CV & GroupKFold) | `scripts/run_tier2_ml_and_uq.py` | `tier2_cv_19schemes.csv`, `tier2_grouped_holdout.csv` |
| Fig. 6b & Table A.3 (Paired bootstrap & Wilcoxon tests) | `scripts/run_tier2_ml_and_uq.py` | `tier2_paired_significance.csv` |
| Fig. 7 & Sec. 4.4 (Learning curves & interior pulse-width holdouts) | `scripts/run_tier2_ml_and_uq.py` | `tier2_learning_curves.csv`, `tier2_lopo_pulse_width.csv` |
| Fig. 8, Fig. A.2 & Tables A.4–A.5 (Diamond residuals, OOF PI coverage, 8 forecasts) | `scripts/run_tier2_ml_and_uq.py` | `tier2_diamond_stratified_residuals.csv`, `tier2_diamond_pi_coverage.json`, `tier2_diamond_8unmeasured_uq.csv` |

---

## Minimal API Example

```python
import numpy as np
from dsa_ablation import load_datasets, fit_dsa, eval_dsa

materials, _ = load_datasets()
df = materials["ZrO2"]
tau, f, v, h, N, y = [df[c].values.astype(float) for c in ("tau_fs", "f_kHz", "v_mm_s", "h_um", "N", "depth_um")]

params = fit_dsa(tau, f, v, h, N, y)   # [delta_eff_nm, Phi_th0_Jcm2, kappa, L_in_um, L_pass_um]
pred = eval_dsa(params, tau, f, v, h, N)["D"]
print(f"Calibrated DSA params: {np.round(params, 3)} | Train RMSE = {np.sqrt(np.mean((y - pred)**2)):.2f} um")
```

---

## Citation

If you use this repository or dataset, please cite:

```bibtex
@article{ren2026dsa,
  title   = {Dual-Scale Analytical Ablation Modeling and Physics-Guided Depth Prediction for Ultrafast Laser Micro-Pocketing},
  author  = {Ren, Ziwei and Zhang, Shijin and Chen, Ming and Zheng, Chuangrui},
  journal = {Optics \& Laser Technology},
  year    = {2026},
  note    = {Manuscript submitted}
}
```

## License

Released under the [MIT License](LICENSE).
