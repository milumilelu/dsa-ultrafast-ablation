# Three-Material Ultrafast Laser Micro-Pocket Datasets

All micro-pockets were fabricated on a unified **1030 nm Yb:KGW femtosecond laser** (LIGHT CONVERSION PHAROS) through a Mitutoyo M Plan Apo NIR 20× objective ($\mathrm{NA} = 0.45$) using fixed-focus bidirectional raster scanning without focal refeeding across passes.

## Shared Nominal Optical Configuration

| Parameter | Symbol | Value |
| :--- | :---: | :--- |
| Center wavelength | $\lambda$ | $1030~\mathrm{nm}$ |
| Calibrated post-objective average power | $P_{\mathrm{avg}}$ | $5.333~\mathrm{W}$ |
| Nominal $1/e^2$ focal waist radius | $w_0$ | $4.0~\mu\mathrm{m}$ ($8.0~\mu\mathrm{m}$ diameter) |
| Beam quality factor | $M^2$ | $1.2$ |
| Effective Rayleigh length | $z_R$ | $40.67~\mu\mathrm{m}$ |

## Files

| File | Material | Valid pockets | Design / Series split | Unmeasured | Metrology |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `diamond_pockets.csv` | Single-crystal diamond | 52 | 52 / — | 8 (`depth_um` = NaN) | Keyence VHX-ZM |
| `zro2_pockets.csv` | Polycrystalline $\mathrm{ZrO_2}$ | 200 | 120 / 80 (15 series) | 0 | Keyence VK-X3000 |
| `alsic_pockets.csv` | Particle-reinforced $\mathrm{AlSiC}$ | 189 | 115 / 74 (15 series) | 0 | Keyence VK-X3000 |

## Column Schema

- `run_id` / `pocket_id`: Sample identifier.
- `block`: Experimental block — `design` (five-factor main design, $N_p = 1\text{--}5$ for $\mathrm{ZrO_2}$/$\mathrm{AlSiC}$, $1\text{--}10$ for diamond) or `ladder` (independent pass-count series, $N_p = 1\text{--}6$).
- `tau_fs`: Pulse duration $\tau$ ($\mathrm{fs}$).
- `f_kHz`: Pulse repetition rate $f$ ($\mathrm{kHz}$).
- `v_mm_s`: Raster scan speed $v$ ($\mathrm{mm/s}$).
- `h_um`: Hatch spacing $h$ ($\mu\mathrm{m}$).
- `N`: Number of raster passes $N_p$.
- `depth_um`: Central floor-averaged ablation depth $D_{\mathrm{area}}$ ($\mu\mathrm{m}$, positive downward; empty for the 8 reference-plane-missing diamond pockets).
- `cond_id`: Base-condition group key encoding $(\tau, f, h, v)$ for condition-grouped holdout (`GroupKFold`) and series-clustered paired bootstrap tests.
