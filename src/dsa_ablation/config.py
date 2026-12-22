"""Shared optical constants, cross-validation seeds, and parameter bounds."""
from __future__ import annotations

import math
from pathlib import Path

# Repository paths
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"

# Shared nominal PHAROS Yb:KGW laser optics (Section 3.1 of the manuscript)
LAMBDA_UM: float = 1.030          # Center wavelength (um)
P_AVG_W: float = 5.3333           # Calibrated post-objective average power (W)
W0_UM: float = 4.0                # Nominal 1/e^2 focal waist radius (um)
M2_FACTOR: float = 1.2            # Beam quality factor
ZR_UM: float = math.pi * (W0_UM ** 2) / (M2_FACTOR * LAMBDA_UM)  # 40.665 um
TAU_REF_FS: float = 1000.0        # Reference pulse duration tau_0 (fs)

# Validation configuration
MATERIALS = ("Diamond", "ZrO2", "AlSiC")
CV_SEEDS = (42, 142, 242, 342, 442)
N_FOLDS = 5
N_BOOTSTRAP = 5000

# Uniform physical parameter bounds across all materials (Section 2.3)
# Order for DSA: [delta_eff (nm), Phi_th0 (J/cm^2), kappa, L_in (um), L_pass (um)]
BOUNDS_BASE_LO = (0.1, 0.1, -0.3)
BOUNDS_BASE_HI = (2000.0, 100.0, 0.9)
LENGTH_BOUNDS = (1.0, 500.0)
D_INF_BOUNDS = (5.0, 1000.0)
INCUBATION_S_BOUNDS = (0.5, 1.0)
