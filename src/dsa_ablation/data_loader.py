"""Dataset loader for the three-material ultrafast laser micro-pocket benchmark."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from .config import DATA_DIR


def load_datasets(
    data_dir: Path | str = DATA_DIR,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Load the 441 optically verified micro-pockets plus 8 unmeasured diamond cases.

    Returns
    -------
    materials : dict[str, pd.DataFrame]
        Keys ``"Diamond"`` (n=52), ``"ZrO2"`` (n=200), and ``"AlSiC"`` (n=189).
    diamond_unmeasured : pd.DataFrame
        Eight single-crystal diamond pockets lacking an intact external reference
        plane, excluded from training, cross-validation, and coverage evaluation.
    """
    root = Path(data_dir)
    dm_all = pd.read_csv(root / "diamond_pockets.csv")
    dm_all["depth_um"] = pd.to_numeric(dm_all["depth_um"], errors="coerce")
    dm_valid = dm_all.dropna(subset=["depth_um"]).reset_index(drop=True)
    dm_unmeasured = dm_all[dm_all["depth_um"].isna()].reset_index(drop=True)

    zro2 = pd.read_csv(root / "zro2_pockets.csv").reset_index(drop=True)
    alsic = pd.read_csv(root / "alsic_pockets.csv").reset_index(drop=True)

    materials = {
        "Diamond": dm_valid,
        "ZrO2": zro2,
        "AlSiC": alsic,
    }
    return materials, dm_unmeasured
