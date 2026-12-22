"""Dual-Scale Analytical Ablation Modeling (DSA) and Physics-Guided Prediction."""

from .analytical_models import (
    common_kinematics,
    eval_def,
    eval_dsa,
    eval_dsa_pass_allocation,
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
from .data_loader import load_datasets
from .metrics import mae, paired_bootstrap_ci, r2, rmse
from .physics_guided import build_feature_matrix, make_regressor

__all__ = [
    "common_kinematics",
    "eval_lin",
    "eval_def",
    "eval_sat",
    "eval_fla",
    "eval_sea",
    "eval_inc",
    "eval_dsa",
    "eval_dsa_pass_allocation",
    "eval_lin_inf_limit",
    "fit_lin",
    "fit_def",
    "fit_sat",
    "fit_fla",
    "fit_sea",
    "fit_inc",
    "fit_dsa",
    "fit_lin_inf_limit",
    "load_datasets",
    "build_feature_matrix",
    "make_regressor",
    "rmse",
    "mae",
    "r2",
    "paired_bootstrap_ci",
]
