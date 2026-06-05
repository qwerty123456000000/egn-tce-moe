"""Regression metrics for knee-angle estimation.

All functions accept NumPy arrays or array-likes of matching shape and return
scalar floats.  Inputs are flattened, so per-window ``(N, T)`` arrays and flat
``(N*T,)`` arrays are handled identically.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def _flatten(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same number of elements")
    return y_true, y_pred


def rmse(y_true, y_pred) -> float:
    """Root-mean-square error (same unit as the signal, degrees)."""
    y_true, y_pred = _flatten(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean absolute error (degrees)."""
    y_true, y_pred = _flatten(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true, y_pred) -> float:
    """Coefficient of determination."""
    y_true, y_pred = _flatten(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def pcc(y_true, y_pred) -> float:
    """Pearson correlation coefficient."""
    y_true, y_pred = _flatten(y_true, y_pred)
    if np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def nrmse(y_true, y_pred) -> float:
    """RMSE normalised by the range of the ground-truth signal."""
    y_true, y_pred = _flatten(y_true, y_pred)
    signal_range = float(np.max(y_true) - np.min(y_true))
    if signal_range == 0.0:
        return 0.0
    return rmse(y_true, y_pred) / signal_range


def compute_all(y_true, y_pred) -> Dict[str, float]:
    """Return all metrics as a dictionary."""
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "pcc": pcc(y_true, y_pred),
        "nrmse": nrmse(y_true, y_pred),
    }
