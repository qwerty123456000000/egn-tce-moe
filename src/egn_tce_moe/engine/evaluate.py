"""Evaluation utilities.

Collects predictions over a data loader, computes the regression metrics, and
provides helpers for the routing-distribution analysis used in the
interpretability and robustness studies.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .. import metrics


@torch.no_grad()
def collect_predictions(
    model: nn.Module, loader: DataLoader, device: str = "cpu"
) -> Tuple[np.ndarray, np.ndarray]:
    """Return concatenated ``(targets, predictions)`` over the loader."""
    model.eval().to(device)
    preds, gts = [], []
    for windows, targets in loader:
        prediction = model(windows.to(device))["prediction"].cpu().numpy()
        preds.append(prediction)
        gts.append(targets.numpy())
    return np.concatenate(gts, axis=0), np.concatenate(preds, axis=0)


def evaluate(model: nn.Module, loader: DataLoader, device: str = "cpu") -> Dict[str, float]:
    """Evaluate ``model`` and return all regression metrics."""
    targets, predictions = collect_predictions(model, loader, device)
    return metrics.compute_all(targets, predictions)


@torch.no_grad()
def routing_distribution(model, loader: DataLoader, device: str = "cpu") -> np.ndarray:
    """Mean routing weight assigned to each expert over the loader.

    Returns:
        ``(n,)`` array of average gate weights, summing to one.
    """
    model.eval().to(device)
    accumulator, total = None, 0
    for windows, _ in loader:
        gate = model(windows.to(device))["gate"].cpu().numpy()
        batch_sum = gate.sum(axis=0)
        accumulator = batch_sum if accumulator is None else accumulator + batch_sum
        total += gate.shape[0]
    if accumulator is None or total == 0:
        return np.zeros(getattr(model, "num_experts", 1))
    return accumulator / total
