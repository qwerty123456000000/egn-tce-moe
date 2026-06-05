"""Training loop for a single LOSO fold.

Optimisation follows AdamW with cosine-annealed learning rate, weight decay and
early stopping on the validation RMSE.  The routine is model-agnostic: any model
returning a dictionary with a ``prediction`` key can be trained.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..losses import CompositeLoss
from ..models.egn_tce_moe import EGNTCEMoE
from ..models.gating import ExtensionGatingNetwork


@dataclass
class TrainConfig:
    """Optimisation hyper-parameters."""

    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 15
    lambda_balance: float = 0.05
    lambda_smooth: float = 0.01
    grad_clip: float = 5.0
    num_workers: int = 0
    device: str = "cpu"


@torch.no_grad()
def _validation_rmse(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    squared_error, count = 0.0, 0
    for windows, targets in loader:
        windows, targets = windows.to(device), targets.to(device)
        prediction = model(windows)["prediction"]
        squared_error += torch.sum((prediction - targets) ** 2).item()
        count += targets.numel()
    return float(np.sqrt(squared_error / max(count, 1)))


@torch.no_grad()
def _collect_max_scores(model: EGNTCEMoE, loader: DataLoader, device: str) -> torch.Tensor:
    model.eval()
    scores = []
    for windows, _ in loader:
        score = model.gating.matching_score(model.backbone(windows.to(device).transpose(1, 2)))
        scores.append(score.max(dim=-1).values.cpu())
    return torch.cat(scores) if scores else torch.zeros(1)


def train_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    num_experts: Optional[int] = None,
) -> nn.Module:
    """Train ``model`` on one fold and return the best-validation checkpoint.

    Args:
        model:        The model to train (modified in place; the best weights
                      are restored before returning).
        train_loader: Training data loader.
        val_loader:   Validation data loader.
        config:       Optimisation configuration.
        num_experts:  Expert-pool size used by the load-balancing term; inferred
                      from the model when omitted.
    """
    device = config.device
    model.to(device)

    if num_experts is None:
        num_experts = getattr(model, "num_experts", 1)
    criterion = CompositeLoss(num_experts, config.lambda_balance, config.lambda_smooth)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs)

    best_rmse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for _ in range(config.max_epochs):
        model.train()
        for windows, targets in train_loader:
            windows, targets = windows.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(windows)
            loss, _ = criterion(outputs, targets)
            loss.backward()
            if config.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
        scheduler.step()

        val_rmse = _validation_rmse(model, val_loader, device)
        if val_rmse < best_rmse - 1e-4:
            best_rmse = val_rmse
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    model.load_state_dict(best_state)

    # Calibrate the OOD threshold of the extension-distance gate, when present.
    if isinstance(model, EGNTCEMoE) and isinstance(model.gating, ExtensionGatingNetwork):
        max_scores = _collect_max_scores(model, val_loader, device)
        model.gating.calibrate_ood_threshold(max_scores, percentile=5.0)

    return model
