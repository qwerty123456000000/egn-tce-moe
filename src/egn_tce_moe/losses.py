"""Training objective for the EGN-TCE-MoE framework.

The composite loss combines a root-mean-square error term, a Switch-style
load-balancing penalty that prevents expert collapse, and a temporal smoothness
penalty that discourages abrupt outputs.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def rmse_loss(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Root-mean-square error between prediction and target trajectories."""
    return torch.sqrt(F.mse_loss(prediction, target) + eps)


def smoothness_loss(prediction: torch.Tensor) -> torch.Tensor:
    """Mean squared first temporal difference of the prediction."""
    diff = prediction[:, 1:] - prediction[:, :-1]
    return diff.pow(2).mean()


def load_balance_loss(
    score: torch.Tensor, gate: torch.Tensor, num_experts: int
) -> torch.Tensor:
    """Switch-style load-balancing penalty.

    The penalty is ``n * sum_i p_i * g_bar_i``, where ``p_i`` is the empirical
    fraction of windows dispatched to expert ``i`` and ``g_bar_i`` is the mean
    router probability of expert ``i``; both are driven towards ``1/n``.

    Args:
        score: ``(B, n)`` dense matching scores before sparsification.
        gate:  ``(B, n)`` routing weights (zero outside the Top-k support).
        num_experts: Size of the expert pool ``n``.
    """
    router_prob = F.softmax(score, dim=-1).mean(dim=0)   # g_bar, shape (n,)
    dispatch_fraction = (gate > 0).float().mean(dim=0)   # p,     shape (n,)
    return num_experts * torch.sum(dispatch_fraction * router_prob)


class CompositeLoss(nn.Module):
    """Weighted sum of the RMSE, load-balancing and smoothness terms.

    Args:
        num_experts:     Size of the expert pool ``n`` (load-balancing scale).
        lambda_balance:  Weight of the load-balancing term.
        lambda_smooth:   Weight of the smoothness term.
    """

    def __init__(
        self,
        num_experts: int,
        lambda_balance: float = 0.05,
        lambda_smooth: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.lambda_balance = lambda_balance
        self.lambda_smooth = lambda_smooth

    def forward(
        self, outputs: Dict[str, torch.Tensor], target: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Return the total loss and a dictionary of its components.

        Models without a gating mechanism (e.g. single-expert baselines) omit
        the ``score``/``gate`` keys, in which case the load-balancing term is
        skipped.
        """
        prediction = outputs["prediction"]
        rmse = rmse_loss(prediction, target)
        smooth = smoothness_loss(prediction)
        total = rmse + self.lambda_smooth * smooth
        components = {"rmse": float(rmse.detach()), "smooth": float(smooth.detach())}

        if "score" in outputs and "gate" in outputs:
            balance = load_balance_loss(outputs["score"], outputs["gate"], self.num_experts)
            total = total + self.lambda_balance * balance
            components["balance"] = float(balance.detach())

        components["total"] = float(total.detach())
        return total, components
