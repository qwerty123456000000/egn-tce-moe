"""Extension Gating Network (EGN).

The EGN rescales the backbone embedding with a learnable diagonal matrix,
measures the extension distance between the embedding and each expert's elastic
interval, converts the distances into bounded matching scores, and selects a
sparse set of experts with a Top-k operator.  An out-of-distribution safeguard
falls back to uniform routing when no expert claims sufficient confidence.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .extension import extension_distance


class ExtensionGatingNetwork(nn.Module):
    """Interpretable router based on extension-distance matching.

    Each expert is characterised, per embedding dimension, by an optimum point
    and an elastic interval.  The interval is parameterised by the optimum and
    two strictly positive half-widths (obtained through ``softplus``), which
    guarantees ``lower < optimum < upper`` throughout training while keeping the
    bounds fully differentiable.

    Args:
        embed_dim:    Embedding dimensionality ``m``.
        num_experts:  Size of the expert pool ``n``.
        top_k:        Number of experts activated per window.
        init_width:   Initial interval half-width.
        feature_scaling: Whether to learn the diagonal scaling matrix Sigma.
    """

    def __init__(
        self,
        embed_dim: int,
        num_experts: int,
        top_k: int = 2,
        init_width: float = 1.0,
        feature_scaling: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.feature_scaling = feature_scaling

        # Learnable diagonal feature scaling (the matrix Sigma).  When disabled,
        # a fixed all-ones scaling is used so the embedding passes through
        # unchanged (the "without Sigma" ablation).
        if feature_scaling:
            self.log_scale = nn.Parameter(torch.zeros(embed_dim))
        else:
            self.register_buffer("log_scale", torch.zeros(embed_dim))

        # Per-expert, per-dimension interval parameters.
        self.optimum = nn.Parameter(0.5 * torch.randn(num_experts, embed_dim))
        inv_softplus = torch.log(torch.expm1(torch.tensor(float(init_width))))
        self.raw_left = nn.Parameter(torch.full((num_experts, embed_dim), float(inv_softplus)))
        self.raw_right = nn.Parameter(torch.full((num_experts, embed_dim), float(inv_softplus)))

        # OOD threshold, calibrated on the validation split after training.
        self.register_buffer("ood_threshold", torch.tensor(0.0))

    def intervals(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the per-expert interval bounds ``(lower, upper)``."""
        lower = self.optimum - F.softplus(self.raw_left)
        upper = self.optimum + F.softplus(self.raw_right)
        return lower, upper

    def matching_score(self, embedding: torch.Tensor) -> torch.Tensor:
        """Bounded matching score in ``(0, 1]`` for every (sample, expert)."""
        scaled = embedding * torch.exp(self.log_scale)
        lower, upper = self.intervals()
        dist = extension_distance(scaled, self.optimum, lower, upper)  # (B, n, m)
        return torch.exp(-dist.mean(dim=-1))                           # (B, n)

    def forward(
        self, embedding: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute sparse routing weights.

        Returns:
            gate:      ``(B, n)`` routing weights, zero outside the Top-k support.
            score:     ``(B, n)`` dense matching scores before sparsification.
            ood_flag:  ``(B,)`` boolean flag marking out-of-distribution windows.
        """
        score = self.matching_score(embedding)

        max_score, _ = score.max(dim=-1)
        ood_flag = max_score < self.ood_threshold

        topk_val, topk_idx = torch.topk(score, self.top_k, dim=-1)
        gate = torch.zeros_like(score)
        gate.scatter_(1, topk_idx, F.softmax(topk_val, dim=-1))

        if ood_flag.any():
            uniform = torch.full_like(gate, 1.0 / self.num_experts)
            gate = torch.where(ood_flag.unsqueeze(-1), uniform, gate)

        return gate, score, ood_flag

    @torch.no_grad()
    def calibrate_ood_threshold(self, max_scores: torch.Tensor, percentile: float = 5.0) -> float:
        """Set the OOD threshold to a low percentile of validation confidences.

        Args:
            max_scores: ``(N,)`` tensor of per-window maximum matching scores
                collected on the validation split.
            percentile: Percentile (in ``[0, 100]``) used as the threshold.
        """
        q = torch.quantile(max_scores.flatten(), percentile / 100.0)
        self.ood_threshold.fill_(q)
        return float(q)


class SoftmaxGatingNetwork(nn.Module):
    """Conventional Softmax router over a linear projection of the embedding.

    This module is the ablation counterpart of :class:`ExtensionGatingNetwork`
    (the "without EGN" variant of Section 5.6).  It exposes an identical forward
    signature so that the two routers are interchangeable inside
    :class:`EGNTCEMoE`.  The matching scores are the raw projection logits, the
    Top-k operator selects the ``k`` largest logits, and a Softmax renormalises
    the surviving entries.  No out-of-distribution safeguard is applied, which
    is precisely the capability that the extension-distance router adds.

    Args:
        embed_dim:    Embedding dimensionality ``m``.
        num_experts:  Size of the expert pool ``n``.
        top_k:        Number of experts activated per window.
    """

    def __init__(self, embed_dim: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.projection = nn.Linear(embed_dim, num_experts)

    def forward(
        self, embedding: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute sparse routing weights with the same contract as the EGN."""
        score = self.projection(embedding)                       # logits (B, n)
        topk_val, topk_idx = torch.topk(score, self.top_k, dim=-1)
        gate = torch.zeros_like(score)
        gate.scatter_(1, topk_idx, F.softmax(topk_val, dim=-1))
        ood_flag = torch.zeros(score.size(0), dtype=torch.bool, device=score.device)
        return gate, score, ood_flag
