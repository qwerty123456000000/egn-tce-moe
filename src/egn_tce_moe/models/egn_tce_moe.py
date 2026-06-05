"""End-to-end EGN-TCE-MoE framework.

The framework chains a multi-source convolutional backbone, the Extension
Gating Network, a pool of biomechanically constrained Temporal Convolutional
Experts with Top-k sparse activation, and the biomechanical constraint module.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn

from .backbone import MultiSourceBackbone
from .constraints import BiomechanicalConstraint
from .expert import TemporalConvolutionalExpert
from .gating import ExtensionGatingNetwork, SoftmaxGatingNetwork

# Heterogeneous dilation series and channel widths promote expert diversity;
# homogeneous experts tend to collapse to similar functions under the
# load-balancing penalty.  The patterns are cycled across the pool so that an
# arbitrary number of experts can be instantiated while preserving diversity.
_DILATION_PATTERNS: List[Sequence[int]] = [
    (1, 2, 4, 8),
    (1, 2, 4, 4),
    (1, 3, 5, 9),
]
_WIDTH_PATTERN: List[int] = [64, 56, 72, 64, 48, 64, 56, 64]


class EGNTCEMoE(nn.Module):
    """Extension-gated mixture of biomechanically constrained TCN experts.

    Args:
        in_dim:              Number of input sensor channels ``D``.
        num_experts:         Size of the expert pool ``n``.
        top_k:               Number of experts activated per window.
        expert_kernel:       Kernel size of the expert convolutions.
        expert_dropout:      Dropout rate inside the experts.
        backbone_c1:         Primary-abstraction channel width.
        backbone_k1:         Primary-abstraction kernel size.
        backbone_c2:         Fusion / embedding channel width ``D'``.
        backbone_k2:         Fusion kernel size.
        backbone_dropout:    Dropout rate inside the backbone.
        angle_min:           Lower anatomical bound (degrees).
        angle_max:           Upper anatomical bound (degrees).
        max_velocity_deg_s:  Angular-velocity limit (degrees/second).
        sampling_rate:       Output sampling rate (Hz).
        smoothing:           Exponential-smoothing factor.
        router:              Routing mechanism, ``"egn"`` (extension-distance)
                             or ``"softmax"`` (linear projection + Softmax).
        feature_scaling:     Whether the EGN learns the diagonal scaling Sigma.
        use_constraint:      Whether to apply the biomechanical constraint module.
        dense:               If ``True`` all experts are activated (dense
                             routing) instead of Top-k sparse activation.
    """

    def __init__(
        self,
        in_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        expert_kernel: int = 5,
        expert_dropout: float = 0.15,
        backbone_c1: int = 64,
        backbone_k1: int = 7,
        backbone_c2: int = 128,
        backbone_k2: int = 5,
        backbone_dropout: float = 0.15,
        angle_min: float = 0.0,
        angle_max: float = 140.0,
        max_velocity_deg_s: float = 600.0,
        sampling_rate: float = 100.0,
        smoothing: float = 0.20,
        router: str = "egn",
        feature_scaling: bool = True,
        use_constraint: bool = True,
        dense: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = MultiSourceBackbone(
            in_dim, backbone_c1, backbone_k1, backbone_c2, backbone_k2, backbone_dropout
        )
        effective_top_k = num_experts if dense else top_k
        if router == "egn":
            self.gating = ExtensionGatingNetwork(
                self.backbone.embed_dim,
                num_experts,
                effective_top_k,
                feature_scaling=feature_scaling,
            )
        elif router == "softmax":
            self.gating = SoftmaxGatingNetwork(
                self.backbone.embed_dim, num_experts, effective_top_k
            )
        else:
            raise ValueError(f"unknown router '{router}', expected 'egn' or 'softmax'")
        self.experts = nn.ModuleList(
            [
                TemporalConvolutionalExpert(
                    in_dim,
                    channels=[_WIDTH_PATTERN[i % len(_WIDTH_PATTERN)]]
                    * len(_DILATION_PATTERNS[i % len(_DILATION_PATTERNS)]),
                    dilations=_DILATION_PATTERNS[i % len(_DILATION_PATTERNS)],
                    kernel=expert_kernel,
                    dropout=expert_dropout,
                )
                for i in range(num_experts)
            ]
        )
        self.constraint = (
            BiomechanicalConstraint(
                angle_min, angle_max, max_velocity_deg_s, sampling_rate, smoothing
            )
            if use_constraint
            else None
        )
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run the full forward pass on a batch of windows ``(B, T, D)``.

        Returns a dictionary with the constrained ``prediction`` ``(B, T)``, the
        unconstrained ``raw`` trajectory, the routing ``gate`` and matching
        ``score`` ``(B, n)``, and the per-window ``ood`` flag ``(B,)``.

        All experts are evaluated and combined through the sparse gate (zero
        outside the Top-k support); a deployment-time dispatcher may instead
        evaluate only the selected experts to realise the conditional-compute
        saving.
        """
        permuted = x.transpose(1, 2)                      # (B, D, T)
        embedding = self.backbone(permuted)               # (B, D')
        gate, score, ood = self.gating(embedding)         # (B, n)

        expert_outputs = torch.stack(
            [expert(permuted) for expert in self.experts], dim=1
        )                                                  # (B, n, T)
        raw = (gate.unsqueeze(-1) * expert_outputs).sum(dim=1)  # (B, T)
        prediction = raw if self.constraint is None else self.constraint(raw)

        return {
            "prediction": prediction,
            "raw": raw,
            "gate": gate,
            "score": score,
            "ood": ood,
        }
