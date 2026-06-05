"""Biomechanical constraint module.

A three-stage post-processor enforces anatomical priors on the predicted knee
flexion-extension trajectory: a range-of-motion clip, an angular-velocity limit
and a first-order exponential smoother.  The stages are differentiable, so the
module participates in end-to-end training as well as inference.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BiomechanicalConstraint(nn.Module):
    """Range, angular-velocity and smoothness constraints on the output.

    Args:
        angle_min:           Lower anatomical bound of knee flexion (degrees).
        angle_max:           Upper anatomical bound of knee flexion (degrees).
        max_velocity_deg_s:  Maximum admissible angular velocity (degrees/second).
        sampling_rate:       Sampling rate of the output sequence (Hz).
        smoothing:           Exponential-smoothing factor ``alpha`` in ``[0, 1)``.
    """

    def __init__(
        self,
        angle_min: float = 0.0,
        angle_max: float = 140.0,
        max_velocity_deg_s: float = 600.0,
        sampling_rate: float = 100.0,
        smoothing: float = 0.20,
    ) -> None:
        super().__init__()
        self.angle_min = float(angle_min)
        self.angle_max = float(angle_max)
        self.smoothing = float(smoothing)
        # Maximum admissible per-step angular increment.
        self.max_delta = float(max_velocity_deg_s) / float(sampling_rate)

    def forward(self, theta_raw: torch.Tensor) -> torch.Tensor:
        """Apply the constraint stages to a raw trajectory ``(B, T)``."""
        # (i) Range-of-motion clipping.
        theta = theta_raw.clamp(self.angle_min, self.angle_max)

        # (ii) Angular-velocity limit: bound consecutive increments.
        anchor = theta[:, :1]
        delta = (theta[:, 1:] - theta[:, :-1]).clamp(-self.max_delta, self.max_delta)
        theta = torch.cat([anchor, anchor + torch.cumsum(delta, dim=1)], dim=1)
        theta = theta.clamp(self.angle_min, self.angle_max)

        # (iii) Exponential smoothing (causal first-order low-pass filter).
        alpha = self.smoothing
        filtered = [theta[:, 0]]
        for t in range(1, theta.size(1)):
            filtered.append((1.0 - alpha) * theta[:, t] + alpha * filtered[-1])
        return torch.stack(filtered, dim=1)
