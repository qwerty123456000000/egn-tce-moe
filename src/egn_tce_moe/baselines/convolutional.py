"""Convolutional baseline models.

Every model maps a window ``(B, T, D)`` to a knee-angle sequence ``(B, T)`` and
returns a dictionary with a ``prediction`` key.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ._blocks import CausalTCNTrunk


class VanillaTCN(nn.Module):
    """Dilated causal temporal convolutional network."""

    def __init__(self, in_dim: int, channels: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.trunk = CausalTCNTrunk(in_dim, channels=(channels,) * 4, dropout=dropout)
        self.head = nn.Conv1d(self.trunk.out_channels, 1, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.trunk(x.transpose(1, 2))
        return {"prediction": self.head(features).squeeze(1)}


class STAttentionTCN(nn.Module):
    """TCN augmented with parallel spatial and temporal attention."""

    def __init__(self, in_dim: int, channels: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.trunk = CausalTCNTrunk(in_dim, channels=(channels,) * 4, dropout=dropout)
        c = self.trunk.out_channels
        self.temporal_attn = nn.MultiheadAttention(c, 4, dropout=dropout, batch_first=True)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(c, c // 2), nn.ReLU(), nn.Linear(c // 2, c), nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(c)
        self.head = nn.Linear(c, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.trunk(x.transpose(1, 2))                 # (B, C, T)
        channel_weight = self.channel_gate(features).unsqueeze(-1)
        features = features * channel_weight
        seq = features.transpose(1, 2)                           # (B, T, C)
        attended, _ = self.temporal_attn(seq, seq, seq)
        seq = self.norm(seq + attended)
        return {"prediction": self.head(seq).squeeze(-1)}


class TCNMHA(nn.Module):
    """TCN trunk with multi-head self-attention (TCN-MHA family)."""

    def __init__(self, in_dim: int, channels: int = 64, heads: int = 8, dropout: float = 0.15) -> None:
        super().__init__()
        self.trunk = CausalTCNTrunk(in_dim, channels=(channels,) * 4, dropout=dropout)
        c = self.trunk.out_channels
        self.attention = nn.MultiheadAttention(c, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(c)
        self.ffn = nn.Sequential(nn.Linear(c, 2 * c), nn.ReLU(), nn.Linear(2 * c, c))
        self.norm2 = nn.LayerNorm(c)
        self.head = nn.Linear(c, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        seq = self.trunk(x.transpose(1, 2)).transpose(1, 2)      # (B, T, C)
        attended, _ = self.attention(seq, seq, seq)
        seq = self.norm1(seq + attended)
        seq = self.norm2(seq + self.ffn(seq))
        return {"prediction": self.head(seq).squeeze(-1)}


class CNNIMU(nn.Module):
    """Stacked one-dimensional CNN regressor for inertial signals."""

    def __init__(self, in_dim: int, channels: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_dim, channels, 7, padding=3), nn.BatchNorm1d(channels), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, 2 * channels, 5, padding=2), nn.BatchNorm1d(2 * channels), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(2 * channels, channels, 3, padding=1), nn.BatchNorm1d(channels), nn.ReLU(),
        )
        self.head = nn.Conv1d(channels, 1, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.encoder(x.transpose(1, 2))
        return {"prediction": self.head(features).squeeze(1)}


class UnifiedTCN(nn.Module):
    """Deep dilated TCN estimator (Molinaro et al., 2024).

    A single-trunk temporal convolutional network with a deeper dilation stack
    than :class:`VanillaTCN`, reflecting the unified online estimator that was
    deployed across a large number of ambulation conditions.  The added depth
    extends the receptive field while preserving strict causality.
    """

    def __init__(self, in_dim: int, channels: int = 72, dropout: float = 0.15) -> None:
        super().__init__()
        self.trunk = CausalTCNTrunk(
            in_dim, channels=(channels,) * 6, kernel=5, dropout=dropout
        )
        self.head = nn.Conv1d(self.trunk.out_channels, 1, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(x.transpose(1, 2))
        return {"prediction": self.head(h).squeeze(1)}
