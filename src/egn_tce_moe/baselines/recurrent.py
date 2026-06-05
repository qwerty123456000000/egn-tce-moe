"""Recurrent baseline models.

Every model maps a window ``(B, T, D)`` to a knee-angle sequence ``(B, T)`` and
returns a dictionary with a ``prediction`` key, matching the interface of the
proposed framework so that the shared training and evaluation engine applies
unchanged.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ._blocks import CausalTCNTrunk


class BiLSTM(nn.Module):
    """Stacked bidirectional LSTM regressor."""

    def __init__(self, in_dim: int, hidden: int = 128, layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            in_dim, hidden, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out, _ = self.lstm(x)
        return {"prediction": self.head(out).squeeze(-1)}


class CNNLSTM(nn.Module):
    """Convolutional front-end followed by an LSTM."""

    def __init__(self, in_dim: int, conv_ch: int = 64, hidden: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, conv_ch, 7, padding=3), nn.ReLU(),
            nn.Conv1d(conv_ch, conv_ch, 5, padding=2), nn.ReLU(),
        )
        self.lstm = nn.LSTM(conv_ch, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(features)
        return {"prediction": self.head(out).squeeze(-1)}


class LSTMAttention(nn.Module):
    """LSTM with additive temporal self-attention over the hidden states."""

    def __init__(self, in_dim: int, hidden: int = 128, heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.attention = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out, _ = self.lstm(x)
        attended, _ = self.attention(out, out, out)
        out = self.norm(out + attended)
        return {"prediction": self.head(out).squeeze(-1)}


class TCNBiLSTM(nn.Module):
    """Causal TCN trunk feeding a bidirectional LSTM."""

    def __init__(self, in_dim: int, tcn_ch: int = 64, hidden: int = 96, dropout: float = 0.15) -> None:
        super().__init__()
        self.trunk = CausalTCNTrunk(in_dim, channels=(tcn_ch,) * 4, dropout=dropout)
        self.lstm = nn.LSTM(
            self.trunk.out_channels, hidden, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.trunk(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(features)
        return {"prediction": self.head(out).squeeze(-1)}


class LSTMAnkle(nn.Module):
    """Deep unidirectional LSTM regressor (Xiang et al., 2024).

    A causal multi-layer LSTM that maps the sensor window to a knee-angle
    sequence.  Unlike :class:`BiLSTM` it is strictly causal (no backward pass),
    matching the online-deployment setting in which it was proposed.
    """

    def __init__(self, in_dim: int, hidden: int = 128, layers: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            in_dim, hidden, num_layers=layers, batch_first=True,
            bidirectional=False, dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out, _ = self.lstm(x)
        return {"prediction": self.head(out).squeeze(-1)}
