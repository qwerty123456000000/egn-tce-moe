"""Shared building blocks for the baseline models."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm


class CausalConvBlock(nn.Module):
    """Two-layer dilated causal residual block (Bai et al., 2018)."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = (kernel - 1) * dilation
        self.pad = pad
        self.conv1 = weight_norm(nn.Conv1d(in_ch, out_ch, kernel, padding=pad, dilation=dilation))
        self.conv2 = weight_norm(nn.Conv1d(out_ch, out_ch, kernel, padding=pad, dilation=dilation))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def _chomp(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.pad].contiguous() if self.pad else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(self.relu(self._chomp(self.conv1(x))))
        out = self.dropout(self.relu(self._chomp(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class CausalTCNTrunk(nn.Module):
    """Stack of causal residual blocks mapping ``(B, D, T)`` to ``(B, C, T)``."""

    def __init__(
        self,
        in_dim: int,
        channels: Sequence[int] = (64, 64, 64, 64),
        kernel: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        blocks = []
        prev = in_dim
        for level, ch in enumerate(channels):
            blocks.append(CausalConvBlock(prev, ch, kernel, 2**level, dropout))
            prev = ch
        self.network = nn.Sequential(*blocks)
        self.out_channels = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
