"""Temporal Convolutional Expert (TCE).

Each expert is a dilated causal temporal convolutional network that performs
sequence-to-sequence regression of the knee angle.  Causal padding ensures that
the prediction at time ``t`` depends only on inputs up to ``t``, which is
required for real-time deployment.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm


class _Chomp1d(nn.Module):
    """Remove the right padding introduced by a causal dilated convolution."""

    def __init__(self, chomp: int) -> None:
        super().__init__()
        self.chomp = chomp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp == 0:
            return x
        return x[:, :, : -self.chomp].contiguous()


class _TemporalBlock(nn.Module):
    """Residual block with two weight-normalised dilated causal convolutions."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        pad = (kernel - 1) * dilation
        self.conv1 = weight_norm(nn.Conv1d(in_ch, out_ch, kernel, padding=pad, dilation=dilation))
        self.chomp1 = _Chomp1d(pad)
        self.conv2 = weight_norm(nn.Conv1d(out_ch, out_ch, kernel, padding=pad, dilation=dilation))
        self.chomp2 = _Chomp1d(pad)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="relu")
        if self.downsample is not None:
            nn.init.kaiming_normal_(self.downsample.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(self.relu(self.chomp1(self.conv1(x))))
        out = self.dropout(self.relu(self.chomp2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvolutionalExpert(nn.Module):
    """Dilated causal TCN that regresses a knee-angle sequence.

    Args:
        in_dim:    Number of input sensor channels.
        channels:  Channel width of each residual block.
        dilations: Dilation factor of each residual block.
        kernel:    Convolution kernel size.
        dropout:   Dropout rate inside each residual block.
    """

    def __init__(
        self,
        in_dim: int,
        channels: Sequence[int],
        dilations: Sequence[int],
        kernel: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if len(channels) != len(dilations):
            raise ValueError("channels and dilations must have the same length")
        blocks = []
        prev = in_dim
        for ch, dil in zip(channels, dilations):
            blocks.append(_TemporalBlock(prev, ch, kernel, dil, dropout))
            prev = ch
        self.network = nn.Sequential(*blocks)
        self.head = nn.Conv1d(prev, 1, 1)
        self.kernel = kernel
        self.dilations = tuple(dilations)

    @property
    def receptive_field(self) -> int:
        """Receptive field of a single output sample (two convolutions/block)."""
        field = 1
        for dil in self.dilations:
            field += 2 * (self.kernel - 1) * dil
        return field

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a permuted window ``(B, D, T)`` to a trajectory ``(B, T)``."""
        h = self.network(x)
        return self.head(h).squeeze(1)
