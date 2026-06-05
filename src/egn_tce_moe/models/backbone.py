"""Multi-source temporal feature extraction backbone.

A three-stage one-dimensional convolutional stack compresses the synchronised
multi-sensor window into a phase-discriminative embedding that is consumed by
the Extension Gating Network.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiSourceBackbone(nn.Module):
    """Convolutional backbone producing a per-window embedding.

    The input window ``(B, T, D)`` is permuted so that the sensor-channel axis
    becomes the convolution-channel axis.  A primary abstraction layer captures
    localised joint-kinematic transients, a high-order fusion layer mixes
    cross-channel co-activations, and an adaptive max-pooling layer collapses
    the time axis into a single response per channel.

    Args:
        in_dim:      Number of input sensor channels ``D``.
        c1:          Channel width of the primary abstraction layer.
        k1:          Kernel size of the primary abstraction layer.
        c2:          Channel width (and embedding size ``D'``) of the fusion layer.
        k2:          Kernel size of the fusion layer.
        dropout:     Dropout rate applied between layers.
    """

    def __init__(
        self,
        in_dim: int,
        c1: int = 64,
        k1: int = 7,
        c2: int = 128,
        k2: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, c1, kernel_size=k1, stride=1, padding=k1 // 2)
        self.bn1 = nn.BatchNorm1d(c1)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=k2, stride=1, padding=k2 // 2)
        self.bn2 = nn.BatchNorm1d(c2)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.embed_dim = c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a permuted window ``(B, D, T)`` to an embedding ``(B, D')``."""
        h = self.dropout(self.relu(self.bn1(self.conv1(x))))
        h = self.dropout(self.relu(self.bn2(self.conv2(h))))
        return self.pool(h).squeeze(-1)
