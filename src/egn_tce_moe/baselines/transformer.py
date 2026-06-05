"""Transformer baseline model."""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn


class _PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 1024) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerRegressor(nn.Module):
    """Encoder-only Transformer with a causal attention mask."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos_encoding = _PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=2 * d_model,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        seq_len = x.size(1)
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device), diagonal=1
        )
        h = self.pos_encoding(self.input_proj(x))
        h = self.encoder(h, mask=mask)
        return {"prediction": self.head(h).squeeze(-1)}
