"""Mixture-of-experts baselines with conventional Softmax gating.

These baselines isolate the contribution of the extension-distance router: they
share the sparse-activation and expert structure of the proposed framework but
route with a standard Softmax over a learnable linear projection of the pooled
embedding.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._blocks import CausalTCNTrunk


class _SoftmaxTopKGate(nn.Module):
    """Top-k sparse gate driven by a linear projection and Softmax."""

    def __init__(self, embed_dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.proj = nn.Linear(embed_dim, num_experts)
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, embedding: torch.Tensor):
        logits = self.proj(embedding)                       # (B, n)
        topk_val, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        gate = torch.zeros_like(logits)
        gate.scatter_(1, topk_idx, F.softmax(topk_val, dim=-1))
        return gate, logits


class SparseMoETCN(nn.Module):
    """Top-k sparsely-gated mixture of TCN experts (Softmax router)."""

    def __init__(
        self,
        in_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        expert_channels: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(in_dim, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(),
        )
        self.gate = _SoftmaxTopKGate(128, num_experts, top_k)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    CausalTCNTrunk(in_dim, channels=(expert_channels,) * 4, dropout=dropout),
                    nn.Conv1d(expert_channels, 1, 1),
                )
                for _ in range(num_experts)
            ]
        )
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        permuted = x.transpose(1, 2)
        embedding = self.backbone(permuted)
        gate, logits = self.gate(embedding)
        expert_outputs = torch.stack(
            [expert(permuted).squeeze(1) for expert in self.experts], dim=1
        )
        prediction = (gate.unsqueeze(-1) * expert_outputs).sum(dim=1)
        return {"prediction": prediction, "gate": gate, "score": logits}


class GMoELSTM(nn.Module):
    """Guided mixture of LSTM experts with a Softmax router."""

    def __init__(
        self,
        in_dim: int,
        num_experts: int = 6,
        top_k: int = 2,
        hidden: int = 96,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.encoder = nn.LSTM(in_dim, hidden, batch_first=True)
        self.gate = _SoftmaxTopKGate(hidden, num_experts, top_k)
        self.experts = nn.ModuleList(
            [
                nn.LSTM(in_dim, hidden, batch_first=True, num_layers=1)
                for _ in range(num_experts)
            ]
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(num_experts)])
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        encoded, _ = self.encoder(x)
        gate, logits = self.gate(encoded[:, -1])
        outputs = []
        for expert, head in zip(self.experts, self.heads):
            seq, _ = expert(x)
            outputs.append(head(seq).squeeze(-1))
        expert_outputs = torch.stack(outputs, dim=1)
        prediction = (gate.unsqueeze(-1) * expert_outputs).sum(dim=1)
        return {"prediction": prediction, "gate": gate, "score": logits}
