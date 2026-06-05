"""Baseline models and a name-indexed registry.

The registry maps the baseline names used in the comparison study to their
implementations.  Every baseline maps a window ``(B, T, D)`` to a knee-angle
sequence ``(B, T)`` and returns a dictionary with a ``prediction`` key, so the
shared training and evaluation engine applies to all models without change.
Construct a baseline by name with :func:`build_baseline`.
"""

from __future__ import annotations

from typing import Callable, Dict

import torch.nn as nn

from .convolutional import CNNIMU, STAttentionTCN, TCNMHA, UnifiedTCN, VanillaTCN
from .moe import GMoELSTM, SparseMoETCN
from .recurrent import BiLSTM, CNNLSTM, LSTMAnkle, LSTMAttention, TCNBiLSTM
from .transformer import TransformerRegressor

# Mapping from the names used in the comparison tables to a factory that takes
# the input channel count and returns an initialised model.
BASELINE_REGISTRY: Dict[str, Callable[[int], nn.Module]] = {
    "BiLSTM": BiLSTM,
    "VanillaTCN": VanillaTCN,
    "CNN-LSTM": CNNLSTM,
    "Transformer": TransformerRegressor,
    "LSTM-Attention": LSTMAttention,
    "ST-Attention-TCN": STAttentionTCN,
    "GMoE-LSTM": GMoELSTM,
    "TCN-BiLSTM": TCNBiLSTM,
    "CNN-IMU": CNNIMU,
    "LSTM-Ankle": LSTMAnkle,
    "TCN-MHA": TCNMHA,
    "Sparse-MoE-TCN": SparseMoETCN,
    "Unified-TCN": UnifiedTCN,
}


def build_baseline(name: str, in_dim: int) -> nn.Module:
    """Instantiate a baseline by name.

    Args:
        name:   Registry key (see :data:`BASELINE_REGISTRY`).
        in_dim: Number of input sensor channels.

    Returns:
        The initialised baseline model.
    """
    if name not in BASELINE_REGISTRY:
        available = ", ".join(sorted(BASELINE_REGISTRY))
        raise KeyError(f"unknown baseline '{name}'. Available: {available}")
    return BASELINE_REGISTRY[name](in_dim)


def available_baselines() -> list:
    """Return the sorted list of registered baseline names."""
    return sorted(BASELINE_REGISTRY)


__all__ = [
    "BASELINE_REGISTRY",
    "build_baseline",
    "available_baselines",
    "BiLSTM",
    "VanillaTCN",
    "CNNLSTM",
    "TransformerRegressor",
    "LSTMAttention",
    "STAttentionTCN",
    "GMoELSTM",
    "TCNBiLSTM",
    "CNNIMU",
    "LSTMAnkle",
    "TCNMHA",
    "SparseMoETCN",
    "UnifiedTCN",
]
