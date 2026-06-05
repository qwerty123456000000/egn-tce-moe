"""EGN-TCE-MoE: an Extension Gating Mixture-of-Experts framework with
biomechanically constrained temporal convolutional experts for knee joint
angle prediction in multi-scenario athletic gait.

The package exposes the proposed model, its components, the data pipeline, the
training/evaluation engine, the loss and metric functions, and the baseline
registry used in the comparison study.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .losses import CompositeLoss, load_balance_loss, rmse_loss, smoothness_loss
from .models import (
    BiomechanicalConstraint,
    EGNTCEMoE,
    ExtensionGatingNetwork,
    MultiSourceBackbone,
    TemporalConvolutionalExpert,
)

__all__ = [
    "__version__",
    "EGNTCEMoE",
    "MultiSourceBackbone",
    "ExtensionGatingNetwork",
    "TemporalConvolutionalExpert",
    "BiomechanicalConstraint",
    "CompositeLoss",
    "rmse_loss",
    "smoothness_loss",
    "load_balance_loss",
]
