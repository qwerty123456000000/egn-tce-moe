"""Configuration loading and object construction.

Reads the YAML configuration files in ``configs/`` and constructs the model and
the training configuration from their contents.  Keeping this logic in one
place lets every entry-point script share a single source of truth for the
hyper-parameters.
"""

from __future__ import annotations

from typing import Any, Dict

import yaml

from .engine import TrainConfig
from .models import EGNTCEMoE


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file into a nested dictionary."""
    with open(path) as handle:
        return yaml.safe_load(handle)


def build_model(in_dim: int, model_cfg: Dict[str, Any], **overrides: Any) -> EGNTCEMoE:
    """Construct an :class:`EGNTCEMoE` from a model-configuration dictionary.

    Keyword ``overrides`` take precedence over the configuration values, which
    is convenient for ablation and sensitivity studies.
    """
    params = dict(model_cfg)
    params.update(overrides)
    return EGNTCEMoE(in_dim=in_dim, **params)


def build_train_config(train_cfg: Dict[str, Any], **overrides: Any) -> TrainConfig:
    """Construct a :class:`TrainConfig` from a training-configuration dictionary.

    The ``seed`` entry, if present, is not part of :class:`TrainConfig` and is
    ignored here (it is consumed separately by the entry-point scripts).
    """
    fields = {
        "lr", "weight_decay", "batch_size", "max_epochs", "patience",
        "lambda_balance", "lambda_smooth", "grad_clip", "num_workers", "device",
    }
    params = {k: v for k, v in train_cfg.items() if k in fields}
    params.update({k: v for k, v in overrides.items() if k in fields})
    return TrainConfig(**params)
