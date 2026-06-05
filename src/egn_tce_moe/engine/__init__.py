"""Training and evaluation engine."""

from .evaluate import collect_predictions, evaluate, routing_distribution
from .train import TrainConfig, train_fold

__all__ = [
    "collect_predictions",
    "evaluate",
    "routing_distribution",
    "TrainConfig",
    "train_fold",
]
