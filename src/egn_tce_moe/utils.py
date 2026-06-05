"""General-purpose utilities."""

from __future__ import annotations

import random
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    input_shape: Tuple[int, int, int],
    device: str = "cpu",
    warmup: int = 10,
    iterations: int = 100,
) -> float:
    """Measure mean per-window inference latency in milliseconds.

    Args:
        model:       Model in evaluation mode.
        input_shape: Shape of a single window ``(1, T, D)``.
        device:      Device on which to run.
        warmup:      Number of discarded warm-up iterations.
        iterations:  Number of timed iterations.
    """
    model.eval().to(device)
    dummy = torch.randn(*input_shape, device=device)

    for _ in range(warmup):
        model(dummy)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iterations):
        model(dummy)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return 1000.0 * elapsed / iterations
