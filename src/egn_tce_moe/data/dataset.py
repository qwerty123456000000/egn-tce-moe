"""PyTorch dataset for windowed sensor/angle pairs."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    """In-memory dataset of windowed sensor inputs and knee-angle targets.

    Args:
        windows: ``(N, T, D)`` array of sensor windows.
        targets: ``(N, T)`` array of aligned knee-angle ground truth.
    """

    def __init__(self, windows: np.ndarray, targets: np.ndarray) -> None:
        if windows.shape[0] != targets.shape[0]:
            raise ValueError("windows and targets must contain the same number of samples")
        self.windows = torch.as_tensor(np.asarray(windows, dtype=np.float32))
        self.targets = torch.as_tensor(np.asarray(targets, dtype=np.float32))

    def __len__(self) -> int:
        return self.windows.shape[0]

    def __getitem__(self, index: int):
        return self.windows[index], self.targets[index]

    @property
    def num_channels(self) -> int:
        return int(self.windows.shape[-1])
