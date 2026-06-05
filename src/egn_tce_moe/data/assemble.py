"""Assembly of LOSO datasets from per-subject records.

Given a mapping of subject records and a fold definition, this module applies
the preprocessing pipeline (resampling, filtering, leakage-free normalisation
and windowing) and returns ready-to-use :class:`WindowDataset` objects.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .dataset import WindowDataset
from .preprocessing import (
    apply_channel_minmax,
    butter_lowpass,
    fit_channel_minmax,
    resample_to,
    sliding_windows,
)
from .splits import SubjectRecords


def _preprocess_subject(
    signals: np.ndarray,
    target: np.ndarray,
    fs_in: float,
    fs_out: float,
    cutoff: float,
    order: int,
) -> Tuple[np.ndarray, np.ndarray]:
    signals = resample_to(signals, fs_in, fs_out)
    target = resample_to(target.reshape(-1, 1), fs_in, fs_out).reshape(-1)
    signals = butter_lowpass(signals, cutoff=cutoff, fs=fs_out, order=order)
    length = min(signals.shape[0], target.shape[0])
    return signals[:length], target[:length]


def build_fold_datasets(
    records: SubjectRecords,
    train_subjects: List[str],
    val_subjects: List[str],
    test_subject: str,
    fs_in: float,
    fs_out: float = 100.0,
    cutoff: float = 15.0,
    order: int = 4,
    window: int = 200,
    overlap: float = 0.5,
) -> Tuple[WindowDataset, WindowDataset, WindowDataset]:
    """Build ``(train, val, test)`` datasets for a single LOSO fold.

    Per-channel min-max statistics are fitted on the training subjects only and
    applied to every split, preventing information leakage.
    """
    processed: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for subject, (signals, target) in records.items():
        processed[subject] = _preprocess_subject(
            signals, target, fs_in, fs_out, cutoff, order
        )

    train_signals = [processed[s][0] for s in train_subjects]
    c_min, c_max = fit_channel_minmax(train_signals)

    def make_dataset(subject_list: List[str]) -> WindowDataset:
        windows, targets = [], []
        for subject in subject_list:
            signals, target = processed[subject]
            signals = apply_channel_minmax(signals, c_min, c_max)
            x, y = sliding_windows(signals, target, window=window, overlap=overlap)
            windows.append(x)
            targets.append(y)
        return WindowDataset(np.concatenate(windows, axis=0), np.concatenate(targets, axis=0))

    return (
        make_dataset(train_subjects),
        make_dataset(val_subjects),
        make_dataset([test_subject]),
    )
