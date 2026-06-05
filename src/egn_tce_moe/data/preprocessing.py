"""Signal preprocessing utilities.

The pipeline resamples heterogeneous streams to a common rate, applies a
zero-phase Butterworth low-pass filter, performs leakage-free per-channel
normalisation, and segments the continuous recordings into overlapping windows.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly


def butter_lowpass(
    signal: np.ndarray, cutoff: float = 15.0, fs: float = 100.0, order: int = 4
) -> np.ndarray:
    """Apply a zero-phase Butterworth low-pass filter along the time axis.

    Args:
        signal: ``(T, C)`` array (time-major).
        cutoff: Cut-off frequency in Hz.
        fs:     Sampling rate in Hz.
        order:  Filter order.
    """
    nyquist = 0.5 * fs
    b, a = butter(order, cutoff / nyquist, btype="low")
    padlen = 3 * max(len(a), len(b))
    if signal.shape[0] <= padlen:
        return signal.copy()
    return filtfilt(b, a, signal, axis=0).copy()


def resample_to(signal: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Resample a ``(T, C)`` array from ``fs_in`` to ``fs_out`` Hz."""
    if fs_in == fs_out:
        return signal.copy()
    from math import gcd

    g = gcd(int(round(fs_out)), int(round(fs_in)))
    up = int(round(fs_out)) // g
    down = int(round(fs_in)) // g
    return resample_poly(signal, up, down, axis=0)


def fit_channel_minmax(signals: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-channel min and max from a list of training recordings.

    Returns:
        ``(c_min, c_max)`` arrays of shape ``(C,)``.
    """
    stacked = np.concatenate(signals, axis=0)
    return stacked.min(axis=0), stacked.max(axis=0)


def apply_channel_minmax(
    signal: np.ndarray, c_min: np.ndarray, c_max: np.ndarray, eps: float = 1e-8
) -> np.ndarray:
    """Apply min-max normalisation with precomputed statistics."""
    return (signal - c_min) / (c_max - c_min + eps)


def sliding_windows(
    signal: np.ndarray,
    target: np.ndarray,
    window: int = 200,
    overlap: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment a recording into overlapping windows.

    Args:
        signal:  ``(T, C)`` sensor recording.
        target:  ``(T,)`` knee-angle ground truth aligned with ``signal``.
        window:  Window length in samples.
        overlap: Fractional overlap between consecutive windows in ``[0, 1)``.

    Returns:
        ``(N, window, C)`` windows and ``(N, window)`` targets.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must lie in [0, 1)")
    step = max(1, int(round(window * (1.0 - overlap))))
    total = signal.shape[0]
    starts = range(0, total - window + 1, step)
    x = np.stack([signal[s : s + window] for s in starts], axis=0)
    y = np.stack([target[s : s + window] for s in starts], axis=0)
    return x.astype(np.float32), y.astype(np.float32)
