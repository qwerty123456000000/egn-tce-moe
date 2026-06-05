"""Synthetic data generator for pipeline verification.

This module fabricates structurally plausible multi-channel recordings together
with a periodic knee-angle target.  It exists solely to exercise the full
training and evaluation pipeline without access to the experimental datasets;
it is not a substitute for the Camargo or AKK recordings and must not be used to
draw any empirical conclusions.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def make_synthetic_subjects(
    num_subjects: int = 6,
    num_channels: int = 24,
    duration_s: float = 40.0,
    fs: float = 100.0,
    seed: int = 0,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Generate a small cohort of synthetic subject recordings.

    Each subject has an individual cadence and gait offset; the knee angle is a
    smooth quasi-periodic signal in a physiological range, and the sensor
    channels are filtered linear mixtures of the angle and its derivative plus
    channel-specific noise.

    Args:
        num_subjects: Number of synthetic subjects.
        num_channels: Number of sensor channels ``D``.
        duration_s:   Recording duration per subject in seconds.
        fs:           Sampling rate in Hz.
        seed:         Base random seed.

    Returns:
        Mapping from subject identifier to ``(signals (T, D), target (T,))``.
    """
    records: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    n_samples = int(duration_s * fs)
    t = np.arange(n_samples) / fs

    for subject in range(num_subjects):
        rng = np.random.default_rng(seed + subject)
        cadence = rng.uniform(0.8, 1.4)            # strides per second
        phase = rng.uniform(0.0, 2.0 * np.pi)
        base_flexion = rng.uniform(8.0, 18.0)
        amplitude = rng.uniform(45.0, 60.0)

        primary = 2.0 * np.pi * cadence * t + phase
        angle = base_flexion + amplitude * (0.5 - 0.5 * np.cos(primary))
        angle += 0.12 * amplitude * np.sin(2.0 * primary + rng.uniform(0, np.pi))
        angle += rng.normal(0.0, 1.2, size=n_samples)
        angle = np.clip(angle, 0.0, 140.0).astype(np.float32)

        velocity = np.gradient(angle) * fs
        mixing = rng.normal(0.0, 1.0, size=(2, num_channels))
        sources = np.stack([angle, velocity / 100.0], axis=1)        # (T, 2)
        signals = sources @ mixing                                    # (T, D)
        signals += rng.normal(0.0, 0.4, size=signals.shape)
        signals = signals.astype(np.float32)

        records[f"S{subject:02d}"] = (signals, angle)
    return records
