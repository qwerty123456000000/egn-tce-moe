"""Dataset loaders.

Both the public Camargo 2021 benchmark and the self-built Athlete Knee
Kinematics (AKK) recordings are consumed through a common CSV schema, so the
same pipeline serves both.  Export each subject's synchronised, time-aligned
recording to one CSV file with the following columns:

* ``time``               -- timestamp or sample index (used only for ordering);
* one column per sensor channel (any number of columns, any names);
* ``knee_angle``         -- sagittal knee flexion-extension angle in degrees
                            (the regression target).

File naming convention::

    <root>/<subject_id>.csv          # one file per subject

The loader returns a mapping from subject identifier to a tuple
``(signals (T, D), target (T,))`` ready for preprocessing.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple

import numpy as np

TARGET_COLUMN = "knee_angle"
TIME_COLUMN = "time"


def load_csv_dataset(
    root: str,
    target_column: str = TARGET_COLUMN,
    time_column: str = TIME_COLUMN,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load a directory of per-subject CSV recordings.

    Args:
        root:          Directory containing ``<subject_id>.csv`` files.
        target_column: Name of the knee-angle target column.
        time_column:   Name of the ordering column (excluded from the inputs).

    Returns:
        Mapping from subject identifier to ``(signals (T, D), target (T,))``.
    """
    if not os.path.isdir(root):
        raise FileNotFoundError(f"dataset directory not found: {root}")

    records: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    files = sorted(f for f in os.listdir(root) if f.lower().endswith(".csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files found under: {root}")

    for filename in files:
        subject_id = os.path.splitext(filename)[0]
        signals, target = _read_subject_csv(
            os.path.join(root, filename), target_column, time_column
        )
        records[subject_id] = (signals, target)
    return records


def _read_subject_csv(
    path: str, target_column: str, time_column: str
) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = [row for row in reader if row]

    if target_column not in header:
        raise KeyError(f"'{target_column}' column missing in {path}")

    target_idx = header.index(target_column)
    feature_idx: List[int] = [
        i for i, name in enumerate(header) if name not in (target_column, time_column)
    ]
    if not feature_idx:
        raise ValueError(f"no sensor-channel columns found in {path}")

    data = np.array(rows, dtype=np.float64)
    signals = data[:, feature_idx].astype(np.float32)
    target = data[:, target_idx].astype(np.float32)
    return signals, target
