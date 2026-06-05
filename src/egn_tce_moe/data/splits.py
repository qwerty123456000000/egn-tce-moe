"""Leave-one-subject-out (LOSO) cross-validation splitting.

In each fold one subject is held out for testing, a fraction of the remaining
subjects is used for validation, and the rest is used for training.  Splitting
is performed at the subject level to avoid leakage between folds.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

import numpy as np

# A per-subject record maps a subject identifier to a tuple
# ``(signals (T, D), target (T,))`` of continuous, time-aligned recordings.
SubjectRecords = Dict[str, Tuple[np.ndarray, np.ndarray]]


def loso_folds(
    subject_ids: List[str],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Iterator[Tuple[str, List[str], List[str]]]:
    """Yield ``(test_subject, train_subjects, val_subjects)`` for every fold.

    Args:
        subject_ids:   Ordered list of subject identifiers.
        val_fraction:  Fraction of the non-test subjects used for validation.
        seed:          Seed controlling the validation-subject sampling.
    """
    rng = np.random.default_rng(seed)
    for test_subject in subject_ids:
        remaining = [s for s in subject_ids if s != test_subject]
        rng_fold = np.random.default_rng(rng.integers(0, 2**31 - 1))
        permuted = list(rng_fold.permutation(remaining))
        n_val = max(1, int(round(len(permuted) * val_fraction)))
        val_subjects = permuted[:n_val]
        train_subjects = permuted[n_val:]
        if not train_subjects:  # tiny cohorts: keep at least one training subject
            train_subjects = [val_subjects.pop()]
        yield test_subject, train_subjects, val_subjects
