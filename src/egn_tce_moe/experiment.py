"""Leave-one-subject-out experiment driver.

Provides a single reusable routine that runs LOSO cross-validation for an
arbitrary model factory, plus helpers to aggregate and format the per-fold
metrics.  The comparison, ablation and sensitivity entry-point scripts all build
on this routine.
"""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import build_fold_datasets, load_csv_dataset, make_synthetic_subjects
from .data.splits import loso_folds
from .engine import TrainConfig, evaluate, train_fold

ModelFactory = Callable[[int], nn.Module]


def load_records(dataset_cfg: Dict, synthetic: bool, synthetic_subjects: int = 6):
    """Load per-subject records, either from CSVs or from the synthetic generator.

    Args:
        dataset_cfg:        Dataset section of the configuration.
        synthetic:          If ``True`` use the synthetic generator instead of
                            reading CSV files (for pipeline verification only).
        synthetic_subjects: Number of synthetic subjects to generate.
    """
    if synthetic:
        return make_synthetic_subjects(
            num_subjects=synthetic_subjects, fs=dataset_cfg["fs_in"]
        )
    return load_csv_dataset(dataset_cfg["root"])


def run_loso_experiment(
    records: Dict,
    dataset_cfg: Dict,
    train_config: TrainConfig,
    model_factory: ModelFactory,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Run LOSO cross-validation and return aggregated metrics.

    Args:
        records:        Mapping from subject identifier to ``(signals, target)``.
        dataset_cfg:    Dataset section of the configuration.
        train_config:   Optimisation configuration.
        model_factory:  Callable mapping ``in_dim`` to a fresh model instance.
        seed:           Seed controlling the validation-subject sampling.
        verbose:        Whether to print per-fold progress.

    Returns:
        Dictionary with the aggregated metrics (``mean``/``std`` per metric) and
        the list of per-fold metric dictionaries under the key ``folds``.
    """
    subject_ids = sorted(records)
    fold_metrics: List[Dict[str, float]] = []

    for test_subject, train_subjects, val_subjects in loso_folds(
        subject_ids, dataset_cfg["val_fraction"], seed
    ):
        train_ds, val_ds, test_ds = build_fold_datasets(
            records,
            train_subjects,
            val_subjects,
            test_subject,
            fs_in=dataset_cfg["fs_in"],
            fs_out=dataset_cfg["fs_out"],
            cutoff=dataset_cfg["cutoff"],
            order=dataset_cfg["order"],
            window=dataset_cfg["window"],
            overlap=dataset_cfg["overlap"],
        )

        model = model_factory(train_ds.num_channels)
        train_loader = DataLoader(
            train_ds, batch_size=train_config.batch_size, shuffle=True,
            num_workers=train_config.num_workers,
        )
        val_loader = DataLoader(
            val_ds, batch_size=train_config.batch_size,
            num_workers=train_config.num_workers,
        )
        test_loader = DataLoader(
            test_ds, batch_size=train_config.batch_size,
            num_workers=train_config.num_workers,
        )

        train_fold(model, train_loader, val_loader, train_config)
        metrics = evaluate(model, test_loader, device=train_config.device)
        fold_metrics.append(metrics)

        if verbose:
            print(
                f"  fold (test={test_subject}): "
                f"RMSE={metrics['rmse']:.3f}  R2={metrics['r2']:.3f}  "
                f"MAE={metrics['mae']:.3f}"
            )

    aggregated = aggregate_metrics(fold_metrics)
    aggregated["folds"] = fold_metrics
    return aggregated


def aggregate_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate per-fold metrics into mean and standard deviation."""
    if not fold_metrics:
        return {}
    keys = fold_metrics[0].keys()
    summary: Dict[str, Dict[str, float]] = {}
    for key in keys:
        values = np.array([m[key] for m in fold_metrics], dtype=np.float64)
        summary[key] = {"mean": float(values.mean()), "std": float(values.std())}
    return summary


def format_summary(summary: Dict[str, Dict[str, float]]) -> str:
    """Format an aggregated-metric dictionary as a readable single line."""
    order = ["rmse", "mae", "r2", "pcc", "nrmse"]
    parts = []
    for key in order:
        if key in summary and isinstance(summary[key], dict):
            parts.append(f"{key.upper()}={summary[key]['mean']:.3f}+/-{summary[key]['std']:.3f}")
    return "  ".join(parts)
