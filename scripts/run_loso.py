"""Run leave-one-subject-out cross-validation for the proposed model and,
optionally, the baseline models.

Examples
--------
Proposed model on the Camargo configuration::

    python scripts/run_loso.py --config configs/camargo.yaml

Quick end-to-end check on synthetic data (no real dataset required)::

    python scripts/run_loso.py --config configs/camargo.yaml --synthetic

Proposed model and all thirteen baselines, writing a results table to JSON::

    python scripts/run_loso.py --config configs/akk.yaml --all --output results/akk.json
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from egn_tce_moe.baselines import available_baselines, build_baseline
from egn_tce_moe.config import build_model, build_train_config, load_config
from egn_tce_moe.experiment import format_summary, load_records, run_loso_experiment
from egn_tce_moe.utils import set_seed


def resolve_device(requested: str) -> str:
    """Fall back to CPU when the requested CUDA device is unavailable."""
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[info] CUDA unavailable; running on CPU.")
        return "cpu"
    return requested


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use the synthetic generator instead of CSV data (verification only).")
    parser.add_argument("--synthetic-subjects", type=int, default=6,
                        help="Number of synthetic subjects when --synthetic is set.")
    parser.add_argument("--model", default="egn-tce-moe",
                        help="Model to run: 'egn-tce-moe' or a baseline name.")
    parser.add_argument("--all", action="store_true",
                        help="Run the proposed model and every registered baseline.")
    parser.add_argument("--output", default=None, help="Optional path to write the results as JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["train"].get("seed", 42))
    set_seed(seed)

    device = resolve_device(config["train"].get("device", "cpu"))
    train_config = build_train_config(config["train"], device=device)
    records = load_records(config["dataset"], args.synthetic, args.synthetic_subjects)

    # Build the list of (name, factory) pairs to evaluate.
    runs = []
    if args.all:
        runs.append(("EGN-TCE-MoE", lambda d: build_model(d, config["model"])))
        for name in available_baselines():
            runs.append((name, lambda d, n=name: build_baseline(n, d)))
    elif args.model == "egn-tce-moe":
        runs.append(("EGN-TCE-MoE", lambda d: build_model(d, config["model"])))
    else:
        runs.append((args.model, lambda d, n=args.model: build_baseline(n, d)))

    results = {}
    for name, factory in runs:
        print(f"\n=== {name} ===")
        summary = run_loso_experiment(
            records, config["dataset"], train_config, factory, seed=seed
        )
        results[name] = summary
        print(f"  -> {format_summary(summary)}")

    print("\n========================= Summary =========================")
    print(f"{'Method':<22}{'RMSE':>10}{'R2':>10}{'MAE':>10}")
    for name, summary in sorted(results.items(), key=lambda kv: kv[1]["rmse"]["mean"]):
        print(
            f"{name:<22}{summary['rmse']['mean']:>10.3f}"
            f"{summary['r2']['mean']:>10.3f}{summary['mae']['mean']:>10.3f}"
        )

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as handle:
            json.dump(results, handle, indent=2)
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
