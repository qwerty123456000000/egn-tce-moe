"""Run the sensitivity analysis of Section 5.7.

Three hyper-parameters are swept independently while the others are held at
their configuration defaults:

* the expert-pool size ``n`` in {4, 6, 8, 10, 12};
* the number of activated experts ``k`` in {1, 2, 3, 4};
* the exponential-smoothing factor ``alpha`` in {0.10, 0.15, 0.20, 0.25, 0.30}.

Example::

    python scripts/run_sensitivity.py --config configs/camargo.yaml
    python scripts/run_sensitivity.py --config configs/camargo.yaml --synthetic
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from egn_tce_moe.config import build_model, build_train_config, load_config
from egn_tce_moe.experiment import load_records, run_loso_experiment
from egn_tce_moe.utils import set_seed

SWEEPS = {
    "num_experts": [4, 6, 8, 10, 12],
    "top_k": [1, 2, 3, 4],
    "smoothing": [0.10, 0.15, 0.20, 0.25, 0.30],
}


def resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[info] CUDA unavailable; running on CPU.")
        return "cpu"
    return requested


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use the synthetic generator instead of CSV data (verification only).")
    parser.add_argument("--synthetic-subjects", type=int, default=6)
    parser.add_argument("--parameter", choices=sorted(SWEEPS), default=None,
                        help="Sweep a single hyper-parameter (default: all three).")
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

    parameters = [args.parameter] if args.parameter else list(SWEEPS)
    results = {}
    for parameter in parameters:
        results[parameter] = {}
        print(f"\n=== sweep over {parameter} ===")
        for value in SWEEPS[parameter]:
            overrides = {parameter: value}
            # k cannot exceed the pool size; clamp for the dense extreme.
            if parameter == "top_k":
                overrides["top_k"] = min(value, config["model"]["num_experts"])
            factory = lambda d, ov=overrides: build_model(d, config["model"], **ov)
            summary = run_loso_experiment(
                records, config["dataset"], train_config, factory,
                seed=seed, verbose=False,
            )
            rmse = summary["rmse"]["mean"]
            results[parameter][str(value)] = rmse
            print(f"  {parameter}={value:<6} RMSE={rmse:.3f}")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as handle:
            json.dump(results, handle, indent=2)
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
