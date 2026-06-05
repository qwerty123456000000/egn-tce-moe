# EGN-TCE-MoE

Reference implementation of **EGN-TCE-MoE**, an Extension Gating Mixture-of-Experts
framework with biomechanically constrained temporal convolutional experts for
knee joint angle prediction in multi-scenario athletic gait.

The framework chains four components into a single end-to-end model:

1. a **multi-source convolutional backbone** that compresses a synchronised
   multi-sensor window into a phase-discriminative embedding;
2. an **Extension Gating Network (EGN)** that measures the extension distance
   between the embedding and each expert's elastic interval and produces sparse,
   physically interpretable routing weights through Top-k selection;
3. a pool of **Temporal Convolutional Experts (TCEs)** that perform dilated
   causal modelling of long-range gait dependencies; and
4. a **biomechanical constraint module** that enforces range-of-motion,
   angular-velocity and smoothness limits on the output.

The model is trained with a composite objective combining a root-mean-square
error term, a Switch-style load-balancing penalty and a temporal smoothness
penalty.


## Installation

The project targets Python 3.9+ and PyTorch 2.x.

```bash
# from the repository root
pip install -e .
```

Alternatively, install the dependencies and run with the sources on the path:

```bash
pip install -r requirements.txt
export PYTHONPATH=src
```


## Quick start

A self-contained smoke test exercises the entire pipeline on a small synthetic
problem and requires neither the datasets nor a GPU:

```bash
PYTHONPATH=src python scripts/smoke_test.py
```

To run the full leave-one-subject-out (LOSO) protocol on synthetic data:

```bash
python scripts/run_loso.py --config configs/camargo.yaml --synthetic
```

> The synthetic generator (`egn_tce_moe.data.synthetic`) exists purely to verify
> that the code runs end-to-end. It is **not** a substitute for the experimental
> recordings and must not be used to draw empirical conclusions.


## Data

Both the public Camargo 2021 benchmark and the self-built Athlete Knee
Kinematics (AKK) dataset are consumed through a common CSV schema, so the same
pipeline serves both. Export each subject's synchronised, time-aligned recording
to one CSV file:

```
data/<dataset>/<subject_id>.csv
```

Each CSV must contain:

| column        | meaning                                                        |
|---------------|----------------------------------------------------------------|
| `time`        | timestamp or sample index (used only for ordering)             |
| *sensor columns* | one column per sensor channel (any number, any names)       |
| `knee_angle`  | sagittal knee flexion–extension angle in degrees (the target)  |

Channels acquired at different native rates must be resampled to a common rate
before export; the pipeline then resamples every stream to a unified 100 Hz,
applies a fourth-order Butterworth low-pass filter (15 Hz cut-off), performs
leakage-free per-channel min–max normalisation using training-subject statistics
only, and segments the recordings into 200-sample windows with 50 % overlap.

Point `dataset.root` in the configuration files (`configs/camargo.yaml`,
`configs/akk.yaml`) at the corresponding directory, and set `dataset.fs_in` to
the native sampling rate of the exported CSVs.


## Reproducing the experiments

All entry points read their hyper-parameters from a YAML configuration file and
accept `--synthetic` for a dataset-free dry run. Replace `--synthetic` with a
configured `dataset.root` to run on real data.

**Comparison with baselines (Section 5.5).** Run the proposed model alone, a
single baseline, or the proposed model together with all thirteen baselines:

```bash
python scripts/run_loso.py --config configs/camargo.yaml                 # proposed model
python scripts/run_loso.py --config configs/camargo.yaml --model TCN-MHA # one baseline
python scripts/run_loso.py --config configs/akk.yaml --all --output results/akk.json
```

**Ablation study (Section 5.6).** Evaluate the full model and its five ablations
(without the EGN router, without the feature-scaling matrix, without the
biomechanical constraint module, without Top-k sparsity, and a single expert):

```bash
python scripts/run_ablation.py --config configs/camargo.yaml
```

**Sensitivity analysis (Section 5.7).** Sweep the expert-pool size `n`, the
number of activated experts `k`, and the smoothing factor `alpha`:

```bash
python scripts/run_sensitivity.py --config configs/camargo.yaml
python scripts/run_sensitivity.py --config configs/camargo.yaml --parameter top_k
```


## Repository structure

```
egn-tce-moe/
├── configs/                 # dataset / model / training configurations
│   ├── camargo.yaml
│   └── akk.yaml
├── scripts/                 # command-line entry points
│   ├── run_loso.py          # LOSO comparison with the baselines
│   ├── run_ablation.py      # ablation study
│   ├── run_sensitivity.py   # hyper-parameter sensitivity sweep
│   └── smoke_test.py        # dataset-free end-to-end check
├── src/egn_tce_moe/
│   ├── models/              # backbone, EGN, experts, constraints, full model
│   ├── baselines/           # thirteen comparison models and a registry
│   ├── data/                # loading, preprocessing, windowing, LOSO splits
│   ├── engine/              # training loop and evaluation
│   ├── losses.py            # composite training objective
│   ├── metrics.py           # RMSE, R2, PCC, NRMSE, MAE
│   ├── experiment.py        # reusable LOSO driver
│   ├── config.py            # configuration loading and object construction
│   └── utils.py             # seeding, parameter counting, latency measurement
├── tests/                   # forward-pass and component tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```


## Configuration

The model and optimisation hyper-parameters match the values reported in the
paper: an expert pool of `n = 8` with Top-k activation at `k = 2`, four-block
dilated causal experts with kernel size 5, AdamW with an initial learning rate
of `1e-3`, cosine-annealed schedule, weight decay `1e-4`, batch size 64, and a
maximum of 200 epochs with early stopping (patience 15) on the validation RMSE.
The biomechanical limits are a `[0°, 140°]` range, a `600°/s` angular-velocity
bound, and an exponential-smoothing factor of `0.20`. The composite-loss weights
are `lambda_balance = 0.05` and `lambda_smooth = 0.01`. Edit the YAML files to
change any of these.


## Tests

```bash
pip install -e ".[test]"
pytest
```


## Citation

If you use this code, please cite the accompanying paper:

```bibtex
@article{egn_tce_moe,
  title   = {An Extension Gating Mixture-of-Experts Framework with Biomechanically
             Constrained Temporal Convolutional Experts for Knee Joint Angle
             Prediction in Multi-Scenario Athletic Gait},
  author  = {The Authors},
  year    = {2025}
}
```


## License

Released under the MIT License. See [LICENSE](LICENSE).
