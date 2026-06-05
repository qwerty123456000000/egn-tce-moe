"""Quick end-to-end smoke test.

Exercises the full stack on a tiny synthetic problem without requiring the real
datasets or a GPU.  It verifies that (i) the proposed model and every baseline
produce correctly shaped predictions, (ii) the biomechanical constraints are
respected, and (iii) a few optimisation steps reduce the training loss.

Run with::

    PYTHONPATH=src python scripts/smoke_test.py
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from egn_tce_moe.baselines import available_baselines, build_baseline
from egn_tce_moe.data import WindowDataset, make_synthetic_subjects
from egn_tce_moe.data.preprocessing import sliding_windows
from egn_tce_moe.losses import CompositeLoss
from egn_tce_moe.models import EGNTCEMoE
from egn_tce_moe.utils import count_parameters, set_seed

BATCH, TIME, CHANNELS = 8, 200, 24


def _tiny_dataset() -> WindowDataset:
    records = make_synthetic_subjects(num_subjects=2, num_channels=CHANNELS, duration_s=12.0)
    windows, targets = [], []
    for signals, target in records.values():
        x, y = sliding_windows(signals, target, window=TIME, overlap=0.5)
        windows.append(x)
        targets.append(y)
    import numpy as np

    return WindowDataset(np.concatenate(windows), np.concatenate(targets))


def check_shapes() -> None:
    print("[1/4] Checking output shapes ...")
    x = torch.randn(BATCH, TIME, CHANNELS)
    model = EGNTCEMoE(in_dim=CHANNELS)
    out = model(x)
    assert out["prediction"].shape == (BATCH, TIME), out["prediction"].shape
    assert out["gate"].shape == (BATCH, model.num_experts)
    assert out["score"].shape == (BATCH, model.num_experts)
    assert out["ood"].shape == (BATCH,)
    print(f"      proposed model OK ({count_parameters(model):,} parameters)")


def check_constraints() -> None:
    print("[2/4] Checking biomechanical constraints ...")
    x = torch.randn(BATCH, TIME, CHANNELS)
    model = EGNTCEMoE(in_dim=CHANNELS, angle_min=0.0, angle_max=140.0,
                      max_velocity_deg_s=600.0, sampling_rate=100.0)
    pred = model(x)["prediction"]
    assert pred.min() >= 0.0 - 1e-4 and pred.max() <= 140.0 + 1e-4
    velocity = (pred[:, 1:] - pred[:, :-1]).abs().max().item()
    assert velocity <= 6.0 + 1e-3, velocity  # 600 deg/s at 100 Hz = 6 deg/step
    print("      range and angular-velocity limits respected")


def check_baselines() -> None:
    print("[3/4] Checking every baseline ...")
    x = torch.randn(BATCH, TIME, CHANNELS)
    for name in available_baselines():
        out = build_baseline(name, CHANNELS)(x)
        assert out["prediction"].shape == (BATCH, TIME), (name, out["prediction"].shape)
        print(f"      {name:<18} OK")


def check_training_reduces_loss() -> None:
    print("[4/4] Checking that training reduces the loss ...")
    set_seed(0)
    dataset = _tiny_dataset()
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=True)
    model = EGNTCEMoE(in_dim=dataset.num_channels)
    criterion = CompositeLoss(model.num_experts)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    losses = []
    for epoch in range(8):
        epoch_loss = 0.0
        for windows, targets in loader:
            optimizer.zero_grad()
            loss, _ = criterion(model(windows), targets)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
        losses.append(epoch_loss / len(loader))

    print(f"      first-epoch loss = {losses[0]:.3f}, last-epoch loss = {losses[-1]:.3f}")
    assert losses[-1] < losses[0], "training did not reduce the loss"


def main() -> None:
    check_shapes()
    check_constraints()
    check_baselines()
    check_training_reduces_loss()
    print("\nAll smoke-test checks passed.")


if __name__ == "__main__":
    main()
