"""Forward-pass and component tests for the EGN-TCE-MoE framework."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from egn_tce_moe.baselines import available_baselines, build_baseline
from egn_tce_moe.losses import CompositeLoss, load_balance_loss
from egn_tce_moe.metrics import compute_all
from egn_tce_moe.models import EGNTCEMoE
from egn_tce_moe.models.extension import extension_distance, signed_extension_distance

BATCH, TIME, CHANNELS = 4, 200, 16


@pytest.fixture
def window() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(BATCH, TIME, CHANNELS)


def test_proposed_forward_shapes(window: torch.Tensor) -> None:
    model = EGNTCEMoE(in_dim=CHANNELS)
    out = model(window)
    assert out["prediction"].shape == (BATCH, TIME)
    assert out["raw"].shape == (BATCH, TIME)
    assert out["gate"].shape == (BATCH, model.num_experts)
    assert out["score"].shape == (BATCH, model.num_experts)
    assert out["ood"].shape == (BATCH,)


def test_gate_is_sparse_and_normalised(window: torch.Tensor) -> None:
    model = EGNTCEMoE(in_dim=CHANNELS, num_experts=8, top_k=2)
    gate = model(window)["gate"]
    # At most top_k non-zero entries per row, summing to one.
    assert torch.all((gate > 0).sum(dim=1) <= 2)
    assert torch.allclose(gate.sum(dim=1), torch.ones(BATCH), atol=1e-5)


def test_constraint_bounds(window: torch.Tensor) -> None:
    model = EGNTCEMoE(in_dim=CHANNELS, angle_min=0.0, angle_max=140.0,
                      max_velocity_deg_s=600.0, sampling_rate=100.0)
    pred = model(window)["prediction"]
    assert pred.min().item() >= -1e-4
    assert pred.max().item() <= 140.0 + 1e-4
    step = (pred[:, 1:] - pred[:, :-1]).abs().max().item()
    assert step <= 6.0 + 1e-3


@pytest.mark.parametrize("name", available_baselines())
def test_baseline_forward_shapes(name: str, window: torch.Tensor) -> None:
    out = build_baseline(name, CHANNELS)(window)
    assert out["prediction"].shape == (BATCH, TIME)


@pytest.mark.parametrize("overrides", [
    {"router": "softmax"},
    {"feature_scaling": False},
    {"use_constraint": False},
    {"dense": True},
    {"num_experts": 1, "top_k": 1},
])
def test_ablation_variants_forward(overrides: dict, window: torch.Tensor) -> None:
    out = EGNTCEMoE(in_dim=CHANNELS, **overrides)(window)
    assert out["prediction"].shape == (BATCH, TIME)


def test_backward_pass(window: torch.Tensor) -> None:
    model = EGNTCEMoE(in_dim=CHANNELS)
    target = torch.rand(BATCH, TIME) * 60.0
    loss, components = CompositeLoss(model.num_experts)(model(window), target)
    loss.backward()
    assert torch.isfinite(loss)
    assert "balance" in components
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no gradients were produced"


def test_extension_distance_properties() -> None:
    optimum = torch.zeros(1, 3)
    lower = torch.full((1, 3), -2.0)
    upper = torch.full((1, 3), 2.0)
    at_optimum = extension_distance(torch.zeros(1, 3), optimum, lower, upper)
    at_boundary = extension_distance(torch.full((1, 3), 2.0), optimum, lower, upper)
    assert torch.allclose(at_optimum, torch.zeros_like(at_optimum), atol=1e-4)
    assert torch.allclose(at_boundary, torch.ones_like(at_boundary), atol=1e-3)
    signed = signed_extension_distance(torch.full((1, 3), 1.0), optimum, lower, upper)
    assert torch.all(signed < 0.0)  # interior point


def test_load_balance_loss_non_negative() -> None:
    score = torch.randn(BATCH, 8)
    gate = torch.zeros(BATCH, 8)
    gate[:, :2] = 0.5
    value = load_balance_loss(score, gate, num_experts=8)
    assert value.item() >= 0.0


def test_metrics_perfect_prediction() -> None:
    y = np.linspace(0.0, 100.0, 400)
    result = compute_all(y, y)
    assert result["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert result["r2"] == pytest.approx(1.0, abs=1e-9)
    assert result["pcc"] == pytest.approx(1.0, abs=1e-6)
