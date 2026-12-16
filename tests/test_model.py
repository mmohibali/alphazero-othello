"""Unit tests for the Dual-Head Policy/Value SE-ResNet and AlphaZero loss."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from engine.othello import ACTION_SPACE_SIZE, OthelloState
from model.network import (
    AlphaZeroNet,
    ModelConfig,
    compute_alphazero_loss,
    load_checkpoint,
    masked_softmax_np,
    save_checkpoint,
)


def test_forward_shapes_and_value_range() -> None:
    model = AlphaZeroNet()
    model.eval()

    x_single = torch.randn(1, 3, 8, 8)
    logits_1, val_1 = model(x_single)
    assert logits_1.shape == (1, ACTION_SPACE_SIZE)
    assert val_1.shape == (1, 1)
    assert -1.0 <= float(val_1.item()) <= 1.0

    x_batch = torch.randn(16, 3, 8, 8)
    logits_b, val_b = model(x_batch)
    assert logits_b.shape == (16, ACTION_SPACE_SIZE)
    assert val_b.shape == (16, 1)
    assert torch.all(val_b >= -1.0) and torch.all(val_b <= 1.0)


def test_parameter_budget_is_compact() -> None:
    model = AlphaZeroNet()
    params = model.count_parameters()
    # Target ~319k params (~1.3 MB ONNX) for fast CPU training & browser inference
    assert 200_000 < params < 450_000


def test_masked_softmax_numerical_stability_and_zero_illegal_mass() -> None:
    logits = np.array([1e4, -1e4, 1e4 - 1.0, 500.0, 0.0], dtype=np.float32)
    mask = np.array([1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    probs = masked_softmax_np(logits, mask)
    assert probs.dtype == np.float32
    assert np.isclose(probs.sum(), 1.0)
    assert probs[1] == 0.0 and probs[3] == 0.0 and probs[4] == 0.0
    assert probs[0] > probs[2] > 0.0

    # Empty legal mask must raise loudly
    with pytest.raises(ValueError, match="zero legal actions"):
        masked_softmax_np(logits, np.zeros_like(mask))


def test_predict_and_predict_batch_on_othello_state() -> None:
    model = AlphaZeroNet()
    state = OthelloState.initial()
    tensor = state.to_tensor()
    mask = state.legal_action_mask()

    priors, value = model.predict(tensor, mask)
    assert priors.shape == (ACTION_SPACE_SIZE,)
    assert np.isclose(priors.sum(), 1.0, atol=1e-5)
    assert np.all(priors[mask == 0] == 0.0)
    assert np.all(priors[mask == 1] > 0.0)
    assert -1.0 <= value <= 1.0

    # Batch prediction should match single prediction closely
    batch_priors, batch_vals = model.predict_batch(
        np.stack([tensor, tensor], axis=0),
        np.stack([mask, mask], axis=0),
    )
    assert batch_priors.shape == (2, ACTION_SPACE_SIZE)
    assert batch_vals.shape == (2,)
    assert np.allclose(batch_priors[0], priors, atol=1e-5)
    assert np.isclose(batch_vals[0], value, atol=1e-5)


def test_alphazero_loss_and_gradient_flow() -> None:
    model = AlphaZeroNet()
    model.train()

    batch_size = 8
    state = OthelloState.initial()
    x = torch.from_numpy(np.stack([state.to_tensor()] * batch_size))
    masks = torch.from_numpy(np.stack([state.legal_action_mask()] * batch_size))

    target_policies = masks / masks.sum(dim=-1, keepdim=True)
    target_values = torch.linspace(-1.0, 1.0, steps=batch_size)

    logits, pred_values = model(x)
    total_loss, policy_loss, value_loss = compute_alphazero_loss(
        logits, pred_values, target_policies, target_values, legal_masks=masks
    )

    assert torch.isfinite(total_loss)
    assert torch.isfinite(policy_loss)
    assert torch.isfinite(value_loss)
    assert torch.isclose(total_loss, policy_loss + value_loss)

    total_loss.backward()

    # Verify gradients reach every major submodule (stem, SE blocks, both heads)
    grad_norms = {
        name: param.grad.abs().sum().item()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    assert grad_norms["conv_in.weight"] > 0.0
    assert grad_norms["res_blocks.0.se.fc1.weight"] > 0.0
    assert grad_norms["policy_fc.weight"] > 0.0
    assert grad_norms["value_fc2.weight"] > 0.0


def test_checkpoint_roundtrip_bit_exact(tmp_path: Path) -> None:
    cfg = ModelConfig(channels=32, num_res_blocks=2, se_reduction=4)
    model = AlphaZeroNet(cfg)
    model.eval()

    ckpt_path = tmp_path / "gen_00.pt"
    save_checkpoint(model, ckpt_path, meta={"generation": 0, "elo": 1000.0})

    loaded, meta = load_checkpoint(ckpt_path)
    assert loaded.config == cfg
    assert meta == {"generation": 0, "elo": 1000.0}

    x = torch.randn(4, 3, 8, 8)
    with torch.no_grad():
        p1, v1 = model(x)
        p2, v2 = loaded(x)
    assert torch.equal(p1, p2)
    assert torch.equal(v1, v2)