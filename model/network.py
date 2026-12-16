"""Compact Dual-Head Policy/Value SE-ResNet for 8x8 Othello.

Architecture:
    - Stem: 3x3 Conv(3 -> C) + BatchNorm + ReLU
    - Backbone: N Residual Blocks with Squeeze-and-Excitation (global board context)
    - Policy Head: 1x1 Conv(C -> 2) + BN + ReLU + Linear(128 -> 65 logits)
    - Value Head:  1x1 Conv(C -> 1) + BN + ReLU + Linear(64 -> C) + ReLU + Linear(C -> 1) + Tanh

All operations use ONNX-friendly primitives (no AdaptiveAvgPool or dynamic control flow)
for seamless browser deployment via ONNX Runtime Web.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.othello import ACTION_SPACE_SIZE, NUM_SQUARES


@dataclass(frozen=True)
class ModelConfig:
    """Serializable architecture hyperparameters saved inside checkpoints."""

    in_channels: int = 3
    channels: int = 64
    num_res_blocks: int = 4
    se_reduction: int = 4
    action_size: int = ACTION_SPACE_SIZE

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ModelConfig:
        return cls(**data)


class SqueezeExcitation(nn.Module):
    """Channel-wise attention giving the 3x3 conv tower global 8x8 board awareness."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global average pooling via mean() exports cleanly to all ONNX opsets
        squeeze = x.mean(dim=(2, 3))
        scale = F.relu(self.fc1(squeeze), inplace=True)
        scale = torch.sigmoid(self.fc2(scale)).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class ResidualBlock(nn.Module):
    """Pre-exit residual block with Squeeze-and-Excitation."""

    def __init__(self, channels: int, se_reduction: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SqueezeExcitation(channels, reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.relu(out + x, inplace=True)


def masked_softmax_np(logits: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    """Numerically stable softmax restricted strictly to legal actions.

    Works for both 1D (65,) and batched 2D (B, 65) arrays.
    Illegal actions receive exact 0.0 probability.
    """
    logits_f = np.asarray(logits, dtype=np.float64)
    mask_bool = np.asarray(legal_mask) > 0

    if not np.all(np.any(mask_bool, axis=-1)):
        raise ValueError("Legal mask contains a row with zero legal actions.")

    masked_logits = np.where(mask_bool, logits_f, -1e9)
    max_val = np.max(masked_logits, axis=-1, keepdims=True)
    exp_vals = np.where(mask_bool, np.exp(masked_logits - max_val), 0.0)
    sum_exp = np.sum(exp_vals, axis=-1, keepdims=True)
    return (exp_vals / sum_exp).astype(np.float32)


class AlphaZeroNet(nn.Module):
    """Dual-head Policy/Value SE-ResNet."""

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config.channels

        # Shared convolutional trunk
        self.conv_in = nn.Conv2d(
            self.config.in_channels, c, kernel_size=3, padding=1, bias=False
        )
        self.bn_in = nn.BatchNorm2d(c)
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(c, se_reduction=self.config.se_reduction) for _ in range(self.config.num_res_blocks)]
        )

        # Policy Head -> 65 raw logits (64 squares + pass)
        self.policy_conv = nn.Conv2d(c, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * NUM_SQUARES, self.config.action_size)

        # Value Head -> scalar win expectation in [-1, 1]
        self.value_conv = nn.Conv2d(c, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(NUM_SQUARES, c)
        self.value_fc2 = nn.Linear(c, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming initialization for ReLU convs and small zero-centered head outputs."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Keep initial policy uniform-ish and initial value near 0.0 for stable early self-play
        nn.init.zeros_(self.policy_fc.bias)
        nn.init.uniform_(self.value_fc2.weight, -0.01, 0.01)
        nn.init.zeros_(self.value_fc2.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Float tensor of shape (B, 3, 8, 8).

        Returns:
            policy_logits: shape (B, 65) raw unnormalized action scores.
            value: shape (B, 1) estimated outcome in [-1, 1].
        """
        h = F.relu(self.bn_in(self.conv_in(x)), inplace=True)
        for block in self.res_blocks:
            h = block(h)

        # Policy branch
        p = F.relu(self.policy_bn(self.policy_conv(h)), inplace=True)
        p = torch.flatten(p, start_dim=1)
        policy_logits = self.policy_fc(p)

        # Value branch
        v = F.relu(self.value_bn(self.value_conv(h)), inplace=True)
        v = torch.flatten(v, start_dim=1)
        v = F.relu(self.value_fc1(v), inplace=True)
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @torch.no_grad()
    def predict(
        self, board_tensor: np.ndarray, legal_mask: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Evaluate a single canonical board state for MCTS leaf expansion.

        Args:
            board_tensor: shape (3, 8, 8) float32 array.
            legal_mask: shape (65,) binary float32 mask.

        Returns:
            (priors, value) where priors has shape (65,) summing to 1.0 over legal moves
            and value is a Python float in [-1.0, 1.0].
        """
        was_training = self.training
        self.eval()
        try:
            x = torch.from_numpy(board_tensor).unsqueeze(0).to(self.device)
            logits, val = self.forward(x)
            priors = masked_softmax_np(logits.squeeze(0).cpu().numpy(), legal_mask)
            return priors, float(val.item())
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def predict_batch(
        self, board_tensors: np.ndarray, legal_masks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate a batch of canonical states simultaneously.

        Args:
            board_tensors: shape (B, 3, 8, 8) float32 array.
            legal_masks: shape (B, 65) binary float32 array.

        Returns:
            (priors, values) with shapes (B, 65) and (B,).
        """
        was_training = self.training
        self.eval()
        try:
            x = torch.from_numpy(board_tensors).to(self.device)
            logits, vals = self.forward(x)
            priors = masked_softmax_np(logits.cpu().numpy(), legal_masks)
            return priors, vals.squeeze(-1).cpu().numpy().astype(np.float32)
        finally:
            if was_training:
                self.train()


def compute_alphazero_loss(
    policy_logits: torch.Tensor,
    pred_values: torch.Tensor,
    target_policies: torch.Tensor,
    target_values: torch.Tensor,
    legal_masks: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute AlphaZero joint policy + value loss.

    L = MSE(z, v) - sum_a pi_a * log(p_a)

    If `legal_masks` is supplied, illegal logits are masked before log_softmax so
    policy gradients focus purely on distinguishing among legal moves.
    """
    if legal_masks is not None:
        masked_logits = policy_logits.masked_fill(legal_masks <= 0, -1e9)
    else:
        masked_logits = policy_logits

    log_probs = F.log_softmax(masked_logits, dim=-1)
    # Zero out masked entries before multiplying so 0 * (-1e9) never produces NaN
    if legal_masks is not None:
        log_probs = torch.where(legal_masks > 0, log_probs, torch.zeros_like(log_probs))

    policy_loss = -(target_policies * log_probs).sum(dim=-1).mean()
    value_loss = F.mse_loss(pred_values.squeeze(-1), target_values)
    total_loss = policy_loss + value_loss
    return total_loss, policy_loss, value_loss


def save_checkpoint(
    model: AlphaZeroNet,
    path: str | Path,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Save model weights, config, and optional training metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.config.to_dict(),
        "state_dict": model.state_dict(),
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> Tuple[AlphaZeroNet, Dict[str, Any]]:
    """Load an AlphaZeroNet checkpoint and return `(model, meta)` in eval mode."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    config = ModelConfig.from_dict(payload["config"])
    model = AlphaZeroNet(config).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("meta", {})