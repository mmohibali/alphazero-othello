"""PyTorch optimization loop for training AlphaZeroNet on ReplayBuffer samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from model.network import AlphaZeroNet, compute_alphazero_loss
from training.replay_buffer import ReplayBuffer


@dataclass(frozen=True)
class TrainConfig:
    """Optimization hyperparameters for each training generation."""

    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    train_steps: int = 200


@dataclass
class TrainMetrics:
    """Summary losses averaged over a training cycle."""

    total_loss: float
    policy_loss: float
    value_loss: float
    steps: int


def train_network(
    model: AlphaZeroNet,
    buffer: ReplayBuffer,
    config: TrainConfig,
    device: str | torch.device = "cpu",
    seed: Optional[int] = None,
) -> TrainMetrics:
    """Run `config.train_steps` AdamW gradient updates on mini-batches from `buffer`."""
    if len(buffer) == 0:
        raise ValueError("Cannot train on an empty ReplayBuffer.")

    device_t = torch.device(device)
    model.to(device_t)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.train_steps), eta_min=config.learning_rate * 0.1
    )
    rng = np.random.default_rng(seed)

    total_loss_acc = 0.0
    policy_loss_acc = 0.0
    value_loss_acc = 0.0

    for _ in range(config.train_steps):
        boards_np, masks_np, policies_np, values_np = buffer.sample(config.batch_size, rng)

        boards = torch.from_numpy(boards_np).to(device_t)
        masks = torch.from_numpy(masks_np).to(device_t)
        target_policies = torch.from_numpy(policies_np).to(device_t)
        target_values = torch.from_numpy(values_np).to(device_t)

        optimizer.zero_grad(set_to_none=True)
        policy_logits, pred_values = model(boards)
        total_loss, policy_loss, value_loss = compute_alphazero_loss(
            policy_logits=policy_logits,
            pred_values=pred_values,
            target_policies=target_policies,
            target_values=target_values,
            legal_masks=masks,
        )
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip_norm)
        optimizer.step()
        scheduler.step()

        total_loss_acc += float(total_loss.item())
        policy_loss_acc += float(policy_loss.item())
        value_loss_acc += float(value_loss.item())

    model.eval()
    steps = max(1, config.train_steps)
    return TrainMetrics(
        total_loss=total_loss_acc / steps,
        policy_loss=policy_loss_acc / steps,
        value_loss=value_loss_acc / steps,
        steps=config.train_steps,
    )