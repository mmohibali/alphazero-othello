"""Unit and integration tests for ReplayBuffer, Self-Play (single & multiprocess),
and the ResNet Trainer.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from engine.othello import ACTION_SPACE_SIZE
from model.network import AlphaZeroNet, ModelConfig
from training.replay_buffer import ReplayBuffer
from training.self_play import SelfPlayConfig, generate_self_play_data, play_self_play_game
from training.trainer import TrainConfig, train_network


def test_replay_buffer_fifo_wrap_and_persistence(tmp_path: Path) -> None:
    buf = ReplayBuffer(capacity=10)
    assert len(buf) == 0

    # Insert 14 items into a capacity-10 ring buffer -> oldest 4 overwritten
    boards = np.zeros((14, 3, 8, 8), dtype=np.uint8)
    masks = np.ones((14, ACTION_SPACE_SIZE), dtype=np.uint8)
    policies = np.full((14, ACTION_SPACE_SIZE), 1.0 / ACTION_SPACE_SIZE, dtype=np.float32)
    values = np.arange(14, dtype=np.float32)

    buf.add_batch(boards[:6], masks[:6], policies[:6], values[:6])
    assert len(buf) == 6
    buf.add_batch(boards[6:], masks[6:], policies[6:], values[6:])
    assert len(buf) == 10
    assert set(buf.values.tolist()) == set(range(4, 14))

    rng = np.random.default_rng(7)
    sb, sm, sp, sv = buf.sample(batch_size=8, rng=rng)
    assert sb.shape == (8, 3, 8, 8) and sb.dtype == np.float32
    assert sm.shape == (8, ACTION_SPACE_SIZE) and sm.dtype == np.float32
    assert sp.shape == (8, ACTION_SPACE_SIZE) and sp.dtype == np.float32
    assert sv.shape == (8,) and sv.dtype == np.float32

    # Disk roundtrip
    save_path = tmp_path / "buffer.npz"
    buf.save(save_path)
    loaded = ReplayBuffer.load(save_path)
    assert len(loaded) == len(buf)
    assert np.array_equal(loaded.values[: len(loaded)], buf.values[: len(buf)])


def test_single_self_play_game_d4_augmentation_and_invariants() -> None:
    tiny_model = AlphaZeroNet(ModelConfig(channels=16, num_res_blocks=1)).eval()
    cfg = SelfPlayConfig(
        num_simulations=8,
        mcts_batch_size=4,
        temp_drop_move=8,
        use_d4_augmentation=True,
    )

    boards, masks, policies, values, winner, move_count = play_self_play_game(
        evaluator=tiny_model, config=cfg, seed=123
    )

    assert move_count >= 10
    assert boards.shape == (move_count * 8, 3, 8, 8)
    assert masks.shape == (move_count * 8, ACTION_SPACE_SIZE)
    assert policies.shape == (move_count * 8, ACTION_SPACE_SIZE)
    assert values.shape == (move_count * 8,)
    assert winner in (-1, 0, 1)

    # Policy distributions must sum to 1.0 and put zero mass on illegal moves
    assert np.allclose(policies.sum(axis=-1), 1.0, atol=1e-5)
    assert np.all(policies[masks == 0] == 0.0)
    assert set(np.unique(values).tolist()).issubset({-1.0, 0.0, 1.0})


def test_multiprocess_self_play_windows_spawn() -> None:
    tiny_model = AlphaZeroNet(ModelConfig(channels=16, num_res_blocks=1)).eval()
    cfg = SelfPlayConfig(num_simulations=6, mcts_batch_size=2, use_d4_augmentation=True)

    batch = generate_self_play_data(
        model=tiny_model,
        num_games=2,
        config=cfg,
        num_workers=2,
        seed=99,
    )

    assert batch.num_games == 2
    assert batch.black_wins + batch.white_wins + batch.draws == 2
    assert batch.boards.shape[0] == batch.total_moves * 8
    assert batch.policies.shape[0] == batch.boards.shape[0]


def test_trainer_decreases_loss_on_self_play_buffer() -> None:
    torch.manual_seed(0)
    tiny_model = AlphaZeroNet(ModelConfig(channels=16, num_res_blocks=1)).eval()
    sp_cfg = SelfPlayConfig(num_simulations=8, mcts_batch_size=4, use_d4_augmentation=True)

    batch = generate_self_play_data(
        model=tiny_model, num_games=1, config=sp_cfg, num_workers=1, seed=5
    )
    buf = ReplayBuffer(capacity=2000)
    buf.add_batch(batch.boards, batch.legal_masks, batch.policies, batch.values)

    # Measure initial loss vs post-training loss
    first = train_network(
        tiny_model,
        buf,
        TrainConfig(batch_size=32, learning_rate=5e-3, train_steps=2),
        seed=1,
    )
    later = train_network(
        tiny_model,
        buf,
        TrainConfig(batch_size=32, learning_rate=5e-3, train_steps=25),
        seed=2,
    )

    assert np.isfinite(later.total_loss)
    assert later.total_loss < first.total_loss