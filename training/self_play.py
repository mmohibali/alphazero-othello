"""Self-play game generation with D4 symmetry augmentation and Windows-safe multiprocessing."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from engine.othello import (
    ACTION_SPACE_SIZE,
    BLACK,
    PASS_ACTION,
    OthelloState,
    get_d4_symmetries,
)
from mcts.search import BatchEvaluator, MCTS, MCTSConfig
from model.network import AlphaZeroNet, ModelConfig


@dataclass(frozen=True)
class SelfPlayConfig:
    """Hyperparameters governing self-play episode generation."""

    num_simulations: int = 64
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    fpu_reduction: float = 0.2
    mcts_batch_size: int = 4
    temp_drop_move: int = 16
    use_d4_augmentation: bool = True

    def to_mcts_config(self) -> MCTSConfig:
        return MCTSConfig(
            num_simulations=self.num_simulations,
            c_puct=self.c_puct,
            dirichlet_alpha=self.dirichlet_alpha,
            dirichlet_epsilon=self.dirichlet_epsilon,
            fpu_reduction=self.fpu_reduction,
            batch_size=self.mcts_batch_size,
        )


@dataclass
class SelfPlayBatch:
    """Vectorized self-play dataset ready to insert into ReplayBuffer."""

    boards: np.ndarray       # (N, 3, 8, 8) uint8
    legal_masks: np.ndarray  # (N, 65) uint8
    policies: np.ndarray     # (N, 65) float32
    values: np.ndarray       # (N,) float32
    num_games: int
    black_wins: int
    white_wins: int
    draws: int
    total_moves: int


def _legal_mask_from_tensor(board_tensor: np.ndarray) -> np.ndarray:
    """Derive exact (65,) binary legal action mask from canonical board plane 2."""
    mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.uint8)
    move_plane = board_tensor[2].reshape(-1)
    if move_plane.sum() > 0:
        mask[:64] = (move_plane > 0).astype(np.uint8)
    else:
        mask[PASS_ACTION] = 1
    return mask


def play_self_play_game(
    evaluator: BatchEvaluator,
    config: SelfPlayConfig,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Play one complete self-play game and return augmented training arrays.

    Returns:
        (boards, legal_masks, policies, values, winner, move_count)
        where `winner` is +1 (Black), -1 (White), or 0 (Draw).
    """
    state = OthelloState.initial()
    mcts = MCTS(evaluator=evaluator, config=config.to_mcts_config(), seed=seed)

    # Store (canonical_tensor, mcts_visit_policy, active_player) for each ply
    trajectory: List[Tuple[np.ndarray, np.ndarray, int]] = []
    move_idx = 0

    while not state.is_terminal():
        temp = 1.0 if move_idx < config.temp_drop_move else 0.0
        result = mcts.search(state, temperature=temp, add_noise=True)

        # Always store the un-sharpened visit distribution (temp=1.0) as the policy
        # target so the neural network learns calibrated relative move probabilities
        visit_sum = float(result.visit_counts.sum())
        target_policy = (result.visit_counts / visit_sum).astype(np.float32)

        trajectory.append((state.to_tensor(), target_policy, state.current_player))

        action = result.best_action
        state = state.apply_action(action)
        mcts.advance_root(action)
        move_idx += 1

    # Determine absolute game winner (+1 = Black, -1 = White, 0 = Draw)
    b_score, w_score = state.score()
    if b_score > w_score:
        winner = BLACK
    elif w_score > b_score:
        winner = -BLACK
    else:
        winner = 0

    boards_list: List[np.ndarray] = []
    masks_list: List[np.ndarray] = []
    policies_list: List[np.ndarray] = []
    values_list: List[float] = []

    for board_tensor, target_policy, player_to_move in trajectory:
        # Outcome z from the perspective of `player_to_move`
        z = float(winner * player_to_move)
        if config.use_d4_augmentation:
            for sym_board, sym_pol in get_d4_symmetries(board_tensor, target_policy):
                boards_list.append(sym_board.astype(np.uint8))
                masks_list.append(_legal_mask_from_tensor(sym_board))
                policies_list.append(sym_pol)
                values_list.append(z)
        else:
            boards_list.append(board_tensor.astype(np.uint8))
            masks_list.append(_legal_mask_from_tensor(board_tensor))
            policies_list.append(target_policy)
            values_list.append(z)

    return (
        np.stack(boards_list, axis=0),
        np.stack(masks_list, axis=0),
        np.stack(policies_list, axis=0),
        np.array(values_list, dtype=np.float32),
        winner,
        move_idx,
    )


def _worker_play_games(
    args: Tuple[Dict[str, Any], Dict[str, torch.Tensor], SelfPlayConfig, int, int]
) -> SelfPlayBatch:
    """Top-level worker entrypoint (picklable under Windows 'spawn')."""
    model_cfg_dict, state_dict, sp_config, num_games, base_seed = args

    # Prevent PyTorch OpenMP thread oversubscription across parallel worker processes
    torch.set_num_threads(1)

    model = AlphaZeroNet(ModelConfig.from_dict(model_cfg_dict))
    model.load_state_dict(state_dict)
    model.eval()

    all_boards: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []
    all_policies: List[np.ndarray] = []
    all_values: List[np.ndarray] = []
    black_wins = white_wins = draws = total_moves = 0

    for i in range(num_games):
        b, m, p, v, winner, moves = play_self_play_game(
            evaluator=model,
            config=sp_config,
            seed=base_seed + i,
        )
        all_boards.append(b)
        all_masks.append(m)
        all_policies.append(p)
        all_values.append(v)
        total_moves += moves
        if winner == BLACK:
            black_wins += 1
        elif winner == -BLACK:
            white_wins += 1
        else:
            draws += 1

    return SelfPlayBatch(
        boards=np.concatenate(all_boards, axis=0),
        legal_masks=np.concatenate(all_masks, axis=0),
        policies=np.concatenate(all_policies, axis=0),
        values=np.concatenate(all_values, axis=0),
        num_games=num_games,
        black_wins=black_wins,
        white_wins=white_wins,
        draws=draws,
        total_moves=total_moves,
    )


def generate_self_play_data(
    model: AlphaZeroNet,
    num_games: int,
    config: SelfPlayConfig,
    num_workers: int = 1,
    seed: int = 42,
) -> SelfPlayBatch:
    """Generate `num_games` self-play games sequentially or across CPU worker processes."""
    if num_games <= 0:
        raise ValueError(f"num_games must be positive, got {num_games}")

    model.eval()
    effective_workers = max(1, min(num_workers, num_games))

    if effective_workers == 1:
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return _worker_play_games(
            (model.config.to_dict(), cpu_state, config, num_games, seed)
        )

    # Split games evenly across workers
    base_count, remainder = divmod(num_games, effective_workers)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    cfg_dict = model.config.to_dict()

    tasks = []
    seed_cursor = seed
    for w in range(effective_workers):
        count = base_count + (1 if w < remainder else 0)
        tasks.append((cfg_dict, cpu_state, config, count, seed_cursor))
        seed_cursor += count * 1009

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=effective_workers, mp_context=ctx) as pool:
        batches = list(pool.map(_worker_play_games, tasks))

    return SelfPlayBatch(
        boards=np.concatenate([b.boards for b in batches], axis=0),
        legal_masks=np.concatenate([b.legal_masks for b in batches], axis=0),
        policies=np.concatenate([b.policies for b in batches], axis=0),
        values=np.concatenate([b.values for b in batches], axis=0),
        num_games=sum(b.num_games for b in batches),
        black_wins=sum(b.black_wins for b in batches),
        white_wins=sum(b.white_wins for b in batches),
        draws=sum(b.draws for b in batches),
        total_moves=sum(b.total_moves for b in batches),
    )