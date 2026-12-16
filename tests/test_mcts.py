"""Unit tests for PUCT MCTS: tactical puzzles, forced pass, Dirichlet noise,
virtual-loss batching, tree reuse, and AlphaZeroNet integration.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
import pytest

from engine.othello import (
    ACTION_SPACE_SIZE,
    BLACK,
    PASS_ACTION,
    OthelloState,
    algebraic_to_action,
)
from mcts.search import MCTS, MCTSConfig, visit_counts_to_policy
from model.network import AlphaZeroNet


class UniformEvaluator:
    """Blind oracle returning uniform legal priors and 0.0 value for tactical tests."""

    def __init__(self) -> None:
        self.batch_calls: int = 0
        self.total_boards: int = 0

    def predict_batch(
        self, board_tensors: np.ndarray, legal_masks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.batch_calls += 1
        self.total_boards += board_tensors.shape[0]
        sums = legal_masks.sum(axis=-1, keepdims=True)
        priors = (legal_masks / sums).astype(np.float32)
        values = np.zeros(board_tensors.shape[0], dtype=np.float32)
        return priors, values


def _make_one_ply_tactical_state() -> Tuple[OthelloState, int, int]:
    """Construct a position with two legal moves:
    - `h2` (bit 15): immediate 1-ply terminal 9-4 win (flips b2..g2; a8..d8 isolated).
    - `f1` (bit 5): non-terminal suboptimal move that lets White counter at h2.
    """
    black_bb = (1 << 8) | (1 << 23)  # a2, h3
    white_bb = (
        (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14)  # b2..g2
        | (1 << 56) | (1 << 57) | (1 << 58) | (1 << 59)  # isolated a8..d8
    )
    state = OthelloState(player_bb=black_bb, opp_bb=white_bb, current_player=BLACK)

    win_action = algebraic_to_action("h2")  # bit 15 -> 9-4 immediate terminal win
    alt_action = algebraic_to_action("f1")  # bit 5 -> flips only g2, White replies h2

    assert set(state.legal_actions()) == {win_action, alt_action}
    after_win = state.apply_action(win_action)
    assert after_win.is_terminal() and after_win.terminal_value() == -1.0  # White lost
    assert after_win.score() == (9, 4)
    return state, win_action, alt_action


def _make_two_ply_trap_state() -> Tuple[OthelloState, int, int]:
    """Construct a 2-ply tactical trap on row 1:
    - `h1` (bit 7): forces White to pass, then Black plays b1 for a 6-0 win.
    - `b1` (bit 1): trap! White immediately plays a1 for a 0-7 wipeout.
    """
    black_bb = 1 << 3  # d1
    white_bb = (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6)  # c1, e1, f1, g1
    state = OthelloState(player_bb=black_bb, opp_bb=white_bb, current_player=BLACK)

    win_action = algebraic_to_action("h1")
    trap_action = algebraic_to_action("b1")

    assert set(state.legal_actions()) == {win_action, trap_action}
    after_trap = state.apply_action(trap_action)
    assert not after_trap.is_terminal()
    assert after_trap.legal_actions() == [algebraic_to_action("a1")]
    after_reply = after_trap.apply_action(algebraic_to_action("a1"))
    assert after_reply.is_terminal() and after_reply.score() == (0, 7)
    return state, win_action, trap_action

@pytest.mark.parametrize("batch_size", [1, 8])
def test_mcts_finds_forced_one_ply_win(batch_size: int) -> None:
    state, win_action, alt_action = _make_one_ply_tactical_state()
    evaluator = UniformEvaluator()
    cfg = MCTSConfig(num_simulations=40, batch_size=batch_size, c_puct=1.5)
    mcts = MCTS(evaluator, config=cfg, seed=7)

    result = mcts.search(state, temperature=0.0, add_noise=False)

    assert result.best_action == win_action
    assert result.visit_counts[win_action] > result.visit_counts[alt_action]
    assert result.visit_counts.sum() == 40
    assert result.q_values[win_action] == pytest.approx(1.0)
    assert result.q_values[alt_action] <= 0.0
    assert result.root_value > 0.6


@pytest.mark.parametrize("batch_size", [1, 4])
def test_mcts_avoids_two_ply_wipeout_trap(batch_size: int) -> None:
    state, win_action, trap_action = _make_two_ply_trap_state()
    evaluator = UniformEvaluator()
    cfg = MCTSConfig(num_simulations=60, batch_size=batch_size, c_puct=1.5)
    mcts = MCTS(evaluator, config=cfg, seed=42)

    result = mcts.search(state, temperature=0.0, add_noise=False)

    assert result.best_action == win_action
    assert result.visit_counts[win_action] > result.visit_counts[trap_action]
    assert result.q_values[win_action] > 0.85
    assert result.q_values[trap_action] < -0.5

def test_mcts_handles_forced_pass_state() -> None:
    # Black at b1 (1), White at a1 (0) -> Black must pass, then White plays c1 (2) and wins
    state = OthelloState(player_bb=1 << 1, opp_bb=1 << 0, current_player=BLACK)
    mcts = MCTS(UniformEvaluator(), config=MCTSConfig(num_simulations=16, batch_size=4), seed=1)

    result = mcts.search(state, temperature=0.0, add_noise=False)
    assert result.best_action == PASS_ACTION
    assert result.policy[PASS_ACTION] == pytest.approx(1.0)
    assert result.visit_counts[PASS_ACTION] == 16
    # Forced loss after passing -> root value should converge strongly negative
    assert result.root_value < -0.7


def test_dirichlet_noise_preserves_raw_priors_and_legal_sum() -> None:
    state = OthelloState.initial()
    mcts = MCTS(
        UniformEvaluator(),
        config=MCTSConfig(num_simulations=24, batch_size=4, dirichlet_epsilon=0.25),
        seed=99,
    )
    result = mcts.search(state, temperature=1.0, add_noise=True)
    assert mcts.root is not None

    legal_actions = state.legal_actions()
    noisy_priors = [mcts.root.children[a].prior for a in legal_actions]
    raw_priors = [mcts.root.children[a].raw_prior for a in legal_actions]

    assert np.isclose(sum(noisy_priors), 1.0, atol=1e-5)
    assert np.allclose(raw_priors, 0.25, atol=1e-5)
    assert not np.allclose(noisy_priors, raw_priors)
    # Telemetry `result.priors` reports un-noised raw neural priors
    assert np.allclose(result.priors[legal_actions], 0.25, atol=1e-5)


def test_temperature_policy_conversion_numerical_stability() -> None:
    rng = np.random.default_rng(0)
    counts = np.zeros(ACTION_SPACE_SIZE, dtype=np.int32)
    counts[19] = 150
    counts[26] = 50

    p_greedy = visit_counts_to_policy(counts, temperature=0.0, rng=rng)
    assert p_greedy[19] == 1.0 and p_greedy[26] == 0.0

    p_linear = visit_counts_to_policy(counts, temperature=1.0, rng=rng)
    assert p_linear[19] == pytest.approx(0.75)
    assert p_linear[26] == pytest.approx(0.25)

    # Very low temperature must not produce NaN/Inf overflow
    p_sharp = visit_counts_to_policy(counts, temperature=0.05, rng=rng)
    assert np.all(np.isfinite(p_sharp))
    assert np.isclose(p_sharp.sum(), 1.0)
    assert p_sharp[19] > 0.999


def test_tree_reuse_and_virtual_loss_cleanup() -> None:
    state = OthelloState.initial()
    cfg = MCTSConfig(num_simulations=32, batch_size=8)
    mcts = MCTS(UniformEvaluator(), config=cfg, seed=5)

    res1 = mcts.search(state, temperature=0.0, add_noise=False)
    assert mcts.root is not None
    # Exact visit count confirms zero lingering virtual loss
    assert mcts.root.visit_count == 33
    assert res1.visit_counts.sum() == 32

    chosen = res1.best_action
    retained_visits = mcts.root.children[chosen].visit_count
    assert retained_visits > 0

    mcts.advance_root(chosen)
    assert mcts.root is not None
    assert mcts.root.parent is None
    assert mcts.root.visit_count == retained_visits

    next_state = state.apply_action(chosen)
    res2 = mcts.search(next_state, temperature=0.0, add_noise=False)
    assert res2.visit_counts.sum() >= 32


def test_mcts_integrates_with_alphazero_net_and_pv() -> None:
    model = AlphaZeroNet().eval()
    state = OthelloState.initial()
    cfg = MCTSConfig(num_simulations=32, batch_size=8)
    mcts = MCTS(model, config=cfg, seed=12)

    result = mcts.search(state, temperature=1.0, add_noise=True)

    mask = state.legal_action_mask()
    assert result.best_action in state.legal_actions()
    assert np.isclose(result.policy.sum(), 1.0, atol=1e-5)
    assert np.all(result.policy[mask == 0] == 0.0)
    assert -1.0 <= result.root_value <= 1.0
    assert len(result.principal_variation) >= 1
    assert result.principal_variation[0] in state.legal_actions()

    # Verify every move in the Principal Variation is genuinely legal sequentially
    cursor = state
    for act in result.principal_variation:
        assert act in cursor.legal_actions()
        cursor = cursor.apply_action(act)


def test_mcts_raises_on_terminal_state() -> None:
    terminal = OthelloState(
        player_bb=0x00000000FFFFFFFF,
        opp_bb=0xFFFFFFFF00000000,
        current_player=BLACK,
    )
    mcts = MCTS(UniformEvaluator())
    with pytest.raises(ValueError, match="terminal"):
        mcts.search(terminal)