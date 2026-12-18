"""Paired-opening head-to-head Arena and standard Elo rating calculations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

from engine.othello import BLACK, WHITE, OthelloState
from eval.agents import Agent


@dataclass(frozen=True)
class MatchStats:
    """Outcome summary for `agent_a` vs `agent_b`."""

    wins: int
    losses: int
    draws: int

    @property
    def total_games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        return self.wins / self.total_games if self.total_games > 0 else 0.0

    @property
    def score_rate(self) -> float:
        """Standard chess/Othello score rate (win=1.0, draw=0.5, loss=0.0)."""
        if self.total_games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.total_games


def expected_score(elo_a: float, elo_b: float) -> float:
    """Logistic expected score of player A against player B."""
    return 1.0 / (1.0 + math.pow(10.0, (elo_b - elo_a) / 400.0))


def update_elo(
    elo_a: float,
    elo_b: float,
    score_rate_a: float,
    num_games: int = 1,
    k_factor: float = 32.0,
) -> Tuple[float, float]:
    """Update Elo ratings after a match of `num_games` with aggregate `score_rate_a`."""
    exp_a = expected_score(elo_a, elo_b)
    # Scale K smoothly by sqrt(num_games) so multi-game matches move Elo sensibly without exploding
    effective_k = k_factor * math.sqrt(max(1, num_games))
    delta = effective_k * (score_rate_a - exp_a)
    return elo_a + delta, elo_b - delta


def elo_diff_from_score_rate(score_rate: float, clamp: float = 0.02) -> float:
    """Estimate Elo advantage from an observed score rate in [0, 1]."""
    p = max(clamp, min(1.0 - clamp, score_rate))
    return -400.0 * math.log10((1.0 / p) - 1.0)


def _generate_random_opening(
    plies: int, rng: np.random.Generator
) -> OthelloState:
    """Play `plies` random legal moves from the initial board."""
    state = OthelloState.initial()
    for _ in range(plies):
        if state.is_terminal():
            break
        actions = state.legal_actions()
        state = state.apply_action(int(rng.choice(actions)))
    return state


def play_single_game(
    black_agent: Agent,
    white_agent: Agent,
    start_state: OthelloState | None = None,
) -> int:
    """Play one complete game and return winner: +1 (Black), -1 (White), or 0 (Draw)."""
    black_agent.reset()
    white_agent.reset()
    state = OthelloState.initial() if start_state is None else start_state

    while not state.is_terminal():
        active = black_agent if state.current_player == BLACK else white_agent
        action = active.select_action(state)
        state = state.apply_action(action)
        black_agent.observe_action(action)
        white_agent.observe_action(action)

    b_score, w_score = state.score()
    if b_score > w_score:
        return BLACK
    if w_score > b_score:
        return WHITE
    return 0


def play_match(
    agent_a: Agent,
    agent_b: Agent,
    num_games: int = 12,
    random_opening_plies: int = 2,
    seed: int = 42,
) -> MatchStats:
    """Play `num_games` between `agent_a` and `agent_b` using paired color-swapped openings."""
    if num_games <= 0:
        raise ValueError(f"num_games must be positive, got {num_games}")

    rng = np.random.default_rng(seed)
    wins = losses = draws = 0

    pairs, remainder = divmod(num_games, 2)

    for _ in range(pairs):
        opening = _generate_random_opening(random_opening_plies, rng)

        # Game 1: A plays Black, B plays White
        w1 = play_single_game(agent_a, agent_b, start_state=opening)
        if w1 == BLACK:
            wins += 1
        elif w1 == WHITE:
            losses += 1
        else:
            draws += 1

        # Game 2: B plays Black, A plays White (exact same opening)
        w2 = play_single_game(agent_b, agent_a, start_state=opening)
        if w2 == WHITE:
            wins += 1
        elif w2 == BLACK:
            losses += 1
        else:
            draws += 1

    if remainder == 1:
        opening = _generate_random_opening(random_opening_plies, rng)
        w = play_single_game(agent_a, agent_b, start_state=opening)
        if w == BLACK:
            wins += 1
        elif w == WHITE:
            losses += 1
        else:
            draws += 1

    return MatchStats(wins=wins, losses=losses, draws=draws)