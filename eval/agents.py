"""Game-playing agents for Arena evaluation and benchmarking."""

from __future__ import annotations

from typing import Optional, Protocol

import numpy as np

from engine.othello import PASS_ACTION, OthelloState
from mcts.search import BatchEvaluator, MCTS, MCTSConfig


# Classic 8x8 Othello static square weights:
# Corners (+100) are permanent anchors; X-squares (-50) & C-squares (-20) give corners away.
POSITIONAL_WEIGHTS = np.array(
    [
        100, -20,  10,   5,   5,  10, -20, 100,
        -20, -50,  -2,  -2,  -2,  -2, -50, -20,
         10,  -2,   1,   1,   1,   1,  -2,  10,
          5,  -2,   1,   1,   1,   1,  -2,   5,
          5,  -2,   1,   1,   1,   1,  -2,   5,
         10,  -2,   1,   1,   1,   1,  -2,  10,
        -20, -50,  -2,  -2,  -2,  -2, -50, -20,
        100, -20,  10,   5,   5,  10, -20, 100,
    ],
    dtype=np.float32,
)


class Agent(Protocol):
    """Common interface for any Othello player participating in Arena matches."""

    name: str

    def reset(self) -> None:
        ...

    def select_action(self, state: OthelloState) -> int:
        ...

    def observe_action(self, action: int) -> None:
        ...


class RandomAgent:
    """Uniformly random legal-move player (1000 Elo baseline anchor)."""

    def __init__(self, seed: Optional[int] = None, name: str = "Random") -> None:
        self.name = name
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def select_action(self, state: OthelloState) -> int:
        actions = state.legal_actions()
        return int(self.rng.choice(actions))

    def observe_action(self, action: int) -> None:
        pass


class PositionalGreedyAgent:
    """1-ply heuristic Othello bot using static corner/edge/mobility weights."""

    def __init__(
        self, seed: Optional[int] = None, name: str = "PositionalGreedy"
    ) -> None:
        self.name = name
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def _evaluate_after_move(self, next_state: OthelloState) -> float:
        """Score `next_state` from the perspective of the player who just moved (opp_bb)."""
        if next_state.is_terminal():
            # next_state.terminal_value() is from next player's view -> negate for mover
            return -next_state.terminal_value() * 10_000.0

        # After apply_action, mover's discs are in next_state.opp_bb
        my_bits = np.unpackbits(
            np.frombuffer(next_state.opp_bb.to_bytes(8, "little"), dtype=np.uint8),
            bitorder="little",
        )
        opp_bits = np.unpackbits(
            np.frombuffer(next_state.player_bb.to_bytes(8, "little"), dtype=np.uint8),
            bitorder="little",
        )
        pos_score = float(np.dot(my_bits, POSITIONAL_WEIGHTS) - np.dot(opp_bits, POSITIONAL_WEIGHTS))
        # Penalize giving the opponent high mobility
        opp_mobility = next_state.legal_moves_mask().bit_count()
        return pos_score - 3.0 * opp_mobility

    def select_action(self, state: OthelloState) -> int:
        actions = state.legal_actions()
        if len(actions) == 1:
            return actions[0]

        best_score = -float("inf")
        best_actions = []
        for action in actions:
            if action == PASS_ACTION:
                score = 0.0
            else:
                score = self._evaluate_after_move(state.apply_action(action))
            if score > best_score + 1e-6:
                best_score = score
                best_actions = [action]
            elif abs(score - best_score) <= 1e-6:
                best_actions.append(action)

        return int(self.rng.choice(best_actions))

    def observe_action(self, action: int) -> None:
        pass


class MCTSAgent:
    """AlphaZero MCTS agent with tree reuse across moves."""

    def __init__(
        self,
        evaluator: BatchEvaluator,
        config: Optional[MCTSConfig] = None,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        name: str = "AlphaZero-MCTS",
    ) -> None:
        self.name = name
        self.temperature = temperature
        self.mcts = MCTS(evaluator=evaluator, config=config or MCTSConfig(), seed=seed)

    def reset(self) -> None:
        self.mcts.reset()

    def select_action(self, state: OthelloState) -> int:
        result = self.mcts.search(
            state, temperature=self.temperature, add_noise=False
        )
        return result.best_action

    def observe_action(self, action: int) -> None:
        self.mcts.advance_root(action)