"""Comprehensive verification suite for the 64-bit Othello bitboard engine.

Includes:
- Canonical Perft node-count checks (depths 1..6)
- Differential fuzz testing against an independent 2D-array reference engine
- Forced-pass, wipeout, draw, and board-edge wrap-around unit tests
- D4 dihedral symmetry invariants
"""

from __future__ import annotations

import random
from typing import List, Tuple
import numpy as np
import pytest

from engine.othello import (
    ACTION_SPACE_SIZE,
    BLACK,
    BOARD_SIZE,
    PASS_ACTION,
    WHITE,
    OthelloState,
    action_to_algebraic,
    algebraic_to_action,
    get_d4_symmetries,
    legal_moves_bitmask,
)


# ---------------------------------------------------------------------------
# Independent slow 2D-array reference engine (for differential fuzz testing)
# ---------------------------------------------------------------------------
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class NaiveOthello:
    """Dead-simple 2D grid Othello oracle used solely to verify the bitboard."""

    def __init__(self) -> None:
        self.board = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        self.board[3][3] = WHITE
        self.board[4][4] = WHITE
        self.board[3][4] = BLACK
        self.board[4][3] = BLACK
        self.turn = BLACK

    def _flips_for(self, r: int, c: int, player: int) -> List[Tuple[int, int]]:
        if self.board[r][c] != 0:
            return []
        opp = -player
        all_flips: List[Tuple[int, int]] = []
        for dr, dc in DIRECTIONS:
            ray: List[Tuple[int, int]] = []
            nr, nc = r + dr, c + dc
            while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and self.board[nr][nc] == opp:
                ray.append((nr, nc))
                nr += dr
                nc += dc
            if ray and 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and self.board[nr][nc] == player:
                all_flips.extend(ray)
        return all_flips

    def _board_moves(self, player: int) -> List[int]:
        moves = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if self._flips_for(r, c, player):
                    moves.append(r * BOARD_SIZE + c)
        return moves

    def legal_actions(self) -> List[int]:
        moves = self._board_moves(self.turn)
        if moves:
            return moves
        if self._board_moves(-self.turn):
            return [PASS_ACTION]
        return []

    def is_terminal(self) -> bool:
        return not self._board_moves(self.turn) and not self._board_moves(-self.turn)

    def apply_action(self, action: int) -> None:
        if action == PASS_ACTION:
            self.turn = -self.turn
            return
        r, c = divmod(action, BOARD_SIZE)
        flips = self._flips_for(r, c, self.turn)
        assert flips, "Reference engine received illegal move"
        self.board[r][c] = self.turn
        for fr, fc in flips:
            self.board[fr][fc] = self.turn
        self.turn = -self.turn

    def score(self) -> Tuple[int, int]:
        black = sum(cell == BLACK for row in self.board for cell in row)
        white = sum(cell == WHITE for row in self.board for cell in row)
        return black, white


def perft(state: OthelloState, depth: int) -> int:
    """Count total leaf nodes at `depth` plies from `state`."""
    if depth == 0:
        return 1
    actions = state.legal_actions()
    if not actions:
        return 0
    return sum(perft(state.apply_action(a), depth - 1) for a in actions)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_initial_state() -> None:
    state = OthelloState.initial()
    assert state.current_player == BLACK
    assert state.score() == (2, 2)
    assert not state.is_terminal()

    opening_coords = {action_to_algebraic(a) for a in state.legal_actions()}
    assert opening_coords == {"d3", "c4", "f5", "e6"}

    tensor = state.to_tensor()
    assert tensor.shape == (3, 8, 8)
    assert tensor.dtype == np.float32
    assert tensor[0].sum() == 2.0  # Black discs
    assert tensor[1].sum() == 2.0  # White discs
    assert tensor[2].sum() == 4.0  # Legal opening moves


@pytest.mark.parametrize(
    "depth, expected_nodes",
    [
        (1, 4),
        (2, 12),
        (3, 56),
        (4, 244),
        (5, 1396),
        (6, 8200),
    ],
)
def test_perft_depths_1_to_6(depth: int, expected_nodes: int) -> None:
    """Verify move generator matches canonical Othello Perft counts."""
    assert perft(OthelloState.initial(), depth) == expected_nodes


def test_differential_fuzz_against_naive_engine() -> None:
    """Play 200 seeded random games verifying exact parity with the 2D reference oracle."""
    rng = random.Random(42)

    for _ in range(200):
        bb_state = OthelloState.initial()
        ref_state = NaiveOthello()

        while not ref_state.is_terminal():
            assert not bb_state.is_terminal()
            bb_actions = bb_state.legal_actions()
            ref_actions = ref_state.legal_actions()
            assert bb_actions == ref_actions

            # Verify binary action mask aligns 1-to-1 with legal_actions()
            mask = bb_state.legal_action_mask()
            assert mask.shape == (ACTION_SPACE_SIZE,)
            assert set(np.flatnonzero(mask)) == set(bb_actions)

            # Verify 2D grid & disc counts match identically
            assert np.array_equal(bb_state.to_2d_array(), np.array(ref_state.board, dtype=np.int8))
            assert bb_state.score() == ref_state.score()

            chosen = rng.choice(bb_actions)
            bb_state = bb_state.apply_action(chosen)
            ref_state.apply_action(chosen)

        assert bb_state.is_terminal()
        assert bb_state.legal_actions() == []
        assert bb_state.score() == ref_state.score()

        b_cnt, w_cnt = ref_state.score()
        if b_cnt == w_cnt:
            expected_val = 0.0
        elif (b_cnt > w_cnt and bb_state.current_player == BLACK) or (
            w_cnt > b_cnt and bb_state.current_player == WHITE
        ):
            expected_val = 1.0
        else:
            expected_val = -1.0
        assert bb_state.terminal_value() == expected_val


def test_forced_pass_wipeout_and_draw() -> None:
    # Black at b1 (bit 1), White at a1 (bit 0): Black has no move, White can play c1 (bit 2).
    state = OthelloState(player_bb=1 << 1, opp_bb=1 << 0, current_player=BLACK)
    assert not state.is_terminal()
    assert state.legal_actions() == [PASS_ACTION]
    assert state.legal_action_mask()[PASS_ACTION] == 1.0

    # Applying PASS swaps turn to White, who must play c1 (bit 2)
    after_pass = state.apply_action(PASS_ACTION)
    assert after_pass.current_player == WHITE
    assert after_pass.legal_actions() == [2]

    # White plays c1 -> flips b1 -> 3-0 wipeout -> terminal loss for next player (Black)
    wipeout = after_pass.apply_action(2)
    assert wipeout.is_terminal()
    assert wipeout.score() == (0, 3)
    assert wipeout.current_player == BLACK
    assert wipeout.terminal_value() == -1.0

    # Full-board 32-32 draw
    draw_state = OthelloState(
        player_bb=0x00000000FFFFFFFF,
        opp_bb=0xFFFFFFFF00000000,
        current_player=BLACK,
    )
    assert draw_state.is_terminal()
    assert draw_state.score() == (32, 32)
    assert draw_state.terminal_value() == 0.0


def test_no_horizontal_or_diagonal_edge_wrapping() -> None:
    # East wrap guard: player at g1 (bit 6), opp at h1 (bit 7) must NOT wrap to a2 (bit 8)
    assert legal_moves_bitmask(1 << 6, 1 << 7) == 0
    # West wrap guard: player at b2 (bit 9), opp at a2 (bit 8) must NOT wrap to h1 (bit 7)
    assert legal_moves_bitmask(1 << 9, 1 << 8) == 0
    # SE diagonal wrap guard: player at g1 (bit 6), opp at h2 (bit 15) must NOT wrap to a3 (bit 16)
    assert legal_moves_bitmask(1 << 6, 1 << 15) == 0
    # SW diagonal wrap guard: player at b1 (bit 1), opp at a2 (bit 8) must NOT wrap to h3 (bit 23)
    assert legal_moves_bitmask(1 << 1, 1 << 8) == 0


def test_illegal_actions_raise() -> None:
    state = OthelloState.initial()
    with pytest.raises(ValueError, match="Cannot pass"):
        state.apply_action(PASS_ACTION)
    with pytest.raises(ValueError, match="already occupied"):
        state.apply_action(27)  # d4 occupied by White
    with pytest.raises(ValueError, match="flips zero discs"):
        state.apply_action(0)  # a1 flips nothing
    with pytest.raises(ValueError, match="out of range"):
        state.apply_action(99)


def test_d4_symmetries_preserve_invariants() -> None:
    state = OthelloState.initial().apply_action(algebraic_to_action("d3"))
    tensor = state.to_tensor()
    policy = state.legal_action_mask()
    policy = policy / policy.sum()

    # Add synthetic probability mass on pass to verify invariance of index 64
    policy = policy * 0.9
    policy[PASS_ACTION] = 0.1

    syms = get_d4_symmetries(tensor, policy)
    assert len(syms) == 8

    for sym_board, sym_pol in syms:
        assert sym_board.shape == (3, 8, 8)
        assert sym_pol.shape == (65,)
        assert np.isclose(sym_pol.sum(), 1.0)
        assert np.isclose(sym_pol[PASS_ACTION], 0.1)
        assert sym_board[0].sum() == tensor[0].sum()
        assert sym_board[1].sum() == tensor[1].sum()
        assert sym_board[2].sum() == tensor[2].sum()
        # Non-zero board policy positions must strictly coincide with legal move plane
        assert np.array_equal(sym_pol[:64].reshape(8, 8) > 0, sym_board[2] > 0)


def test_algebraic_roundtrip() -> None:
    for idx in range(64):
        assert algebraic_to_action(action_to_algebraic(idx)) == idx
    assert action_to_algebraic(PASS_ACTION) == "pass"
    assert algebraic_to_action("PASS") == PASS_ACTION