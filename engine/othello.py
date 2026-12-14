"""High-performance 64-bit bitboard Othello (Reversi) engine.

Board indexing uses row-major order:
    idx = row * 8 + col   (0 = a1 top-left, 63 = h8 bottom-right)

Action space (65 discrete actions):
    0..63 : place a disc on square `idx`
    64    : PASS_ACTION (legal only when current player has no board move
            and the opponent still has at least one legal move)
"""

from __future__ import annotations

from typing import Iterator, List, Tuple
import numpy as np

BOARD_SIZE = 8
NUM_SQUARES = 64
PASS_ACTION = 64
ACTION_SPACE_SIZE = 65

BLACK = 1
WHITE = -1

# 64-bit masks to prevent bit-shift wrap-around across board edges
FULL_MASK = 0xFFFFFFFFFFFFFFFF
# Clears A-file (col 0) and H-file (col 7) — opponent discs on left/right edges
# can never be bracketed horizontally.
HORIZ_INNER_MASK = 0x7E7E7E7E7E7E7E7E
# Clears row 0 and row 7 — opponent discs on top/bottom edges can never be
# bracketed vertically.
VERT_INNER_MASK = 0x00FFFFFFFFFFFF00
# Clears all 4 outer edges — opponent discs on any border can never be
# bracketed diagonally.
DIAG_INNER_MASK = 0x007E7E7E7E7E7E00

# Standard Othello starting position:
#   d4 (row 3, col 3 = bit 27) = White
#   e4 (row 3, col 4 = bit 28) = Black
#   d5 (row 4, col 3 = bit 35) = Black
#   e5 (row 4, col 4 = bit 36) = White
INITIAL_BLACK_BB = (1 << 28) | (1 << 35)
INITIAL_WHITE_BB = (1 << 27) | (1 << 36)


def iter_bits(bb: int) -> Iterator[int]:
    """Yield set bit indices (0..63) in ascending order via lowest-set-bit isolation."""
    while bb:
        lsb = bb & -bb
        yield lsb.bit_length() - 1
        bb ^= lsb


def legal_moves_bitmask(player_bb: int, opp_bb: int) -> int:
    """Compute a 64-bit mask of all legal board placements for `player_bb`.

    Uses parallel 6-step bitwise flood-fill (Dumb7Fill) across all 8 directions.
    Because `m` masks out the relevant border squares, shifts can never wrap
    across rows or overflow 64 bits.
    """
    empty = ~(player_bb | opp_bb) & FULL_MASK
    moves = 0

    # --- Horizontal (East: << 1, West: >> 1) ---
    m = opp_bb & HORIZ_INNER_MASK

    t = (player_bb << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    moves |= (t << 1) & empty

    t = (player_bb >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    moves |= (t >> 1) & empty

    # --- Vertical (South: << 8, North: >> 8) ---
    m = opp_bb & VERT_INNER_MASK

    t = (player_bb << 8) & m
    t |= (t << 8) & m
    t |= (t << 8) & m
    t |= (t << 8) & m
    t |= (t << 8) & m
    t |= (t << 8) & m
    moves |= (t << 8) & empty

    t = (player_bb >> 8) & m
    t |= (t >> 8) & m
    t |= (t >> 8) & m
    t |= (t >> 8) & m
    t |= (t >> 8) & m
    t |= (t >> 8) & m
    moves |= (t >> 8) & empty

    # --- Diagonals (SE: << 9, NW: >> 9, SW: << 7, NE: >> 7) ---
    m = opp_bb & DIAG_INNER_MASK

    t = (player_bb << 9) & m
    t |= (t << 9) & m
    t |= (t << 9) & m
    t |= (t << 9) & m
    t |= (t << 9) & m
    t |= (t << 9) & m
    moves |= (t << 9) & empty

    t = (player_bb >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    moves |= (t >> 9) & empty

    t = (player_bb << 7) & m
    t |= (t << 7) & m
    t |= (t << 7) & m
    t |= (t << 7) & m
    t |= (t << 7) & m
    t |= (t << 7) & m
    moves |= (t << 7) & empty

    t = (player_bb >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    moves |= (t >> 7) & empty

    return moves


def compute_flips(player_bb: int, opp_bb: int, move_bit: int) -> int:
    """Return a 64-bit mask of all opponent discs flipped by placing `move_bit`.

    Because `move_bit` contains exactly one set bit, each directional ray `t`
    captures a single contiguous run of opponent discs. Shifting `t` one more
    step and ANDing with `player_bb` checks whether the ray is bracketed.
    """
    flips = 0

    # --- Horizontal ---
    m = opp_bb & HORIZ_INNER_MASK

    t = (move_bit << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    if (t << 1) & player_bb:
        flips |= t

    t = (move_bit >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    if (t >> 1) & player_bb:
        flips |= t

    # --- Vertical ---
    m = opp_bb & VERT_INNER_MASK

    t = (move_bit << 8) & m
    t |= (t << 8) & m
    t |= (t << 8) & m
    t |= (t << 8) & m
    t |= (t << 8) & m
    t |= (t << 8) & m
    if (t << 8) & player_bb:
        flips |= t

    t = (move_bit >> 8) & m
    t |= (t >> 8) & m
    t |= (t >> 8) & m
    t |= (t >> 8) & m
    t |= (t >> 8) & m
    t |= (t >> 8) & m
    if (t >> 8) & player_bb:
        flips |= t

    # --- Diagonals ---
    m = opp_bb & DIAG_INNER_MASK

    t = (move_bit << 9) & m
    t |= (t << 9) & m
    t |= (t << 9) & m
    t |= (t << 9) & m
    t |= (t << 9) & m
    t |= (t << 9) & m
    if (t << 9) & player_bb:
        flips |= t

    t = (move_bit >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    if (t >> 9) & player_bb:
        flips |= t

    t = (move_bit << 7) & m
    t |= (t << 7) & m
    t |= (t << 7) & m
    t |= (t << 7) & m
    t |= (t << 7) & m
    t |= (t << 7) & m
    if (t << 7) & player_bb:
        flips |= t

    t = (move_bit >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    if (t >> 7) & player_bb:
        flips |= t

    return flips


def action_to_algebraic(action: int) -> str:
    """Convert action index (0..64) to human-readable Othello coordinate ('a1'..'h8' or 'pass')."""
    if action == PASS_ACTION:
        return "pass"
    if not (0 <= action < NUM_SQUARES):
        raise ValueError(f"Action out of range: {action}")
    row, col = divmod(action, BOARD_SIZE)
    return f"{chr(ord('a') + col)}{row + 1}"


def algebraic_to_action(coord: str) -> int:
    """Convert Othello coordinate ('a1'..'h8' or 'pass') to action index (0..64)."""
    cleaned = coord.strip().lower()
    if cleaned == "pass":
        return PASS_ACTION
    if len(cleaned) != 2 or cleaned[0] not in "abcdefgh" or cleaned[1] not in "12345678":
        raise ValueError(f"Invalid coordinate: {coord!r}")
    col = ord(cleaned[0]) - ord("a")
    row = int(cleaned[1]) - 1
    return row * BOARD_SIZE + col


def get_d4_symmetries(
    board_tensor: np.ndarray, policy: np.ndarray
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate all 8 dihedral (D4) rotations and reflections of a (board, policy) pair.

    Args:
        board_tensor: shape (C, 8, 8) float32 canonical board representation.
        policy: shape (65,) float32 probability distribution (64 squares + pass).

    Returns:
        List of 8 (transformed_board, transformed_policy) tuples.
    """
    board_policy = policy[:NUM_SQUARES].reshape(BOARD_SIZE, BOARD_SIZE)
    pass_prob = policy[PASS_ACTION]
    symmetries: List[Tuple[np.ndarray, np.ndarray]] = []

    for k in range(4):
        rot_board = np.rot90(board_tensor, k, axes=(1, 2))
        rot_pol = np.rot90(board_policy, k)

        p_flat = np.empty(ACTION_SPACE_SIZE, dtype=np.float32)
        p_flat[:NUM_SQUARES] = rot_pol.reshape(-1)
        p_flat[PASS_ACTION] = pass_prob
        symmetries.append((np.ascontiguousarray(rot_board), p_flat))

        flip_board = np.flip(rot_board, axis=2)
        flip_pol = np.fliplr(rot_pol)

        p_flip = np.empty(ACTION_SPACE_SIZE, dtype=np.float32)
        p_flip[:NUM_SQUARES] = flip_pol.reshape(-1)
        p_flip[PASS_ACTION] = pass_prob
        symmetries.append((np.ascontiguousarray(flip_board), p_flip))

    return symmetries


class OthelloState:
    """Immutable canonical bitboard state for 8x8 Othello."""

    __slots__ = ("player_bb", "opp_bb", "current_player")

    def __init__(self, player_bb: int, opp_bb: int, current_player: int = BLACK) -> None:
        self.player_bb = player_bb
        self.opp_bb = opp_bb
        self.current_player = current_player

    @classmethod
    def initial(cls) -> OthelloState:
        """Create the standard starting position with Black to move."""
        return cls(INITIAL_BLACK_BB, INITIAL_WHITE_BB, BLACK)

    def legal_moves_mask(self) -> int:
        """64-bit mask of legal board placements (excludes pass)."""
        return legal_moves_bitmask(self.player_bb, self.opp_bb)

    def is_terminal(self) -> bool:
        """Return True iff neither player has any legal board move."""
        if legal_moves_bitmask(self.player_bb, self.opp_bb) != 0:
            return False
        return legal_moves_bitmask(self.opp_bb, self.player_bb) == 0

    def legal_actions(self) -> List[int]:
        """Return list of legal actions in 0..64 ([] if terminal, [64] if forced pass)."""
        mask = legal_moves_bitmask(self.player_bb, self.opp_bb)
        if mask != 0:
            return list(iter_bits(mask))
        if legal_moves_bitmask(self.opp_bb, self.player_bb) != 0:
            return [PASS_ACTION]
        return []

    def legal_action_mask(self) -> np.ndarray:
        """Return float32 binary mask of shape (65,) for policy masking."""
        mask_arr = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
        move_mask = legal_moves_bitmask(self.player_bb, self.opp_bb)
        if move_mask != 0:
            raw = np.frombuffer(move_mask.to_bytes(8, "little"), dtype=np.uint8)
            mask_arr[:NUM_SQUARES] = np.unpackbits(raw, bitorder="little")
        elif legal_moves_bitmask(self.opp_bb, self.player_bb) != 0:
            mask_arr[PASS_ACTION] = 1.0
        return mask_arr

    def apply_action(self, action: int) -> OthelloState:
        """Return a new OthelloState after applying `action` (0..64).

        Raises:
            ValueError: if `action` is out of bounds or illegal in this state.
        """
        if action == PASS_ACTION:
            if legal_moves_bitmask(self.player_bb, self.opp_bb) != 0:
                raise ValueError("Cannot pass when legal board moves exist.")
            if legal_moves_bitmask(self.opp_bb, self.player_bb) == 0:
                raise ValueError("Cannot pass in a terminal game state.")
            return OthelloState(self.opp_bb, self.player_bb, -self.current_player)

        if not (0 <= action < NUM_SQUARES):
            raise ValueError(f"Action out of range: {action}")

        move_bit = 1 << action
        if (self.player_bb | self.opp_bb) & move_bit:
            raise ValueError(f"Square {action_to_algebraic(action)} is already occupied.")

        flips = compute_flips(self.player_bb, self.opp_bb, move_bit)
        if flips == 0:
            raise ValueError(f"Illegal move at {action_to_algebraic(action)}: flips zero discs.")

        new_player = self.player_bb | move_bit | flips
        new_opp = self.opp_bb ^ flips
        # Swap perspective so the opponent becomes the next active player
        return OthelloState(new_opp, new_player, -self.current_player)

    def terminal_value(self) -> float:
        """Return game outcome from current player's perspective: +1.0, -1.0, or 0.0."""
        p_count = self.player_bb.bit_count()
        o_count = self.opp_bb.bit_count()
        if p_count > o_count:
            return 1.0
        if p_count < o_count:
            return -1.0
        return 0.0

    def score(self) -> Tuple[int, int]:
        """Return (black_discs, white_discs)."""
        if self.current_player == BLACK:
            return self.player_bb.bit_count(), self.opp_bb.bit_count()
        return self.opp_bb.bit_count(), self.player_bb.bit_count()

    def total_discs(self) -> int:
        """Return total number of discs currently on the board."""
        return (self.player_bb | self.opp_bb).bit_count()

    def state_key(self) -> Tuple[int, int]:
        """Canonical hashable key for MCTS/caching."""
        return (self.player_bb, self.opp_bb)

    def to_tensor(self) -> np.ndarray:
        """Encode canonical state as a (3, 8, 8) float32 tensor for the neural network.

        Planes:
            0: current player's discs
            1: opponent's discs
            2: current player's legal moves
        """
        moves = legal_moves_bitmask(self.player_bb, self.opp_bb)
        buf = (
            self.player_bb.to_bytes(8, "little")
            + self.opp_bb.to_bytes(8, "little")
            + moves.to_bytes(8, "little")
        )
        raw = np.frombuffer(buf, dtype=np.uint8)
        bits = np.unpackbits(raw, bitorder="little").reshape(3, BOARD_SIZE, BOARD_SIZE)
        return bits.astype(np.float32)

    def to_2d_array(self) -> np.ndarray:
        """Return an (8, 8) int8 grid where +1 = Black, -1 = White, 0 = Empty."""
        black_bb = self.player_bb if self.current_player == BLACK else self.opp_bb
        white_bb = self.opp_bb if self.current_player == BLACK else self.player_bb
        b_bits = np.unpackbits(
            np.frombuffer(black_bb.to_bytes(8, "little"), dtype=np.uint8),
            bitorder="little",
        ).reshape(BOARD_SIZE, BOARD_SIZE).astype(np.int8)
        w_bits = np.unpackbits(
            np.frombuffer(white_bb.to_bytes(8, "little"), dtype=np.uint8),
            bitorder="little",
        ).reshape(BOARD_SIZE, BOARD_SIZE).astype(np.int8)
        return b_bits - w_bits

    def render(self) -> str:
        """Return a clean ASCII board representation (X = Black, O = White, * = legal move)."""
        grid = self.to_2d_array()
        legal_mask = self.legal_moves_mask()
        lines = ["    a b c d e f g h"]
        for r in range(BOARD_SIZE):
            row_chars = []
            for c in range(BOARD_SIZE):
                idx = r * BOARD_SIZE + c
                val = grid[r, c]
                if val == BLACK:
                    row_chars.append("X")
                elif val == WHITE:
                    row_chars.append("O")
                elif (legal_mask >> idx) & 1:
                    row_chars.append("*")
                else:
                    row_chars.append(".")
            lines.append(f"  {r + 1} " + " ".join(row_chars))
        b_score, w_score = self.score()
        turn = "Black (X)" if self.current_player == BLACK else "White (O)"
        lines.append(f"  Turn: {turn} | Score: X={b_score}, O={w_score}")
        return "\n".join(lines)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OthelloState):
            return NotImplemented
        return (
            self.player_bb == other.player_bb
            and self.opp_bb == other.opp_bb
            and self.current_player == other.current_player
        )

    def __hash__(self) -> int:
        return hash((self.player_bb, self.opp_bb, self.current_player))