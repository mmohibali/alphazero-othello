"""Benchmark script comparing 64-bit bitboard throughput vs naive 2D array engine."""

from __future__ import annotations

import random
import time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.othello import OthelloState
from tests.test_engine import NaiveOthello, perft


def benchmark_random_rollouts(num_games: int = 500) -> None:
    # Bitboard rollouts
    rng = random.Random(123)
    bb_moves = 0
    t0 = time.perf_counter()
    for _ in range(num_games):
        state = OthelloState.initial()
        while not state.is_terminal():
            actions = state.legal_actions()
            state = state.apply_action(rng.choice(actions))
            bb_moves += 1
    bb_elapsed = time.perf_counter() - t0

    # Naive 2D array rollouts
    rng = random.Random(123)
    naive_moves = 0
    t0 = time.perf_counter()
    for _ in range(num_games):
        state = NaiveOthello()
        while not state.is_terminal():
            actions = state.legal_actions()
            state.apply_action(rng.choice(actions))
            naive_moves += 1
    naive_elapsed = time.perf_counter() - t0

    # Perft(6) timing
    t0 = time.perf_counter()
    nodes = perft(OthelloState.initial(), 6)
    perft_elapsed = time.perf_counter() - t0

    speedup = naive_elapsed / bb_elapsed
    print("=== Othello 64-Bit Bitboard Engine Benchmark ===")
    print(f"Bitboard ({num_games} games, {bb_moves:,} moves): {bb_elapsed:.3f}s | {bb_moves / bb_elapsed:,.0f} moves/sec")
    print(f"Naive 2D ({num_games} games, {naive_moves:,} moves): {naive_elapsed:.3f}s | {naive_moves / naive_elapsed:,.0f} moves/sec")
    print(f"Speedup: {speedup:.2f}x faster")
    print(f"Perft(6) = {nodes:,} leaf nodes in {perft_elapsed:.3f}s ({nodes / perft_elapsed:,.0f} nodes/sec)")


if __name__ == "__main__":
    benchmark_random_rollouts()