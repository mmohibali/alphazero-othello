"""CLI entrypoint for running AlphaZero-Lite self-play training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.pipeline import PipelineConfig, run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AlphaZero-Lite for 8x8 Othello")
    parser.add_argument("--generations", type=int, default=8, help="Number of generations to run")
    parser.add_argument("--games-per-gen", type=int, default=16, help="Self-play games per generation")
    parser.add_argument("--self-play-sims", type=int, default=48, help="MCTS simulations during self-play")
    parser.add_argument("--arena-games", type=int, default=12, help="Head-to-head gating games")
    parser.add_argument("--arena-sims", type=int, default=24, help="MCTS simulations during Arena")
    parser.add_argument("--train-steps", type=int, default=150, help="AdamW steps per generation")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU self-play workers")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Resume from existing best.pt and replay buffer")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig(
        checkpoint_dir=args.checkpoint_dir,
        generations=args.generations,
        games_per_gen=args.games_per_gen,
        self_play_sims=args.self_play_sims,
        arena_games=args.arena_games,
        arena_sims=args.arena_sims,
        train_steps=args.train_steps,
        num_workers=args.workers,
        seed=args.seed,
    )
    run_training_pipeline(cfg, resume=args.resume, verbose=True)


if __name__ == "__main__":
    main()