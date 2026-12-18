"""End-to-end iterative AlphaZero self-play, training, gating, and Elo tracking pipeline."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List

import torch

from eval.agents import MCTSAgent, PositionalGreedyAgent, RandomAgent
from eval.arena import elo_diff_from_score_rate, play_match
from eval.plotting import plot_training_metrics
from mcts.search import MCTSConfig
from model.network import AlphaZeroNet, ModelConfig, load_checkpoint, save_checkpoint
from training.replay_buffer import ReplayBuffer
from training.self_play import SelfPlayConfig, generate_self_play_data
from training.trainer import TrainConfig, train_network


@dataclass(frozen=True)
class PipelineConfig:
    """Full configuration for iterative AlphaZero training."""

    checkpoint_dir: str = "checkpoints"
    generations: int = 8
    games_per_gen: int = 16
    self_play_sims: int = 48
    arena_games: int = 12
    arena_sims: int = 24
    benchmark_games: int = 10
    benchmark_sims: int = 24
    promote_threshold: float = 0.55
    buffer_capacity: int = 50_000
    train_steps: int = 150
    batch_size: int = 128
    learning_rate: float = 1e-3
    num_workers: int = max(1, min(4, os.cpu_count() or 2))
    seed: int = 42


def _evaluate_benchmarks(
    model: AlphaZeroNet,
    cfg: PipelineConfig,
    seed: int,
) -> Tuple[float, float]:
    """Measure champion score rate against Random and PositionalGreedy baselines."""
    mcts_cfg = MCTSConfig(num_simulations=cfg.benchmark_sims, batch_size=4)
    champ_r = MCTSAgent(model, config=mcts_cfg, temperature=0.0, seed=seed, name="Champion")
    rand_bot = RandomAgent(seed=seed + 1)
    vs_rand = play_match(champ_r, rand_bot, num_games=cfg.benchmark_games, seed=seed + 2)

    champ_g = MCTSAgent(model, config=mcts_cfg, temperature=0.0, seed=seed + 3, name="Champion")
    greedy_bot = PositionalGreedyAgent(seed=seed + 4)
    vs_greedy = play_match(champ_g, greedy_bot, num_games=cfg.benchmark_games, seed=seed + 5)

    return vs_rand.score_rate, vs_greedy.score_rate


def run_training_pipeline(
    cfg: PipelineConfig,
    model_cfg: ModelConfig | None = None,
    resume: bool = False,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Run iterative self-play -> train -> arena gate -> benchmark loop."""
    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = ckpt_dir / "metrics.json"
    buffer_path = ckpt_dir / "replay_buffer.npz"
    best_path = ckpt_dir / "best.pt"
    chart_path = ckpt_dir / "elo_progression.png"

    history: List[Dict[str, Any]] = []
    start_gen = 1
    current_elo = 1000.0
    total_games_played = 0

    if resume and best_path.exists() and metrics_path.exists():
        champion, _ = load_checkpoint(best_path, device="cpu")
        history = json.loads(metrics_path.read_text(encoding="utf-8"))
        if history:
            start_gen = int(history[-1]["generation"]) + 1
            current_elo = float(history[-1]["elo"])
            total_games_played = int(history[-1]["total_self_play_games"])
        buffer = (
            ReplayBuffer.load(buffer_path, capacity=cfg.buffer_capacity)
            if buffer_path.exists()
            else ReplayBuffer(capacity=cfg.buffer_capacity)
        )
        if verbose:
            print(
                f"[Resume] Loaded champion at Gen {start_gen - 1} "
                f"(Elo {current_elo:.1f}, buffer={len(buffer):,})"
            )
    else:
        torch.manual_seed(cfg.seed)
        champion = AlphaZeroNet(model_cfg or ModelConfig()).eval()
        buffer = ReplayBuffer(capacity=cfg.buffer_capacity)

        # Evaluate and save Generation 0 (untrained baseline)
        vs_rand, vs_greedy = _evaluate_benchmarks(champion, cfg, seed=cfg.seed)
        gen0_record: Dict[str, Any] = {
            "generation": 0,
            "elo": current_elo,
            "promoted": True,
            "arena_score": 0.5,
            "vs_random_score": round(vs_rand, 4),
            "vs_greedy_score": round(vs_greedy, 4),
            "total_loss": None,
            "policy_loss": None,
            "value_loss": None,
            "buffer_size": 0,
            "total_self_play_games": 0,
            "elapsed_sec": 0.0,
        }
        history.append(gen0_record)
        save_checkpoint(champion, ckpt_dir / "gen_00.pt", meta=gen0_record)
        save_checkpoint(champion, best_path, meta=gen0_record)
        metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        plot_training_metrics(history, chart_path)

        if verbose:
            print(
                f"[Gen 00] Untrained Baseline | Elo: {current_elo:.1f} | "
                f"vs Random: {vs_rand*100:.0f}% | vs Greedy: {vs_greedy*100:.0f}%"
            )

    sp_cfg = SelfPlayConfig(
        num_simulations=cfg.self_play_sims,
        mcts_batch_size=4,
        temp_drop_move=16,
        use_d4_augmentation=True,
    )
    train_cfg = TrainConfig(
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        train_steps=cfg.train_steps,
    )

    end_gen = start_gen + cfg.generations - 1
    for gen in range(start_gen, end_gen + 1):
        t0 = time.perf_counter()
        gen_seed = cfg.seed + gen * 10_007

        # 1. Self-Play
        sp_batch = generate_self_play_data(
            model=champion,
            num_games=cfg.games_per_gen,
            config=sp_cfg,
            num_workers=cfg.num_workers,
            seed=gen_seed,
        )
        buffer.add_batch(
            sp_batch.boards, sp_batch.legal_masks, sp_batch.policies, sp_batch.values
        )
        total_games_played += sp_batch.num_games

        # 2. Train Challenger (cloned from current champion)
        challenger = copy.deepcopy(champion)
        t_metrics = train_network(
            model=challenger,
            buffer=buffer,
            config=train_cfg,
            device="cpu",
            seed=gen_seed + 1,
        )

        # 3. Arena Gating: Challenger vs Champion
        arena_mcts_cfg = MCTSConfig(num_simulations=cfg.arena_sims, batch_size=4)
        chall_agent = MCTSAgent(challenger, config=arena_mcts_cfg, seed=gen_seed + 2)
        champ_agent = MCTSAgent(champion, config=arena_mcts_cfg, seed=gen_seed + 3)
        arena_stats = play_match(
            chall_agent, champ_agent, num_games=cfg.arena_games, seed=gen_seed + 4
        )

        promoted = arena_stats.score_rate >= cfg.promote_threshold
        if promoted:
            elo_gain = max(0.0, elo_diff_from_score_rate(arena_stats.score_rate))
            current_elo += elo_gain
            champion = challenger.eval()

        # 4. External Benchmarks on current Champion
        vs_rand, vs_greedy = _evaluate_benchmarks(champion, cfg, seed=gen_seed + 50)
        elapsed = time.perf_counter() - t0

        record: Dict[str, Any] = {
            "generation": gen,
            "elo": round(current_elo, 1),
            "promoted": promoted,
            "arena_score": round(arena_stats.score_rate, 4),
            "arena_record": f"{arena_stats.wins}W-{arena_stats.losses}L-{arena_stats.draws}D",
            "vs_random_score": round(vs_rand, 4),
            "vs_greedy_score": round(vs_greedy, 4),
            "total_loss": round(t_metrics.total_loss, 4),
            "policy_loss": round(t_metrics.policy_loss, 4),
            "value_loss": round(t_metrics.value_loss, 4),
            "buffer_size": len(buffer),
            "total_self_play_games": total_games_played,
            "elapsed_sec": round(elapsed, 1),
        }
        history.append(record)

        # 5. Persist checkpoints, buffer, metrics, and chart
        save_checkpoint(challenger, ckpt_dir / f"gen_{gen:02d}.pt", meta=record)
        if promoted:
            save_checkpoint(champion, best_path, meta=record)
        buffer.save(buffer_path)
        metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        plot_training_metrics(history, chart_path)

        if verbose:
            status = "PROMOTED" if promoted else "REJECTED"
            print(
                f"[Gen {gen:02d}] {status:8s} | Arena: {arena_stats.wins}W-{arena_stats.losses}L-{arena_stats.draws}D "
                f"({arena_stats.score_rate*100:.0f}%) | Elo: {current_elo:6.1f} | "
                f"Loss: {t_metrics.total_loss:.3f} (P={t_metrics.policy_loss:.3f}, V={t_metrics.value_loss:.3f}) | "
                f"vs Rand: {vs_rand*100:.0f}% | vs Greedy: {vs_greedy*100:.0f}% | {elapsed:.0f}s"
            )

    return history