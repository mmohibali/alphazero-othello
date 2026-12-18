"""Unit and integration tests for baseline agents, Arena, Elo math, and pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from eval.agents import PositionalGreedyAgent, RandomAgent
from eval.arena import elo_diff_from_score_rate, expected_score, play_match, update_elo
from model.network import ModelConfig
from training.pipeline import PipelineConfig, run_training_pipeline


def test_elo_math_invariants() -> None:
    assert expected_score(1000.0, 1000.0) == pytest.approx(0.5)
    assert expected_score(1400.0, 1000.0) == pytest.approx(10.0 / 11.0, rel=1e-4)
    assert expected_score(1000.0, 1400.0) == pytest.approx(1.0 / 11.0, rel=1e-4)

    new_a, new_b = update_elo(1000.0, 1000.0, score_rate_a=0.75, num_games=10)
    assert new_a > 1000.0
    assert new_b < 1000.0
    assert new_a + new_b == pytest.approx(2000.0)

    assert elo_diff_from_score_rate(0.5) == pytest.approx(0.0)
    assert elo_diff_from_score_rate(0.75) > 150.0
    assert elo_diff_from_score_rate(1.0) > 600.0  # Clamped, never inf


def test_positional_greedy_dominates_random_in_paired_arena() -> None:
    greedy = PositionalGreedyAgent(seed=1)
    rand = RandomAgent(seed=2)
    stats = play_match(greedy, rand, num_games=16, random_opening_plies=2, seed=42)

    assert stats.total_games == 16
    assert stats.wins + stats.losses + stats.draws == 16
    # Corner/mobility heuristic should comfortably beat random play
    assert stats.score_rate >= 0.70


def test_training_pipeline_end_to_end_smoke_and_resume(tmp_path: Path) -> None:
    tiny_model_cfg = ModelConfig(channels=16, num_res_blocks=1)
    cfg = PipelineConfig(
        checkpoint_dir=str(tmp_path),
        generations=1,
        games_per_gen=2,
        self_play_sims=6,
        arena_games=2,
        arena_sims=4,
        benchmark_games=2,
        benchmark_sims=4,
        train_steps=5,
        batch_size=16,
        num_workers=1,
        seed=7,
    )

    history = run_training_pipeline(cfg, model_cfg=tiny_model_cfg, resume=False, verbose=False)
    assert len(history) == 2  # Gen 0 + Gen 1
    assert (tmp_path / "gen_00.pt").exists()
    assert (tmp_path / "gen_01.pt").exists()
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "replay_buffer.npz").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "elo_progression.png").exists()

    # Verify resume appends Generation 2 cleanly
    history2 = run_training_pipeline(cfg, model_cfg=tiny_model_cfg, resume=True, verbose=False)
    assert len(history2) == 3
    assert history2[-1]["generation"] == 2
    saved_json = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert len(saved_json) == 3