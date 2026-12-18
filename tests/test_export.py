"""Unit tests for ONNX single-file export, numerical parity, and web bundle generation."""

from __future__ import annotations

import json
from pathlib import Path

from model.export_onnx import (
    export_checkpoint_to_onnx,
    export_web_bundle,
)
from model.network import AlphaZeroNet, ModelConfig, save_checkpoint


def test_onnx_export_single_file_and_numerical_parity(tmp_path: Path) -> None:
    model = AlphaZeroNet(ModelConfig(channels=32, num_res_blocks=2)).eval()
    ckpt_path = tmp_path / "test_model.pt"
    onnx_path = tmp_path / "test_model.onnx"
    save_checkpoint(model, ckpt_path, meta={"generation": 1, "elo": 1050.0})

    report = export_checkpoint_to_onnx(ckpt_path, onnx_path, atol=1e-4)

    assert onnx_path.exists()
    # Must be self-contained (no external .data sidecar that breaks browser fetch)
    assert not Path(f"{onnx_path}.data").exists()
    assert report.file_size_kb > 10.0
    assert report.max_policy_diff < 1e-4
    assert report.max_value_diff < 1e-4


def test_export_web_bundle_builds_manifest_and_copies_metrics(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    web_dir = tmp_path / "web_models"
    ckpt_dir.mkdir()

    cfg = ModelConfig(channels=16, num_res_blocks=1)
    save_checkpoint(AlphaZeroNet(cfg), ckpt_dir / "gen_00.pt")
    save_checkpoint(AlphaZeroNet(cfg), ckpt_dir / "gen_02.pt")
    save_checkpoint(AlphaZeroNet(cfg), ckpt_dir / "best.pt")

    metrics = [
        {"generation": 0, "elo": 1000.0, "promoted": True, "vs_random_score": 0.5, "vs_greedy_score": 0.2},
        {"generation": 1, "elo": 1050.0, "promoted": True, "vs_random_score": 0.6, "vs_greedy_score": 0.25},
        {"generation": 2, "elo": 1120.0, "promoted": True, "vs_random_score": 0.75, "vs_greedy_score": 0.35},
        {"generation": 3, "elo": 1200.0, "promoted": True, "vs_random_score": 0.85, "vs_greedy_score": 0.45},
    ]
    (ckpt_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    manifest = export_web_bundle(ckpt_dir, web_dir)

    assert len(manifest) == 3
    assert [m["id"] for m in manifest] == ["gen_00", "gen_02", "best"]
    assert (web_dir / "gen_00.onnx").exists()
    assert (web_dir / "gen_mid.onnx").exists()
    assert (web_dir / "best.onnx").exists()
    assert (web_dir / "manifest.json").exists()
    assert (web_dir / "metrics.json").exists()