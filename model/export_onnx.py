"""ONNX exporter, numerical parity verifier, and web bundle packager."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch

from engine.othello import OthelloState
from model.network import AlphaZeroNet, load_checkpoint


@dataclass(frozen=True)
class ExportReport:
    """Metadata and numerical parity summary for an exported ONNX model."""

    onnx_path: str
    file_size_kb: float
    param_count: int
    max_policy_diff: float
    max_value_diff: float


def _pack_single_file_onnx(output_path: Path) -> None:
    """Ensure weights are embedded inside a single `.onnx` file (no `.onnx.data` sidecar)."""
    data_sidecar = Path(f"{output_path}.data")
    if data_sidecar.exists():
        proto = onnx.load(str(output_path), load_external_data=True)
        onnx.save_model(proto, str(output_path), save_as_external_data=False)
        data_sidecar.unlink()


def export_model_to_onnx(
    model: AlphaZeroNet,
    output_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """Export an `AlphaZeroNet` instance to a self-contained ONNX file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    # Batch size 2 avoids torch.export's 0/1 batch specialization when exporting dynamic dims
    dummy_input = torch.zeros(2, 3, 8, 8, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        (dummy_input,),
        str(output_path),
        export_params=True,
        opset_version=max(opset_version, 18),
        input_names=["board"],
        output_names=["policy_logits", "value"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch_size", min=1)}},
        external_data=False,
        dynamo=True,
    )

    _pack_single_file_onnx(output_path)

    # Validate structural integrity of the exported ONNX graph
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    return output_path


def _sample_real_boards(num_boards: int = 12, seed: int = 42) -> np.ndarray:
    """Generate diverse real Othello board tensors across opening/midgame/endgame."""
    rng = random.Random(seed)
    tensors: List[np.ndarray] = [OthelloState.initial().to_tensor()]
    state = OthelloState.initial()

    while len(tensors) < num_boards:
        if state.is_terminal():
            state = OthelloState.initial()
        actions = state.legal_actions()
        state = state.apply_action(rng.choice(actions))
        if not state.is_terminal():
            tensors.append(state.to_tensor())

    return np.stack(tensors, axis=0).astype(np.float32)


def verify_onnx_parity(
    model: AlphaZeroNet,
    onnx_path: str | Path,
    atol: float = 1e-4,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compare PyTorch vs ONNX Runtime outputs for single (B=1) and batched (B=8) inputs.

    Returns:
        `(max_policy_abs_diff, max_value_abs_diff)`.
    """
    model_cpu = model.to("cpu").eval()
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )

    boards = _sample_real_boards(num_boards=9, seed=seed)
    test_batches = [boards[:1], boards[1:9]]

    max_policy_diff = 0.0
    max_value_diff = 0.0

    for batch in test_batches:
        with torch.no_grad():
            pt_logits, pt_val = model_cpu(torch.from_numpy(batch))
            pt_logits_np = pt_logits.numpy()
            pt_val_np = pt_val.numpy()

        ort_logits, ort_val = session.run(
            ["policy_logits", "value"], {"board": batch}
        )

        p_diff = float(np.max(np.abs(pt_logits_np - ort_logits)))
        v_diff = float(np.max(np.abs(pt_val_np - ort_val)))
        max_policy_diff = max(max_policy_diff, p_diff)
        max_value_diff = max(max_value_diff, v_diff)

    if max_policy_diff > atol or max_value_diff > atol:
        raise AssertionError(
            f"ONNX parity failed (atol={atol}): "
            f"policy_diff={max_policy_diff:.2e}, value_diff={max_value_diff:.2e}"
        )

    return max_policy_diff, max_value_diff


def export_checkpoint_to_onnx(
    ckpt_path: str | Path,
    output_path: str | Path,
    atol: float = 1e-4,
) -> ExportReport:
    """Load a `.pt` checkpoint, export to `.onnx`, and verify numerical parity."""
    model, _ = load_checkpoint(ckpt_path, device="cpu")
    onnx_file = export_model_to_onnx(model, output_path)
    p_diff, v_diff = verify_onnx_parity(model, onnx_file, atol=atol)

    return ExportReport(
        onnx_path=str(onnx_file),
        file_size_kb=round(onnx_file.stat().st_size / 1024.0, 1),
        param_count=model.count_parameters(),
        max_policy_diff=p_diff,
        max_value_diff=v_diff,
    )


def export_web_bundle(
    checkpoint_dir: str | Path = "checkpoints",
    web_models_dir: str | Path = "web/public/models",
) -> List[Dict[str, Any]]:
    """Export Gen 0, mid-training, and Best checkpoints + manifest for the React app."""
    ckpt_dir = Path(checkpoint_dir)
    out_dir = Path(web_models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = ckpt_dir / "metrics.json"
    history: List[Dict[str, Any]] = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else []
    )

    if metrics_path.exists():
        shutil.copy2(metrics_path, out_dir / "metrics.json")

    # Select up to 3 representative checkpoints for the Time-Machine selector
    candidates: List[Tuple[str, str, str, Path, Dict[str, Any]]] = []

    gen0_pt = ckpt_dir / "gen_00.pt"
    if gen0_pt.exists():
        meta0 = history[0] if history else {"generation": 0, "elo": 1000.0}
        candidates.append((
            "gen_00",
            "Gen 0 (Untrained)",
            "gen_00.onnx",
            gen0_pt,
            meta0,
        ))

    # Pick a promoted intermediate generation (excluding Gen 0 and final champion) that exists on disk
    promoted = [r for r in history if r.get("promoted") and r.get("generation", 0) > 0]
    intermediate = [
        r for r in promoted[:-1]
        if (ckpt_dir / f"gen_{int(r['generation']):02d}.pt").exists()
    ]
    if intermediate:
        mid_row = intermediate[len(intermediate) // 2]
        mid_gen = int(mid_row["generation"])
        candidates.append((
            f"gen_{mid_gen:02d}",
            f"Gen {mid_gen} (Mid-Training)",
            "gen_mid.onnx",
            ckpt_dir / f"gen_{mid_gen:02d}.pt",
            mid_row,
        ))

    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        best_meta = promoted[-1] if promoted else (history[-1] if history else {})
        best_gen = best_meta.get("generation", "Best")
        candidates.append((
            "best",
            f"Champion (Gen {best_gen})",
            "best.onnx",
            best_pt,
            best_meta,
        ))

    if not candidates:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    manifest: List[Dict[str, Any]] = []
    for model_id, label, filename, pt_path, meta in candidates:
        report = export_checkpoint_to_onnx(pt_path, out_dir / filename)
        manifest.append({
            "id": model_id,
            "label": label,
            "file": f"models/{filename}",
            "generation": meta.get("generation", 0),
            "elo": meta.get("elo", 1000.0),
            "vs_random_score": meta.get("vs_random_score", 0.5),
            "vs_greedy_score": meta.get("vs_greedy_score", 0.0),
            "size_kb": report.file_size_kb,
            "params": report.param_count,
            "max_policy_diff": float(f"{report.max_policy_diff:.2e}"),
            "max_value_diff": float(f"{report.max_value_diff:.2e}"),
        })

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest