# AlphaZero-Lite: 8×8 Othello (MCTS + SE-ResNet + ONNX Runtime Web)

A from-scratch implementation of the **AlphaZero** reinforcement learning algorithm for **8×8 Othello (Reversi)**—zero external datasets, zero hand-coded game heuristics, and **zero backend server**. All training data is generated via multiprocess self-play, evaluated through paired-opening Arena gating, exported to self-contained `.onnx` models (~1.32 MB each), and executed client-side inside a React + TypeScript Web Worker.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Play_in_Browser-10b981?style=for-the-badge&logo=vercel&logoColor=white)](https://mmohibali.github.io/alphazero-othello/)
[![CI](https://img.shields.io/github/actions/workflow/status/mmohibali/alphazero-othello/ci.yml?branch=main&style=for-the-badge&label=CI%20Tests)](https://github.com/mmohibali/alphazero-othello/actions)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-SE--ResNet-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX_Runtime_Web-WASM-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![React](https://img.shields.io/badge/React_19_+_TypeScript-Vite-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)

<br />

<div align="center">
  <img src="docs/assets/arena-heatmap.png" alt="AlphaZero-Lite Live MCTS Analysis Arena" width="95%" />
  <br />
  <sub>Play against trained checkpoints in real time while inspecting the live MCTS visit heatmap, Principal Variation, and evaluation trajectory.</sub>
</div>

---

## Highlights

* **64-Bit Bitboard Engine (Python + TypeScript `BigInt`):** Parallel bitwise ray-casting (`Dumb7Fill`) with zero-loop tensor encoding, verified against canonical Othello `Perft(1–6)` counts and 200 full-game differential fuzz runs.
* **Compact Dual-Head SE-ResNet:** 4 residual blocks with Squeeze-and-Excitation channel attention (`319,112` parameters, `~1.32 MB` ONNX) giving a `3×3` conv trunk global `8×8` board vision.
* **PUCT MCTS with Virtual-Loss Batching:** Batched leaf evaluation (`572 sims/sec` on CPU), First Play Urgency (FPU), Dirichlet root noise, and subtree reuse.
* **Self-Play RL + Paired Arena Gating:** 8× dihedral (`D4`) symmetry augmentation, resumable circular replay buffer, and color-swapped paired-opening gating (`≥55%` threshold) that automatically rejects weaker checkpoints.
* **Zero-Backend Browser Inference:** Runs PyTorch-exported `.onnx` models inside a background Web Worker via **ONNX Runtime Web (WASM)** with numerical parity `< 1.3e-6`.

---

## Interface Gallery

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/arena-endgame.png" alt="Endgame Telemetry & Eval Trajectory" />
      <br />
      <sub><b>Endgame Analysis</b> — Flush eval bar, advantage sparkline, scoresheet & winner detection</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/elo-dashboard.png" alt="Self-Play Elo Progression Dashboard" />
      <br />
      <sub><b>Elo & Training Dashboard</b> — Live Elo climb (+322.9), benchmark curves & generation audit log</sub>
    </td>
  </tr>
</table>

---

## System Architecture

```mermaid
flowchart TB
    subgraph TRAIN["Python Self-Play Training Factory"]
        direction LR
        BB["64-Bit Bitboard Engine<br/>Dumb7Fill · 8x D4 Sym"] --> MCTS["PUCT MCTS Engine<br/>Virtual-Loss Batching · FPU"]
        MCTS --> SP["Multiprocess Self-Play<br/>Windows Spawn Workers"]
        SP --> BUF["Circular Replay Buffer<br/>34,992 Augmented Samples"]
        BUF --> NET["Dual-Head SE-ResNet<br/>319k Params · AdamW"]
        NET --> ARENA["Paired-Opening Arena<br/>55% Promotion Gate"]
        ARENA -.->|Promoted Champion| MCTS
    end

    ARENA -->|"ONNX Opset 18 Export<br/>Parity &lt; 1.3e-6 (~1.32 MB)"| BUNDLE["Web Model Bundle<br/>gen_00 · gen_mid · best"]

    subgraph WEB["Zero-Backend Browser Studio (React 19 + TypeScript)"]
        direction LR
        WORKER["Web Worker Thread<br/>ONNX Runtime Web + TS MCTS"] <--> TSBB["TS BigInt Bitboard<br/>Exact Perft Parity"]
        WORKER --> UI["Obsidian Studio UI<br/>Heatmap · Eval Bar · PV · Elo Tab"]
    end

    BUNDLE --> WORKER

    style TRAIN fill:#0f172a,stroke:#334155,color:#e2e8f0
    style WEB fill:#091f18,stroke:#10b981,color:#ecfdf5
    style BUNDLE fill:#1e293b,stroke:#38bdf8,color:#f8fafc
```

---

## Verified Benchmarks & Training Progression

| Subsystem | Metric | Result |
| :--- | :--- | :--- |
| **Bitboard Engine** | Random rollout throughput | **8,759 moves/sec** (`2.17×` faster than 2D array oracle) |
| **Bitboard Correctness** | Canonical `Perft(6)` | **8,200 leaf nodes** in `0.153s` (`53,432 nodes/sec`) |
| **SE-ResNet Footprint** | Parameters / ONNX size / CPU eval | **319,112 params** · **~1.32 MB** · **2.97 ms/board** |
| **PUCT MCTS Batching** | `batch_size=4` vs `batch_size=1` | **572 sims/sec** (`1.92×` speedup on CPU) |
| **Self-Play Elo Climb** | 6 generations (72 games, 34,992 D4 samples) | **1000.0 → 1322.9 Elo (+322.9)** · 4/6 promoted (Gen 2 & Gen 6 gated) |
| **Head-to-Head Strength** | Champion (Gen 5) vs Baselines | **90% vs Random** (up from 45%) · **80% (8W–2L)** vs Gen 0 (paired) |
| **ONNX Export Parity** | Max abs diff vs PyTorch (`B=1`, `B=8`) | Policy **`≤ 1.3e-6`** · Value **`≤ 5.7e-7`** |
| **Automated CI Suite** | GitHub Actions (`pytest` + `vitest`) | **42 / 42 passing** (`38 Python` + `4 TypeScript`) |

---

## Quick Start

### Python Engine, Tests & Self-Play Training
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run all 38 Python tests (Perft 1-6, 200-game fuzzing, MCTS puzzles, ONNX parity)
pytest

# Benchmark bitboard throughput vs 2D array reference
python -m scripts.benchmark_engine

# Continue training from existing checkpoints (--resume) and re-export ONNX models
python -m scripts.train --resume --generations 4 --games-per-gen 16 --self-play-sims 48 --workers 4
python -m scripts.export_web_models
```

### React + ONNX Runtime Web UI
```bash
cd web
npm install
npm test        # Run TypeScript BigInt bitboard & MCTS Vitest suite
npm run dev     # Start local dev server
npm run build   # Type-check and build production bundle
```

---

<details>
<summary><b>Repository Structure & Tech Stack</b></summary>

```text
alphazero-othello/
├── engine/         # 64-bit Python bitboard Othello engine & D4 dihedral symmetries
├── model/          # Dual-head SE-ResNet, AlphaZero joint loss & ONNX exporter
├── mcts/           # PUCT MCTS with FPU, Dirichlet root noise & virtual-loss batching
├── training/       # Circular replay buffer, multiprocess self-play & AdamW trainer
├── eval/           # Random/PositionalGreedy bots, paired-opening Arena & Elo plotter
├── scripts/        # CLI entrypoints for training, benchmarking & ONNX web bundling
├── tests/          # 38 pytest unit, differential fuzz, tactical & parity tests
├── web/            # React 19 + TypeScript + Tailwind v4 + ONNX Runtime Web UI
└── .github/        # CI (pytest + vitest + vite build) & GitHub Pages auto-deploy
```

**Core Stack:** Python 3.11+ · PyTorch · NumPy · ONNX / ONNX Runtime Web · React 19 · TypeScript · Tailwind CSS v4 · Vite · Vitest · Pytest · GitHub Actions

</details>