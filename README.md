# AlphaZero-Lite: 8×8 Othello (MCTS + SE-ResNet + ONNX Runtime Web)

A from-scratch implementation of the **AlphaZero** reinforcement learning algorithm for **8×8 Othello (Reversi)**—zero external datasets, zero hand-coded game heuristics, and **zero backend server**. All training data is generated via multiprocess self-play, evaluated through paired-opening Arena gating, exported to self-contained `.onnx` models (~1.32 MB each), and executed client-side inside a React + TypeScript Web Worker.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Play_in_Browser-10b981?style=for-the-badge&logo=vercel&logoColor=white)](https://mmohibali.github.io/alphazero-othello/)
[![CI](https://img.shields.io/github/actions/workflow/status/mmohibali/alphazero-othello/ci.yml?branch=main&style=for-the-badge&label=CI%20Tests)](https://github.com/mmohibali/alphazero-othello/actions)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-SE--ResNet-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX_Runtime_Web-WASM-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![React](https://img.shields.io/badge/React_19_+_TypeScript-Vite-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)

---

## Interface & Live MCTS Analysis

### Interactive Analysis Arena & Visit Heatmap
![AlphaZero-Lite Analysis Arena](docs/assets/arena-heatmap.png)

### Endgame Telemetry & Evaluation Trajectory
![AlphaZero-Lite Endgame](docs/assets/arena-endgame.png)

### Self-Play Elo Progression & Benchmark Dashboard
![AlphaZero-Lite Elo Dashboard](docs/assets/elo-dashboard.png)

---

## System Architecture

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                      PYTHON SELF-PLAY TRAINING FACTORY                    │
│                                                                           │
│  64-Bit Bitboard Engine  ──►  PUCT MCTS (Virtual-Loss Batching, FPU)      │
│  (Dumb7Fill, D4 8× Sym)               │                                   │
│                                       ▼                                   │
│  Circular Replay Buffer  ◄──  Multiprocess Self-Play Workers (spawn)      │
│         │                                                                 │
│         ▼                                                                 │
│  Dual-Head SE-ResNet (319k params) ──► Paired-Opening Arena Gating (≥55%) │
│         │                                                                 │
│         ▼  (ONNX Export + Parity Check < 1e-6)                            │
└─────────┼─────────────────────────────────────────────────────────────────┘
          ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                  ZERO-BACKEND BROWSER GUI (REACT + TS)                    │
│                                                                           │
│  BigInt 64-Bit Bitboard ◄──► Web Worker (ONNX Runtime Web + PUCT MCTS)    │
│                                       │                                   │
│  Live Visit Heatmap • Stockfish-Style Eval Bar • Principal Variation      │
│  Checkpoint Time-Machine (Gen 0 / Gen 3 / Gen 5) • Elo Dashboard          │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## Engineering Highlights & Verified Benchmarks

| Component | Implementation Detail | Verified Metric |
| :--- | :--- | :--- |
| **Bitboard Engine** | 64-bit integer Dumb7Fill ray-casting (Python & TS `BigInt`) | **8,759 moves/sec** (`2.17×` vs 2D array) • **Perft(6) = 8,200** in `0.153s` (`53,432 nodes/sec`) |
| **Neural Network** | 4-block Squeeze-and-Excitation ResNet (64 ch, Policy + Value heads) | **319,112 params** (`~1.32 MB` ONNX) • `2.97 ms/board` CPU eval |
| **PUCT MCTS** | Virtual-loss leaf batching, First Play Urgency (FPU), Dirichlet noise, tree reuse | **572 sims/sec** at `batch_size=4` (`1.92×` speedup vs `batch_size=1`) |
| **Self-Play Training** | 6 generations, 72 games, 8× D4 dihedral symmetry (`34,992` samples) | **+322.9 Elo** (`1000.0 → 1322.9`), **90% vs Random** (up from 45%), **80% (8W–2L)** Gen 5 vs Gen 0 paired |
| **Arena Gating** | Color-swapped paired-opening matches (`≥55%` promotion gate) | Promoted 4/6 generations; rejected regressions in Gen 02 & Gen 06 |
| **ONNX Export** | Single-file opset 18 export (`gen_00`, `gen_mid`, `best`) | Numerical parity: **Policy ≤ `1.3e-6`**, **Value ≤ `5.7e-7`** |
| **Automated Tests** | Perft(1–6), 200-game differential fuzzing, tactical puzzles, parity, Vitest | **42 / 42 tests passing** (`38 pytest` + `4 vitest`) in GitHub Actions CI |

---

## Key Features in the Web App

* **Real-Time MCTS Visit Heatmap:** Legal squares glow proportional to MCTS visit counts, with hover inspection showing Visit Count ($N$), Neural Policy Prior ($P$), and backed-up Value ($Q$).
* **Checkpoint Time-Machine:** Switch seamlessly between **Gen 0 (Untrained)**, **Gen 3 (Mid-Training)**, and **Champion (Gen 5)**—or pit two different checkpoints head-to-head in **AI vs. AI** mode.
* **Grandmaster Telemetry Dock:** Flush Stockfish-style Eval Bar, live **Advantage Trajectory** sparkline across the full match, Principal Variation readout, clickable candidate-move table, and 2-column tournament scoresheet.
* **Client-Side Web Worker Execution:** All ONNX Runtime Web WASM inference and MCTS simulations run on a background thread so 3D disc flip animations stay locked at 60 FPS.

---

## Local Setup & Commands

### 1. Python Engine, Tests & Training
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run all 38 Python tests (Perft, fuzzing, MCTS puzzles, training, ONNX parity)
pytest

# Run bitboard speed benchmark
python -m scripts.benchmark_engine

# Continue self-play training from existing checkpoints (--resume)
python -m scripts.train --resume --generations 4 --games-per-gen 16 --self-play-sims 48 --workers 4

# Export updated checkpoints + manifest to the web app
python -m scripts.export_web_models
```

### 2. React + ONNX Runtime Web UI
```bash
cd web
npm install
npm test        # Run TypeScript BigInt bitboard & MCTS Vitest suite
npm run dev     # Launch local development server
npm run build   # Type-check and build production bundle
```

---

## Repository Structure

```text
alphazero-othello/
├── engine/         # 64-bit Python bitboard Othello engine & D4 symmetries
├── model/          # Dual-head SE-ResNet, AlphaZero loss & ONNX exporter
├── mcts/           # PUCT MCTS with FPU, Dirichlet noise & virtual-loss batching
├── training/       # Circular replay buffer, multiprocess self-play & AdamW trainer
├── eval/           # Random/PositionalGreedy baselines, paired Arena, Elo & plotting
├── scripts/        # CLI tools for training, benchmarking & ONNX web bundling
├── tests/          # 38 pytest unit, fuzz, tactical & numerical parity tests
├── web/            # React 19 + TypeScript + Tailwind v4 + ONNX Runtime Web UI
└── .github/        # CI (pytest + vitest + vite build) & GitHub Pages auto-deploy
```