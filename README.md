# AlphaZero-Lite: 8×8 Othello (MCTS + Policy/Value ResNet + ONNX Web)

A from-scratch implementation of the AlphaZero algorithm for 8×8 Othello (Reversi), featuring a 64-bit bitboard engine, dual-head PyTorch ResNet, PUCT Monte Carlo Tree Search, multiprocess self-play with 8× D4 dihedral symmetry augmentation, Elo arena evaluation, and a zero-backend React + ONNX Runtime Web analysis interface.

## Status
- [x] Step 1: Project architecture & environment setup
- [ ] Step 2: 64-bit Bitboard engine & verification suite
- [ ] Step 3: Dual-head Policy/Value ResNet
- [ ] Step 4: PUCT MCTS engine
- [ ] Step 5: Self-play training pipeline
- [ ] Step 6: Arena gating & Elo progression
- [ ] Step 7: ONNX export & numerical parity verification
- [ ] Step 8: React + ONNX Runtime Web interactive analysis UI