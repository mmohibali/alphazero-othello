import { describe, expect, it } from "vitest";
import {
  ACTION_SPACE_SIZE,
  BLACK,
  OthelloState,
  PASS_ACTION,
  actionToAlgebraic,
} from "./othello";
import { runMCTS, type BatchEvaluator } from "../mcts/search";

function perft(state: OthelloState, depth: number): number {
  if (depth === 0) return 1;
  const actions = state.legalActions();
  if (actions.length === 0) return 0;
  let nodes = 0;
  for (const a of actions) {
    nodes += perft(state.applyAction(a), depth - 1);
  }
  return nodes;
}

const uniformEvaluator: BatchEvaluator = {
  async predictBatch(_tensors, legalMasks) {
    const priors = legalMasks.map((mask) => {
      const out = new Float32Array(ACTION_SPACE_SIZE);
      let count = 0;
      for (let i = 0; i < ACTION_SPACE_SIZE; i++) if (mask[i] > 0) count++;
      for (let i = 0; i < ACTION_SPACE_SIZE; i++) {
        if (mask[i] > 0) out[i] = 1 / count;
      }
      return out;
    });
    const values = new Float32Array(legalMasks.length);
    return { priors, values };
  },
};

describe("TypeScript 64-bit Bitboard Othello Engine", () => {
  it("matches canonical Othello Perft counts (depths 1..5)", () => {
    const init = OthelloState.initial();
    expect(perft(init, 1)).toBe(4);
    expect(perft(init, 2)).toBe(12);
    expect(perft(init, 3)).toBe(56);
    expect(perft(init, 4)).toBe(244);
    expect(perft(init, 5)).toBe(1396);
  });

  it("produces canonical (3,8,8) tensor matching Python layout", () => {
    const t = OthelloState.initial().toTensor();
    expect(t.length).toBe(192);
    let p0 = 0,
      p1 = 0,
      p2 = 0;
    for (let i = 0; i < 64; i++) {
      p0 += t[i];
      p1 += t[64 + i];
      p2 += t[128 + i];
    }
    expect(p0).toBe(2);
    expect(p1).toBe(2);
    expect(p2).toBe(4);
  });

  it("handles forced pass and wipeout", () => {
    const state = new OthelloState(1n << 1n, 1n << 0n, BLACK);
    expect(state.legalActions()).toEqual([PASS_ACTION]);
    const afterPass = state.applyAction(PASS_ACTION);
    const wipeout = afterPass.applyAction(2);
    expect(wipeout.isTerminal()).toBe(true);
    expect(wipeout.score()).toEqual([0, 3]);
  });

  it("TS MCTS avoids the 2-ply wipeout trap on row 1", async () => {
    const state = new OthelloState(
      1n << 3n,
      (1n << 2n) | (1n << 4n) | (1n << 5n) | (1n << 6n),
      BLACK
    );
    const res = await runMCTS(state, uniformEvaluator, {
      numSimulations: 60,
      batchSize: 4,
    });
    expect(actionToAlgebraic(res.bestAction)).toBe("h1");
    expect(res.qValues[7]).toBeGreaterThan(0.8);
    expect(res.qValues[1]).toBeLessThan(-0.5);
  });
});