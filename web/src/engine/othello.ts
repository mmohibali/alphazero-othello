export const BOARD_SIZE = 8;
export const NUM_SQUARES = 64;
export const PASS_ACTION = 64;
export const ACTION_SPACE_SIZE = 65;

export const BLACK = 1 as const;
export const WHITE = -1 as const;
export type Player = typeof BLACK | typeof WHITE;

const FULL_MASK = 0xffffffffffffffffn;
const HORIZ_INNER_MASK = 0x7e7e7e7e7e7e7e7en;
const VERT_INNER_MASK = 0x00ffffffffffff00n;
const DIAG_INNER_MASK = 0x007e7e7e7e7e7e00n;

export const INITIAL_BLACK_BB = (1n << 28n) | (1n << 35n);
export const INITIAL_WHITE_BB = (1n << 27n) | (1n << 36n);

export function popcount(bb: bigint): number {
  let x = bb & FULL_MASK;
  let count = 0;
  while (x !== 0n) {
    x &= x - 1n;
    count++;
  }
  return count;
}

export function legalMovesBitmask(playerBb: bigint, oppBb: bigint): bigint {
  const empty = ~(playerBb | oppBb) & FULL_MASK;
  let moves = 0n;

  // Horizontal (East << 1, West >> 1)
  let m = oppBb & HORIZ_INNER_MASK;
  let t = (playerBb << 1n) & m;
  t |= (t << 1n) & m;
  t |= (t << 1n) & m;
  t |= (t << 1n) & m;
  t |= (t << 1n) & m;
  t |= (t << 1n) & m;
  moves |= (t << 1n) & empty;

  t = (playerBb >> 1n) & m;
  t |= (t >> 1n) & m;
  t |= (t >> 1n) & m;
  t |= (t >> 1n) & m;
  t |= (t >> 1n) & m;
  t |= (t >> 1n) & m;
  moves |= (t >> 1n) & empty;

  // Vertical (South << 8, North >> 8)
  m = oppBb & VERT_INNER_MASK;
  t = (playerBb << 8n) & m;
  t |= (t << 8n) & m;
  t |= (t << 8n) & m;
  t |= (t << 8n) & m;
  t |= (t << 8n) & m;
  t |= (t << 8n) & m;
  moves |= (t << 8n) & empty;

  t = (playerBb >> 8n) & m;
  t |= (t >> 8n) & m;
  t |= (t >> 8n) & m;
  t |= (t >> 8n) & m;
  t |= (t >> 8n) & m;
  t |= (t >> 8n) & m;
  moves |= (t >> 8n) & empty;

  // Diagonals (SE << 9, NW >> 9, SW << 7, NE >> 7)
  m = oppBb & DIAG_INNER_MASK;
  t = (playerBb << 9n) & m;
  t |= (t << 9n) & m;
  t |= (t << 9n) & m;
  t |= (t << 9n) & m;
  t |= (t << 9n) & m;
  t |= (t << 9n) & m;
  moves |= (t << 9n) & empty;

  t = (playerBb >> 9n) & m;
  t |= (t >> 9n) & m;
  t |= (t >> 9n) & m;
  t |= (t >> 9n) & m;
  t |= (t >> 9n) & m;
  t |= (t >> 9n) & m;
  moves |= (t >> 9n) & empty;

  t = (playerBb << 7n) & m;
  t |= (t << 7n) & m;
  t |= (t << 7n) & m;
  t |= (t << 7n) & m;
  t |= (t << 7n) & m;
  t |= (t << 7n) & m;
  moves |= (t << 7n) & empty;

  t = (playerBb >> 7n) & m;
  t |= (t >> 7n) & m;
  t |= (t >> 7n) & m;
  t |= (t >> 7n) & m;
  t |= (t >> 7n) & m;
  t |= (t >> 7n) & m;
  moves |= (t >> 7n) & empty;

  return moves & FULL_MASK;
}

export function computeFlips(
  playerBb: bigint,
  oppBb: bigint,
  moveBit: bigint
): bigint {
  let flips = 0n;

  // Horizontal
  let m = oppBb & HORIZ_INNER_MASK;
  let t = (moveBit << 1n) & m;
  t |= (t << 1n) & m;
  t |= (t << 1n) & m;
  t |= (t << 1n) & m;
  t |= (t << 1n) & m;
  t |= (t << 1n) & m;
  if (((t << 1n) & playerBb) !== 0n) flips |= t;

  t = (moveBit >> 1n) & m;
  t |= (t >> 1n) & m;
  t |= (t >> 1n) & m;
  t |= (t >> 1n) & m;
  t |= (t >> 1n) & m;
  t |= (t >> 1n) & m;
  if (((t >> 1n) & playerBb) !== 0n) flips |= t;

  // Vertical
  m = oppBb & VERT_INNER_MASK;
  t = (moveBit << 8n) & m;
  t |= (t << 8n) & m;
  t |= (t << 8n) & m;
  t |= (t << 8n) & m;
  t |= (t << 8n) & m;
  t |= (t << 8n) & m;
  if (((t << 8n) & playerBb) !== 0n) flips |= t;

  t = (moveBit >> 8n) & m;
  t |= (t >> 8n) & m;
  t |= (t >> 8n) & m;
  t |= (t >> 8n) & m;
  t |= (t >> 8n) & m;
  t |= (t >> 8n) & m;
  if (((t >> 8n) & playerBb) !== 0n) flips |= t;

  // Diagonals
  m = oppBb & DIAG_INNER_MASK;
  t = (moveBit << 9n) & m;
  t |= (t << 9n) & m;
  t |= (t << 9n) & m;
  t |= (t << 9n) & m;
  t |= (t << 9n) & m;
  t |= (t << 9n) & m;
  if (((t << 9n) & playerBb) !== 0n) flips |= t;

  t = (moveBit >> 9n) & m;
  t |= (t >> 9n) & m;
  t |= (t >> 9n) & m;
  t |= (t >> 9n) & m;
  t |= (t >> 9n) & m;
  t |= (t >> 9n) & m;
  if (((t >> 9n) & playerBb) !== 0n) flips |= t;

  t = (moveBit << 7n) & m;
  t |= (t << 7n) & m;
  t |= (t << 7n) & m;
  t |= (t << 7n) & m;
  t |= (t << 7n) & m;
  t |= (t << 7n) & m;
  if (((t << 7n) & playerBb) !== 0n) flips |= t;

  t = (moveBit >> 7n) & m;
  t |= (t >> 7n) & m;
  t |= (t >> 7n) & m;
  t |= (t >> 7n) & m;
  t |= (t >> 7n) & m;
  t |= (t >> 7n) & m;
  if (((t >> 7n) & playerBb) !== 0n) flips |= t;

  return flips;
}

export function actionToAlgebraic(action: number): string {
  if (action === PASS_ACTION) return "pass";
  const row = Math.floor(action / BOARD_SIZE);
  const col = action % BOARD_SIZE;
  return `${String.fromCharCode(97 + col)}${row + 1}`;
}

export interface SerializedState {
  playerBb: string;
  oppBb: string;
  currentPlayer: Player;
}

export class OthelloState {
  readonly playerBb: bigint;
  readonly oppBb: bigint;
  readonly currentPlayer: Player;

  constructor(playerBb: bigint, oppBb: bigint, currentPlayer: Player = BLACK) {
    this.playerBb = playerBb & FULL_MASK;
    this.oppBb = oppBb & FULL_MASK;
    this.currentPlayer = currentPlayer;
  }

  static initial(): OthelloState {
    return new OthelloState(INITIAL_BLACK_BB, INITIAL_WHITE_BB, BLACK);
  }

  static deserialize(data: SerializedState): OthelloState {
    return new OthelloState(
      BigInt(data.playerBb),
      BigInt(data.oppBb),
      data.currentPlayer
    );
  }

  serialize(): SerializedState {
    return {
      playerBb: this.playerBb.toString(),
      oppBb: this.oppBb.toString(),
      currentPlayer: this.currentPlayer,
    };
  }

  legalMovesMask(): bigint {
    return legalMovesBitmask(this.playerBb, this.oppBb);
  }

  isTerminal(): boolean {
    if (legalMovesBitmask(this.playerBb, this.oppBb) !== 0n) return false;
    return legalMovesBitmask(this.oppBb, this.playerBb) === 0n;
  }

  legalActions(): number[] {
    const mask = legalMovesBitmask(this.playerBb, this.oppBb);
    if (mask !== 0n) {
      const actions: number[] = [];
      for (let i = 0; i < NUM_SQUARES; i++) {
        if (((mask >> BigInt(i)) & 1n) !== 0n) actions.push(i);
      }
      return actions;
    }
    if (legalMovesBitmask(this.oppBb, this.playerBb) !== 0n) {
      return [PASS_ACTION];
    }
    return [];
  }

  legalActionMask(): Float32Array {
    const arr = new Float32Array(ACTION_SPACE_SIZE);
    const mask = legalMovesBitmask(this.playerBb, this.oppBb);
    if (mask !== 0n) {
      for (let i = 0; i < NUM_SQUARES; i++) {
        if (((mask >> BigInt(i)) & 1n) !== 0n) arr[i] = 1.0;
      }
    } else if (legalMovesBitmask(this.oppBb, this.playerBb) !== 0n) {
      arr[PASS_ACTION] = 1.0;
    }
    return arr;
  }

  /** Return bit indices flipped by `action` (used for 3D flip animations in the UI). */
  getFlippedIndices(action: number): number[] {
    if (action === PASS_ACTION || action < 0 || action >= NUM_SQUARES) return [];
    const flips = computeFlips(this.playerBb, this.oppBb, 1n << BigInt(action));
    const indices: number[] = [];
    for (let i = 0; i < NUM_SQUARES; i++) {
      if (((flips >> BigInt(i)) & 1n) !== 0n) indices.push(i);
    }
    return indices;
  }

  applyAction(action: number): OthelloState {
    if (action === PASS_ACTION) {
      if (legalMovesBitmask(this.playerBb, this.oppBb) !== 0n) {
        throw new Error("Cannot pass when legal board moves exist.");
      }
      if (legalMovesBitmask(this.oppBb, this.playerBb) === 0n) {
        throw new Error("Cannot pass in a terminal game state.");
      }
      return new OthelloState(
        this.oppBb,
        this.playerBb,
        (this.currentPlayer * -1) as Player
      );
    }

    if (action < 0 || action >= NUM_SQUARES) {
      throw new Error(`Action out of range: ${action}`);
    }
    const moveBit = 1n << BigInt(action);
    if (((this.playerBb | this.oppBb) & moveBit) !== 0n) {
      throw new Error(`Square ${actionToAlgebraic(action)} is already occupied.`);
    }
    const flips = computeFlips(this.playerBb, this.oppBb, moveBit);
    if (flips === 0n) {
      throw new Error(`Illegal move at ${actionToAlgebraic(action)}.`);
    }

    const newPlayer = this.playerBb | moveBit | flips;
    const newOpp = this.oppBb ^ flips;
    return new OthelloState(
      newOpp,
      newPlayer,
      (this.currentPlayer * -1) as Player
    );
  }

  terminalValue(): number {
    const p = popcount(this.playerBb);
    const o = popcount(this.oppBb);
    if (p > o) return 1.0;
    if (p < o) return -1.0;
    return 0.0;
  }

  score(): [number, number] {
    const p = popcount(this.playerBb);
    const o = popcount(this.oppBb);
    return this.currentPlayer === BLACK ? [p, o] : [o, p];
  }

  /** Encode canonical (3, 8, 8) Float32Array matching Python `OthelloState.to_tensor()`. */
  toTensor(): Float32Array {
    const out = new Float32Array(3 * NUM_SQUARES);
    const moves = legalMovesBitmask(this.playerBb, this.oppBb);
    for (let i = 0; i < NUM_SQUARES; i++) {
      const bit = 1n << BigInt(i);
      if ((this.playerBb & bit) !== 0n) out[i] = 1.0;
      if ((this.oppBb & bit) !== 0n) out[NUM_SQUARES + i] = 1.0;
      if ((moves & bit) !== 0n) out[2 * NUM_SQUARES + i] = 1.0;
    }
    return out;
  }

  /** Flat length-64 board where +1 = Black, -1 = White, 0 = Empty. */
  toFlatBoard(): Int8Array {
    const grid = new Int8Array(NUM_SQUARES);
    const blackBb = this.currentPlayer === BLACK ? this.playerBb : this.oppBb;
    const whiteBb = this.currentPlayer === BLACK ? this.oppBb : this.playerBb;
    for (let i = 0; i < NUM_SQUARES; i++) {
      const bit = 1n << BigInt(i);
      if ((blackBb & bit) !== 0n) grid[i] = BLACK;
      else if ((whiteBb & bit) !== 0n) grid[i] = WHITE;
    }
    return grid;
  }
}