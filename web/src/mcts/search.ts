import { ACTION_SPACE_SIZE, OthelloState } from "../engine/othello";

export interface BatchEvaluator {
  predictBatch(
    tensors: Float32Array[],
    legalMasks: Float32Array[]
  ): Promise<{ priors: Float32Array[]; values: Float32Array }>;
}

export interface MCTSOptions {
  numSimulations: number;
  cPuct?: number;
  fpuReduction?: number;
  batchSize?: number;
  virtualLoss?: number;
  temperature?: number;
}

export interface SearchTelemetry {
  bestAction: number;
  visitCounts: number[]; // length 65
  qValues: number[];     // length 65 (root player's perspective)
  priors: number[];      // length 65 (raw neural priors)
  rootValue: number;     // [-1, 1] from root player's perspective
  principalVariation: number[];
  simulationsRun: number;
  elapsedMs: number;
  nnCalls: number;
}

export function maskedSoftmax(
  logits: Float32Array,
  legalMask: Float32Array
): Float32Array {
  let maxVal = -Infinity;
  for (let i = 0; i < ACTION_SPACE_SIZE; i++) {
    if (legalMask[i] > 0 && logits[i] > maxVal) {
      maxVal = logits[i];
    }
  }
  const probs = new Float32Array(ACTION_SPACE_SIZE);
  let sum = 0;
  for (let i = 0; i < ACTION_SPACE_SIZE; i++) {
    if (legalMask[i] > 0) {
      const e = Math.exp(logits[i] - maxVal);
      probs[i] = e;
      sum += e;
    }
  }
  if (sum > 0) {
    for (let i = 0; i < ACTION_SPACE_SIZE; i++) {
      probs[i] /= sum;
    }
  }
  return probs;
}

class MCTSNode {
  readonly state: OthelloState;
  readonly prior: number;
  readonly isTerminal: boolean;
  readonly terminalVal: number;
  visitCount = 0;
  valueSum = 0;
  isExpanded = false;
  children = new Map<number, MCTSNode>();

  constructor(state: OthelloState, prior = 1.0) {
    this.state = state;
    this.prior = prior;
    this.isTerminal = state.isTerminal();
    this.terminalVal = this.isTerminal ? state.terminalValue() : 0.0;
  }

  get qValue(): number {
    return this.visitCount === 0 ? 0.0 : this.valueSum / this.visitCount;
  }

  expand(priors: Float32Array): void {
    if (this.isExpanded || this.isTerminal) return;
    for (const action of this.state.legalActions()) {
      this.children.set(
        action,
        new MCTSNode(this.state.applyAction(action), priors[action])
      );
    }
    this.isExpanded = true;
  }
}

export async function runMCTS(
  state: OthelloState,
  evaluator: BatchEvaluator,
  options: MCTSOptions
): Promise<SearchTelemetry> {
  if (state.isTerminal()) {
    throw new Error("Cannot run MCTS on a terminal state.");
  }

  const t0 = performance.now();
  const cPuct = options.cPuct ?? 1.5;
  const fpuReduction = options.fpuReduction ?? 0.2;
  const batchSize = Math.max(1, options.batchSize ?? 4);
  const virtualLoss = options.virtualLoss ?? 1.0;

  let nnCalls = 0;

  const root = new MCTSNode(state, 1.0);
  const rootEval = await evaluator.predictBatch(
    [state.toTensor()],
    [state.legalActionMask()]
  );
  nnCalls++;
  root.expand(rootEval.priors[0]);
  root.visitCount = 1;
  root.valueSum = rootEval.values[0];

  const selectChild = (node: MCTSNode, isRoot: boolean): MCTSNode => {
    const sqrtParent = Math.sqrt(Math.max(1, node.visitCount));
    const fpu =
      isRoot || node.visitCount === 0
        ? 0.0
        : Math.max(-1.0, Math.min(1.0, node.qValue - fpuReduction));

    let bestScore = -Infinity;
    let bestChild: MCTSNode | null = null;
    for (const child of node.children.values()) {
      const qFromParent = child.visitCount > 0 ? -child.qValue : fpu;
      const u = (cPuct * child.prior * sqrtParent) / (1 + child.visitCount);
      const score = qFromParent + u;
      if (score > bestScore) {
        bestScore = score;
        bestChild = child;
      }
    }
    return bestChild!;
  };

  const backpropagate = (path: MCTSNode[], leafVal: number) => {
    let v = leafVal;
    for (let i = path.length - 1; i >= 0; i--) {
      path[i].visitCount += 1;
      path[i].valueSum += v;
      v = -v;
    }
  };

  let remaining = options.numSimulations;
  while (remaining > 0) {
    const curBatch = Math.min(batchSize, remaining);
    remaining -= curBatch;

    const terminalPaths: { path: MCTSNode[]; val: number }[] = [];
    const leafPaths: { path: MCTSNode[]; leaf: MCTSNode }[] = [];
    const uniqueLeaves: MCTSNode[] = [];
    const seenLeaves = new Set<MCTSNode>();

    for (let b = 0; b < curBatch; b++) {
      let node = root;
      const path: MCTSNode[] = [node];
      while (node.isExpanded && !node.isTerminal) {
        node = selectChild(node, node === root);
        path.push(node);
      }

      if (curBatch > 1) {
        path[0].visitCount += 1;
        for (let i = 1; i < path.length; i++) {
          path[i].visitCount += 1;
          path[i].valueSum += virtualLoss;
        }
      }

      if (node.isTerminal) {
        terminalPaths.push({ path, val: node.terminalVal });
      } else {
        leafPaths.push({ path, leaf: node });
        if (!seenLeaves.has(node)) {
          seenLeaves.add(node);
          uniqueLeaves.push(node);
        }
      }
    }

    const leafValues = new Map<MCTSNode, number>();
    if (uniqueLeaves.length > 0) {
      const tensors = uniqueLeaves.map((n) => n.state.toTensor());
      const masks = uniqueLeaves.map((n) => n.state.legalActionMask());
      const res = await evaluator.predictBatch(tensors, masks);
      nnCalls++;
      for (let i = 0; i < uniqueLeaves.length; i++) {
        uniqueLeaves[i].expand(res.priors[i]);
        leafValues.set(uniqueLeaves[i], res.values[i]);
      }
    }

    for (const item of terminalPaths) {
      if (curBatch > 1) {
        item.path[0].visitCount -= 1;
        for (let i = 1; i < item.path.length; i++) {
          item.path[i].visitCount -= 1;
          item.path[i].valueSum -= virtualLoss;
        }
      }
      backpropagate(item.path, item.val);
    }

    for (const item of leafPaths) {
      if (curBatch > 1) {
        item.path[0].visitCount -= 1;
        for (let i = 1; i < item.path.length; i++) {
          item.path[i].visitCount -= 1;
          item.path[i].valueSum -= virtualLoss;
        }
      }
      backpropagate(item.path, leafValues.get(item.leaf)!);
    }
  }

  const visitCounts = new Array<number>(ACTION_SPACE_SIZE).fill(0);
  const qValues = new Array<number>(ACTION_SPACE_SIZE).fill(0);
  const priors = new Array<number>(ACTION_SPACE_SIZE).fill(0);

  let bestAction = -1;
  let maxVisits = -1;
  let bestQ = -Infinity;

  for (const [action, child] of root.children.entries()) {
    visitCounts[action] = child.visitCount;
    const qParent = child.visitCount > 0 ? -child.qValue : 0;
    qValues[action] = qParent;
    priors[action] = child.prior;

    if (
      child.visitCount > maxVisits ||
      (child.visitCount === maxVisits && qParent > bestQ)
    ) {
      maxVisits = child.visitCount;
      bestQ = qParent;
      bestAction = action;
    }
  }

  const temp = options.temperature ?? 0;
  if (temp > 1e-3) {
    const actions: number[] = [];
    const weights: number[] = [];
    let maxLog = -Infinity;
    for (const [action, child] of root.children.entries()) {
      if (child.visitCount > 0) {
        const lw = Math.log(child.visitCount) / temp;
        actions.push(action);
        weights.push(lw);
        if (lw > maxLog) maxLog = lw;
      }
    }
    let sum = 0;
    const probs = weights.map((lw) => {
      const w = Math.exp(lw - maxLog);
      sum += w;
      return w;
    });
    let r = Math.random() * sum;
    for (let i = 0; i < actions.length; i++) {
      r -= probs[i];
      if (r <= 0) {
        bestAction = actions[i];
        break;
      }
    }
  } else {
    // Random tie-breaking among equally highest-visited moves
    const tied: number[] = [];
    for (const [action, child] of root.children.entries()) {
      if (child.visitCount === maxVisits) tied.push(action);
    }
    if (tied.length > 1) {
      bestAction = tied[Math.floor(Math.random() * tied.length)];
    }
  }
  
  // Principal Variation
  const pv: number[] = [];
  let cursor: MCTSNode = root;
  for (let d = 0; d < 6; d++) {
    let topAct = -1;
    let topChild: MCTSNode | null = null;
    for (const [act, ch] of cursor.children.entries()) {
      if (
        ch.visitCount > 0 &&
        (topChild === null || ch.visitCount > topChild.visitCount)
      ) {
        topAct = act;
        topChild = ch;
      }
    }
    if (topChild === null || topAct < 0) break;
    pv.push(topAct);
    cursor = topChild;
  }

  return {
    bestAction,
    visitCounts,
    qValues,
    priors,
    rootValue: root.qValue,
    principalVariation: pv,
    simulationsRun: options.numSimulations,
    elapsedMs: performance.now() - t0,
    nnCalls,
  };
}