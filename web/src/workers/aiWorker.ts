import * as ort from "onnxruntime-web";
import { ACTION_SPACE_SIZE, NUM_SQUARES, OthelloState } from "../engine/othello";
import { maskedSoftmax, runMCTS, type BatchEvaluator } from "../mcts/search";
import type { WorkerRequest, WorkerResponse } from "../types/ai";

let session: ort.InferenceSession | null = null;
let loadedUrl = "";

class OnnxEvaluator implements BatchEvaluator {
  private readonly sess: ort.InferenceSession;

  constructor(sess: ort.InferenceSession) {
    this.sess = sess;
  }

  async predictBatch(
    tensors: Float32Array[],
    legalMasks: Float32Array[]
  ): Promise<{ priors: Float32Array[]; values: Float32Array }> {
    const batch = tensors.length;
    const planeLen = 3 * NUM_SQUARES;
    const flatInput = new Float32Array(batch * planeLen);
    for (let b = 0; b < batch; b++) {
      flatInput.set(tensors[b], b * planeLen);
    }

    const inputTensor = new ort.Tensor("float32", flatInput, [batch, 3, 8, 8]);
    const outputs = await this.sess.run({ board: inputTensor });
    const logitsData = outputs.policy_logits.data as Float32Array;
    const valueData = outputs.value.data as Float32Array;

    const priors: Float32Array[] = [];
    const values = new Float32Array(batch);
    for (let b = 0; b < batch; b++) {
      const slice = logitsData.subarray(
        b * ACTION_SPACE_SIZE,
        (b + 1) * ACTION_SPACE_SIZE
      );
      priors.push(maskedSoftmax(slice, legalMasks[b]));
      values[b] = valueData[b];
    }
    return { priors, values };
  }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === "load") {
      const t0 = performance.now();
      ort.env.wasm.wasmPaths = msg.wasmBaseUrl;
      // Single-threaded WASM avoids SharedArrayBuffer / COOP-COEP restrictions on static hosts
      ort.env.wasm.numThreads = 1;

      if (loadedUrl !== msg.modelUrl || session === null) {
        if (session) {
          await session.release();
          session = null;
        }
        session = await ort.InferenceSession.create(msg.modelUrl, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        loadedUrl = msg.modelUrl;
      }

      const resp: WorkerResponse = {
        type: "loaded",
        requestId: msg.requestId,
        loadMs: performance.now() - t0,
      };
      self.postMessage(resp);
      return;
    }

    if (msg.type === "search") {
      if (!session) {
        throw new Error("ONNX model is not loaded yet.");
      }
      const state = OthelloState.deserialize(msg.state);
      const evaluator = new OnnxEvaluator(session);
      const telemetry = await runMCTS(state, evaluator, {
        numSimulations: msg.numSimulations,
        batchSize: 4,
      });
      const resp: WorkerResponse = {
        type: "result",
        requestId: msg.requestId,
        telemetry,
      };
      self.postMessage(resp);
    }
  } catch (err) {
    const resp: WorkerResponse = {
      type: "error",
      requestId: msg.requestId,
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(resp);
  }
};