import type { SerializedState } from "../engine/othello";
import type { SearchTelemetry } from "../mcts/search";

export interface ModelManifestEntry {
  id: string;
  label: string;
  file: string;
  generation: number;
  elo: number;
  vs_random_score: number;
  vs_greedy_score: number;
  size_kb: number;
  params: number;
  max_policy_diff: number;
  max_value_diff: number;
}

export interface TrainingMetricRow {
  generation: number;
  elo: number;
  promoted: boolean;
  arena_score: number;
  arena_record?: string;
  vs_random_score: number;
  vs_greedy_score: number;
  total_loss: number | null;
  policy_loss: number | null;
  value_loss: number | null;
  buffer_size: number;
  total_self_play_games: number;
  elapsed_sec: number;
}

export type WorkerRequest =
  | { type: "load"; requestId: number; modelUrl: string; wasmBaseUrl: string }
  | {
      type: "search";
      requestId: number;
      modelUrl: string;
      wasmBaseUrl: string;
      state: SerializedState;
      numSimulations: number;
      temperature?: number;
    };

export type WorkerResponse =
  | { type: "loaded"; requestId: number; modelUrl: string; loadMs: number }
  | { type: "result"; requestId: number; telemetry: SearchTelemetry }
  | { type: "error"; requestId: number; message: string };