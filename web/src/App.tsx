import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Flame,
  GitBranch,
  ListOrdered,
  Pause,
  Play,
  RotateCcw,
  Search,
  Shuffle,
  Swords,
  Undo2,
  Volume2,
  VolumeX,
} from "lucide-react";
import {
  BLACK,
  OthelloState,
  PASS_ACTION,
  WHITE,
  actionToAlgebraic,
  type Player,
} from "./engine/othello";
import { playMoveSound } from "./engine/sound";
import type { SearchTelemetry } from "./mcts/search";
import type {
  ModelManifestEntry,
  TrainingMetricRow,
  WorkerRequest,
  WorkerResponse,
} from "./types/ai";
import { EvalBar } from "./components/EvalBar";
import { EvalSparkline } from "./components/EvalSparkline";
import { OthelloBoard } from "./components/OthelloBoard";
import { EloDashboard } from "./components/EloDashboard";

type GameMode = "human-black" | "human-white" | "ai-vs-ai";
type ActiveTab = "play" | "elo";
type InspectorTab = "telemetry" | "moves";

interface HistoryEntry {
  state: OthelloState;
  lastMove: number | null;
  flipped: number[];
  mover: Player | null;
}

const SIM_PRESETS = [
  { label: "Fast", value: 32 },
  { label: "Balanced", value: 80 },
  { label: "Deep", value: 200 },
];

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("play");
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("telemetry");
  const [manifest, setManifest] = useState<ModelManifestEntry[]>([]);
  const [metrics, setMetrics] = useState<TrainingMetricRow[]>([]);

  const [blackModelId, setBlackModelId] = useState<string>("best");
  const [whiteModelId, setWhiteModelId] = useState<string>("best");
  const [engineReady, setEngineReady] = useState<boolean>(false);
  const [workerError, setWorkerError] = useState<string | null>(null);

  const [gameMode, setGameMode] = useState<GameMode>("human-black");
  const [aiPaused, setAiPaused] = useState<boolean>(false);
  const [simulations, setSimulations] = useState<number>(80);
  const [showHeatmap, setShowHeatmap] = useState<boolean>(true);
  const [openingVariety, setOpeningVariety] = useState<boolean>(true);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(true);

  const [history, setHistory] = useState<HistoryEntry[]>([
    { state: OthelloState.initial(), lastMove: null, flipped: [], mover: null },
  ]);
  const [evalHistory, setEvalHistory] = useState<number[]>([0]);
  const [telemetry, setTelemetry] = useState<SearchTelemetry | null>(null);
  const [telemetryPly, setTelemetryPly] = useState<number>(-1);
  const [blackEval, setBlackEval] = useState<number>(0);
  const [isThinking, setIsThinking] = useState<boolean>(false);

  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef<number>(0);
  const pendingModeRef = useRef<"play" | "analyze">("play");
  const revealTimerRef = useRef<number | null>(null);

  const ply = history.length - 1;
  const currentEntry = history[ply];
  const state = currentEntry.state;
  const isTerminal = state.isTerminal();
  const [blackScore, whiteScore] = state.score();
  const legalActions = state.legalActions();
  const mustPass =
    !isTerminal && legalActions.length === 1 && legalActions[0] === PASS_ACTION;

  const isAiTurn =
    !isTerminal &&
    (gameMode === "ai-vs-ai" ||
      (gameMode === "human-black" && state.currentPlayer === WHITE) ||
      (gameMode === "human-white" && state.currentPlayer === BLACK));

  const clearRevealTimer = useCallback(() => {
    if (revealTimerRef.current !== null) {
      window.clearTimeout(revealTimerRef.current);
      revealTimerRef.current = null;
    }
  }, []);

  const getModelById = useCallback(
    (id: string) =>
      manifest.find((m) => m.id === id) ?? manifest[manifest.length - 1] ?? null,
    [manifest]
  );

  const activeModel =
    gameMode === "ai-vs-ai"
      ? getModelById(state.currentPlayer === BLACK ? blackModelId : whiteModelId)
      : getModelById(whiteModelId);

  const commitMove = useCallback(
    (action: number, currentState: OthelloState, moveEval?: number) => {
      const flipped = currentState.getFlippedIndices(action);
      const nextState = currentState.applyAction(action);
      if (soundEnabled) playMoveSound(flipped.length);

      setHistory((prev) => [
        ...prev,
        {
          state: nextState,
          lastMove: action === PASS_ACTION ? null : action,
          flipped,
          mover: currentState.currentPlayer,
        },
      ]);
      if (moveEval !== undefined) {
        setEvalHistory((prev) => [...prev, moveEval]);
      } else {
        setEvalHistory((prev) => [...prev, prev[prev.length - 1] ?? 0]);
      }
    },
    [soundEnabled]
  );

  useEffect(() => {
    let cancelled = false;
    async function fetchMetadata() {
      try {
        const [mRes, metRes] = await Promise.all([
          fetch("models/manifest.json"),
          fetch("models/metrics.json"),
        ]);
        if (mRes.ok) {
          const data: ModelManifestEntry[] = await mRes.json();
          if (!cancelled && data.length > 0) {
            setManifest(data);
            const bestId = data.some((d) => d.id === "best")
              ? "best"
              : data[data.length - 1].id;
            setBlackModelId(bestId);
            setWhiteModelId(bestId);
          }
        }
        if (metRes.ok) {
          const metData: TrainingMetricRow[] = await metRes.json();
          if (!cancelled) setMetrics(metData);
        }
      } catch (err) {
        if (!cancelled) {
          setWorkerError(
            err instanceof Error ? err.message : "Failed to load models."
          );
        }
      }
    }
    void fetchMetadata();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const worker = new Worker(
      new URL("./workers/aiWorker.ts", import.meta.url),
      { type: "module" }
    );
    workerRef.current = worker;
    return () => {
      clearRevealTimer();
      worker.terminate();
      workerRef.current = null;
    };
  }, [clearRevealTimer]);

  useEffect(() => {
    const worker = workerRef.current;
    if (!worker) return;

    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      if (msg.requestId !== reqIdRef.current) return;

      if (msg.type === "error") {
        setIsThinking(false);
        setWorkerError(msg.message);
        return;
      }

      if (msg.type === "loaded") {
        setWorkerError(null);
        setEngineReady(true);
        return;
      }

      if (msg.type === "result") {
        setIsThinking(false);
        setTelemetry(msg.telemetry);
        setTelemetryPly(ply);
        const evalForBlack =
          state.currentPlayer === BLACK
            ? msg.telemetry.rootValue
            : -msg.telemetry.rootValue;
        setBlackEval(evalForBlack);

        if (pendingModeRef.current === "play") {
          const delayMs = showHeatmap ? 280 : 0;
          if (delayMs > 0) {
            clearRevealTimer();
            revealTimerRef.current = window.setTimeout(() => {
              revealTimerRef.current = null;
              commitMove(msg.telemetry.bestAction, state, evalForBlack);
            }, delayMs);
          } else {
            commitMove(msg.telemetry.bestAction, state, evalForBlack);
          }
        } else {
          setEvalHistory((prev) => {
            const copy = [...prev];
            copy[copy.length - 1] = evalForBlack;
            return copy;
          });
        }
      }
    };
  }, [clearRevealTimer, commitMove, ply, showHeatmap, state]);

  useEffect(() => {
    const worker = workerRef.current;
    if (!worker || !activeModel) return;

    const id = ++reqIdRef.current;
    const req: WorkerRequest = {
      type: "load",
      requestId: id,
      modelUrl: new URL(activeModel.file, window.location.href).href,
      wasmBaseUrl: new URL("ort/", window.location.href).href,
    };
    worker.postMessage(req);
  }, [activeModel]);

  const requestSearch = useCallback(
    (mode: "play" | "analyze", simOverride?: number) => {
      const worker = workerRef.current;
      if (!worker || !engineReady || !activeModel || state.isTerminal()) return;

      pendingModeRef.current = mode;
      const id = ++reqIdRef.current;
      setIsThinking(true);
      setWorkerError(null);

      const temperature =
        mode === "play" && openingVariety && ply < 4 ? 0.85 : 0.0;

      const req: WorkerRequest = {
        type: "search",
        requestId: id,
        modelUrl: new URL(activeModel.file, window.location.href).href,
        wasmBaseUrl: new URL("ort/", window.location.href).href,
        state: state.serialize(),
        numSimulations: simOverride ?? simulations,
        temperature,
      };
      worker.postMessage(req);
    },
    [activeModel, engineReady, openingVariety, ply, simulations, state]
  );

  // Auto-move on AI turns (guarded by telemetryPly !== ply so 280ms heatmap reveal doesn't re-fire)
  useEffect(() => {
    if (activeTab !== "play" || !engineReady || isTerminal || isThinking) return;
    if (!isAiTurn) return;
    if (gameMode === "ai-vs-ai" && aiPaused) return;
    if (telemetryPly === ply) return;

    const delay = gameMode === "ai-vs-ai" ? 240 : 120;
    const timer = window.setTimeout(() => requestSearch("play"), delay);
    return () => window.clearTimeout(timer);
  }, [
    activeTab,
    aiPaused,
    engineReady,
    gameMode,
    isAiTurn,
    isTerminal,
    isThinking,
    ply,
    requestSearch,
    telemetryPly,
  ]);

  // Auto-analyze human turn so heatmap & telemetry are always live
  useEffect(() => {
    if (activeTab !== "play" || !engineReady || isTerminal || isThinking) return;
    if (isAiTurn || !showHeatmap) return;
    if (telemetryPly === ply) return;

    const timer = window.setTimeout(
      () => requestSearch("analyze", Math.min(simulations, 64)),
      80
    );
    return () => window.clearTimeout(timer);
  }, [
    activeTab,
    engineReady,
    isAiTurn,
    isTerminal,
    isThinking,
    ply,
    requestSearch,
    showHeatmap,
    simulations,
    telemetryPly,
  ]);

  const handleHumanMove = (action: number) => {
    if (isThinking || isAiTurn || isTerminal) return;
    clearRevealTimer();
    commitMove(action, state);
  };

  const handleNewGame = () => {
    clearRevealTimer();
    reqIdRef.current++;
    setIsThinking(false);
    setTelemetry(null);
    setTelemetryPly(-1);
    setBlackEval(0);
    setEvalHistory([0]);
    setAiPaused(false);
    setHistory([
      { state: OthelloState.initial(), lastMove: null, flipped: [], mover: null },
    ]);
  };

  const handleUndo = () => {
    if (history.length <= 1) return;
    clearRevealTimer();
    reqIdRef.current++;
    setIsThinking(false);
    setTelemetryPly(-1);
    const stepsBack =
      gameMode !== "ai-vs-ai" && history.length >= 3 && !isAiTurn ? 2 : 1;
    const nextLen = Math.max(1, history.length - stepsBack);
    setHistory((prev) => prev.slice(0, nextLen));
    setEvalHistory((prev) => prev.slice(0, nextLen));
  };

  const candidates = useMemo(() => {
    if (!telemetry) return [];
    const total = telemetry.visitCounts.reduce((a, b) => a + b, 0);
    const list: {
      action: number;
      visits: number;
      share: number;
      prior: number;
      q: number;
    }[] = [];
    for (let a = 0; a < telemetry.visitCounts.length; a++) {
      if (telemetry.visitCounts[a] > 0) {
        list.push({
          action: a,
          visits: telemetry.visitCounts[a],
          share: total > 0 ? telemetry.visitCounts[a] / total : 0,
          prior: telemetry.priors[a],
          q: telemetry.qValues[a],
        });
      }
    }
    return list.sort((a, b) => b.visits - a.visits).slice(0, 6);
  }, [telemetry]);

  // Pair plies into 2-column tournament move rows
  const moveRows = useMemo(() => {
    const rows: { num: number; black: string; white: string }[] = [];
    for (let i = 1; i < history.length; i += 2) {
      const b = history[i];
      const w = history[i + 1];
      rows.push({
        num: Math.floor((i + 1) / 2),
        black: b.lastMove === null ? "pass" : actionToAlgebraic(b.lastMove),
        white: w
          ? w.lastMove === null
            ? "pass"
            : actionToAlgebraic(w.lastMove)
          : "",
      });
    }
    return rows;
  }, [history]);

  const blackLabel =
    gameMode === "human-black"
      ? "You"
      : getModelById(gameMode === "ai-vs-ai" ? blackModelId : whiteModelId)
          ?.label ?? "AlphaZero AI";

  const whiteLabel =
    gameMode === "human-white"
      ? "You"
      : getModelById(whiteModelId)?.label ?? "AlphaZero AI";

  const currentBoardTelemetry = telemetryPly === ply ? telemetry : null;
  const simsPerSec =
    telemetry && telemetry.elapsedMs > 0
      ? Math.round((telemetry.simulationsRun / telemetry.elapsedMs) * 1000)
      : 0;

  return (
    <div className="min-h-screen flex flex-col">
      {/* Slim Minimalist Studio Header */}
      <header className="h-14 border-b border-zinc-800/80 bg-[#09090b]/85 backdrop-blur-md sticky top-0 z-30">
        <div className="max-w-[1260px] h-full mx-auto px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 rounded-lg bg-emerald-500/15 border border-emerald-500/40 flex items-center justify-center">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" />
            </div>
            <div className="flex items-baseline gap-2.5">
              <h1 className="font-display text-base font-bold tracking-tight text-white">
                AlphaZero-Lite
              </h1>
              <span className="text-[11px] font-mono text-zinc-500 hidden sm:inline">
                8×8 Othello • SE-ResNet • ONNX Web
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Segmented Tab Switcher */}
            <div className="flex items-center bg-zinc-900 p-0.5 rounded-lg border border-zinc-800">
              <button
                type="button"
                onClick={() => setActiveTab("play")}
                className={`flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                  activeTab === "play"
                    ? "bg-zinc-800 text-white"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Swords className="w-3.5 h-3.5" /> Arena
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("elo")}
                className={`flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                  activeTab === "elo"
                    ? "bg-zinc-800 text-white"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <BarChart3 className="w-3.5 h-3.5" /> Elo & Training
              </button>
            </div>

            {/* Quick Sound & Heatmap Toggles */}
            <button
              type="button"
              onClick={() => setShowHeatmap((v) => !v)}
              title="Toggle MCTS Visit Heatmap"
              className={`p-1.5 rounded-lg border transition-colors cursor-pointer ${
                showHeatmap
                  ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-400"
                  : "bg-zinc-900 border-zinc-800 text-zinc-500 hover:text-zinc-300"
              }`}
            >
              <Flame className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => setSoundEnabled((s) => !s)}
              title="Toggle Sound Effects"
              className="p-1.5 rounded-lg bg-zinc-900 border border-zinc-800 text-zinc-400 hover:text-zinc-200 cursor-pointer"
            >
              {soundEnabled ? (
                <Volume2 className="w-4 h-4" />
              ) : (
                <VolumeX className="w-4 h-4" />
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="flex-1 max-w-[1260px] w-full mx-auto px-4 sm:px-6 py-5">
        {workerError && (
          <div className="mb-4 px-4 py-2.5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs font-mono">
            Engine Warning: {workerError}
          </div>
        )}

        {activeTab === "elo" ? (
          <EloDashboard metrics={metrics} />
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Left/Center Stage: Anchored Player Bars + EvalBar + Board */}
            <div className="lg:col-span-7 flex flex-col items-center">
              <div className="w-full max-w-[580px] space-y-2.5">
                {/* Top Player Bar (White) */}
                <div
                  className={`flex items-center justify-between px-3.5 py-2 rounded-xl border transition-colors ${
                    !isTerminal && state.currentPlayer === WHITE
                      ? "bg-[#15151a] border-emerald-500/50"
                      : "bg-[#111114] border-zinc-800/80"
                  }`}
                >
                  <div className="flex items-center gap-2.5">
                    <span className="w-5 h-5 rounded-full disc-white inline-block" />
                    <span className="text-sm font-medium text-zinc-100">
                      {whiteLabel}
                    </span>
                    <span className="text-[11px] font-mono text-zinc-500">
                      WHITE
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    {isTerminal && whiteScore >= blackScore ? (
                      <span className="px-2 py-0.5 rounded-md bg-amber-500/15 border border-amber-500/40 text-amber-300 text-xs font-semibold">
                        {whiteScore > blackScore ? "Winner" : "Draw"}
                      </span>
                    ) : (
                      !isTerminal &&
                      state.currentPlayer === WHITE && (
                        <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                      )
                    )}
                    <span className="font-display text-xl font-bold text-white w-8 text-right">
                      {whiteScore}
                    </span>
                  </div>
                </div>

                {/* EvalBar + Board */}
                <div className="flex items-stretch justify-center gap-2.5">
                  <EvalBar blackEval={blackEval} isThinking={isThinking} />
                  <OthelloBoard
                    state={state}
                    telemetry={currentBoardTelemetry}
                    showHeatmap={showHeatmap}
                    canInteract={!isThinking && !isAiTurn && !isTerminal}
                    lastMove={currentEntry.lastMove}
                    flippedIndices={new Set(currentEntry.flipped)}
                    onSquareClick={handleHumanMove}
                  />
                </div>

                {/* Bottom Player Bar (Black) */}
                <div
                  className={`flex items-center justify-between px-3.5 py-2 rounded-xl border transition-colors ${
                    !isTerminal && state.currentPlayer === BLACK
                      ? "bg-[#15151a] border-emerald-500/50"
                      : "bg-[#111114] border-zinc-800/80"
                  }`}
                >
                  <div className="flex items-center gap-2.5">
                    <span className="w-5 h-5 rounded-full disc-black inline-block" />
                    <span className="text-sm font-medium text-zinc-100">
                      {blackLabel}
                    </span>
                    <span className="text-[11px] font-mono text-zinc-500">
                      BLACK
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    {isTerminal && blackScore >= whiteScore ? (
                      <span className="px-2 py-0.5 rounded-md bg-amber-500/15 border border-amber-500/40 text-amber-300 text-xs font-semibold">
                        {blackScore > whiteScore ? "Winner" : "Draw"}
                      </span>
                    ) : (
                      !isTerminal &&
                      state.currentPlayer === BLACK && (
                        <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                      )
                    )}
                    <span className="font-display text-xl font-bold text-white w-8 text-right">
                      {blackScore}
                    </span>
                  </div>
                </div>

                {mustPass && !isAiTurn && (
                  <button
                    type="button"
                    onClick={() => handleHumanMove(PASS_ACTION)}
                    className="w-full py-2 rounded-xl bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-amber-200 text-xs font-semibold cursor-pointer"
                  >
                    No Legal Board Moves — Pass Turn
                  </button>
                )}
              </div>
            </div>

            {/* Right Unified Studio Inspector Dock */}
            <div className="lg:col-span-5 rounded-2xl bg-[#111114] border border-zinc-800/90 overflow-hidden shadow-xl shadow-black/50">
              {/* Section 1: Match Controls */}
              <div className="p-4 border-b border-zinc-800/80 space-y-3.5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center bg-zinc-950 p-0.5 rounded-lg border border-zinc-800">
                    {(
                      [
                        ["human-black", "Play Black"],
                        ["human-white", "Play White"],
                        ["ai-vs-ai", "AI vs AI"],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => {
                          clearRevealTimer();
                          setGameMode(mode);
                          setAiPaused(false);
                          setTelemetryPly(-1);
                        }}
                        className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                          gameMode === mode
                            ? "bg-zinc-800 text-white"
                            : "text-zinc-400 hover:text-zinc-200"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  <span className="inline-flex items-center gap-1.5 text-[11px] font-mono text-zinc-400">
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        engineReady ? "bg-emerald-400" : "bg-amber-400 animate-pulse"
                      }`}
                    />
                    {engineReady ? "ONNX Ready" : "Loading..."}
                  </span>
                </div>

                {/* Checkpoint Selectors */}
                {gameMode === "ai-vs-ai" ? (
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="block text-[10px] font-mono text-zinc-500 mb-1">
                        BLACK MODEL
                      </label>
                      <select
                        value={blackModelId}
                        onChange={(e) => setBlackModelId(e.target.value)}
                        className="w-full rounded-lg bg-zinc-950 border border-zinc-800 px-2.5 py-1.5 text-xs font-mono text-zinc-200 focus:outline-none focus:border-emerald-500"
                      >
                        {manifest.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label} ({m.elo.toFixed(0)})
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] font-mono text-zinc-500 mb-1">
                        WHITE MODEL
                      </label>
                      <select
                        value={whiteModelId}
                        onChange={(e) => setWhiteModelId(e.target.value)}
                        className="w-full rounded-lg bg-zinc-950 border border-zinc-800 px-2.5 py-1.5 text-xs font-mono text-zinc-200 focus:outline-none focus:border-emerald-500"
                      >
                        {manifest.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label} ({m.elo.toFixed(0)})
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                ) : (
                  <div>
                    <label className="block text-[10px] font-mono text-zinc-500 mb-1">
                      OPPONENT CHECKPOINT
                    </label>
                    <select
                      value={whiteModelId}
                      onChange={(e) => {
                        setWhiteModelId(e.target.value);
                        setTelemetryPly(-1);
                      }}
                      className="w-full rounded-lg bg-zinc-950 border border-zinc-800 px-3 py-1.5 text-xs font-mono text-zinc-200 focus:outline-none focus:border-emerald-500"
                    >
                      {manifest.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.label} — Elo {m.elo.toFixed(0)}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {/* Simulations Slider + Preset Pills */}
                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-[11px] text-zinc-400">
                      Search Depth{" "}
                      <strong className="font-mono text-zinc-200">
                        {simulations} sims
                      </strong>
                    </span>
                    <div className="flex items-center gap-1">
                      {SIM_PRESETS.map((p) => (
                        <button
                          key={p.label}
                          type="button"
                          onClick={() => setSimulations(p.value)}
                          className={`px-2 py-0.5 rounded text-[10px] font-mono cursor-pointer transition-colors ${
                            simulations === p.value
                              ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                              : "bg-zinc-900 text-zinc-400 border border-zinc-800 hover:text-zinc-200"
                          }`}
                        >
                          {p.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <input
                    type="range"
                    min={24}
                    max={400}
                    step={8}
                    value={simulations}
                    onChange={(e) => setSimulations(Number(e.target.value))}
                    className="w-full accent-emerald-500 cursor-pointer h-1.5"
                  />
                </div>

                {/* Unified Action Toolbar */}
                <div className="flex items-center gap-2 pt-0.5">
                  {gameMode === "ai-vs-ai" ? (
                    <button
                      type="button"
                      onClick={() => setAiPaused((p) => !p)}
                      className="flex-1 flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold bg-emerald-500 hover:bg-emerald-400 text-zinc-950 transition-colors cursor-pointer"
                    >
                      {aiPaused ? (
                        <>
                          <Play className="w-3.5 h-3.5" /> Resume
                        </>
                      ) : (
                        <>
                          <Pause className="w-3.5 h-3.5" /> Pause
                        </>
                      )}
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={isThinking || !engineReady || isTerminal}
                      onClick={() => requestSearch("analyze")}
                      className="flex-1 flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold bg-emerald-500 hover:bg-emerald-400 text-zinc-950 disabled:opacity-40 transition-colors cursor-pointer"
                    >
                      <Search className="w-3.5 h-3.5" /> Deep Analyze
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={() => setOpeningVariety((v) => !v)}
                    title="Toggle Opening Variety (temperature sampling on plies 1-4)"
                    className={`p-2 rounded-lg border transition-colors cursor-pointer ${
                      openingVariety
                        ? "bg-zinc-800 border-zinc-700 text-emerald-400"
                        : "bg-zinc-950 border-zinc-800 text-zinc-500"
                    }`}
                  >
                    <Shuffle className="w-4 h-4" />
                  </button>
                  <button
                    type="button"
                    disabled={history.length <= 1}
                    onClick={handleUndo}
                    title="Undo Move"
                    className="p-2 rounded-lg bg-zinc-950 border border-zinc-800 text-zinc-300 hover:bg-zinc-800 disabled:opacity-40 cursor-pointer"
                  >
                    <Undo2 className="w-4 h-4" />
                  </button>
                  <button
                    type="button"
                    onClick={handleNewGame}
                    title="New Game"
                    className="p-2 rounded-lg bg-zinc-950 border border-zinc-800 text-zinc-300 hover:bg-zinc-800 cursor-pointer"
                  >
                    <RotateCcw className="w-4 h-4" />
                  </button>
                </div>
              </div>

              {/* Section 2: Live Advantage Sparkline */}
              <EvalSparkline evalHistory={evalHistory} />

              {/* Section 3: Tabbed Telemetry & Scoresheet */}
              <div className="flex border-b border-zinc-800/80 text-xs font-medium">
                <button
                  type="button"
                  onClick={() => setInspectorTab("telemetry")}
                  className={`flex-1 flex items-center justify-center gap-1.5 py-2.5 border-b-2 transition-colors cursor-pointer ${
                    inspectorTab === "telemetry"
                      ? "border-emerald-400 text-white"
                      : "border-transparent text-zinc-500 hover:text-zinc-300"
                  }`}
                >
                  <Activity className="w-3.5 h-3.5" /> MCTS Telemetry
                </button>
                <button
                  type="button"
                  onClick={() => setInspectorTab("moves")}
                  className={`flex-1 flex items-center justify-center gap-1.5 py-2.5 border-b-2 transition-colors cursor-pointer ${
                    inspectorTab === "moves"
                      ? "border-emerald-400 text-white"
                      : "border-transparent text-zinc-500 hover:text-zinc-300"
                  }`}
                >
                  <ListOrdered className="w-3.5 h-3.5" /> Scoresheet ({ply})
                </button>
              </div>

              {inspectorTab === "telemetry" ? (
                <div className="p-4 space-y-4">
                  {/* Compact Metric Strip */}
                  <div className="grid grid-cols-3 gap-2 text-center">
                    <div className="rounded-lg bg-zinc-950/80 border border-zinc-800/80 py-2">
                      <div className="text-[10px] font-mono text-zinc-500">
                        SPEED
                      </div>
                      <div className="text-xs font-mono font-semibold text-zinc-200 mt-0.5">
                        {telemetry ? `${simsPerSec} s/s` : "—"}
                      </div>
                    </div>
                    <div className="rounded-lg bg-zinc-950/80 border border-zinc-800/80 py-2">
                      <div className="text-[10px] font-mono text-zinc-500">
                        LATENCY
                      </div>
                      <div className="text-xs font-mono font-semibold text-zinc-200 mt-0.5">
                        {telemetry ? `${Math.round(telemetry.elapsedMs)} ms` : "—"}
                      </div>
                    </div>
                    <div className="rounded-lg bg-zinc-950/80 border border-zinc-800/80 py-2">
                      <div className="text-[10px] font-mono text-zinc-500 flex items-center justify-center gap-1">
                        <Cpu className="w-3 h-3" /> ONNX
                      </div>
                      <div className="text-xs font-mono font-semibold text-zinc-200 mt-0.5">
                        {telemetry ? `${telemetry.nnCalls} calls` : "—"}
                      </div>
                    </div>
                  </div>

                  {/* Principal Variation */}
                  <div>
                    <div className="flex items-center gap-1.5 text-[11px] text-zinc-400 mb-1.5">
                      <GitBranch className="w-3.5 h-3.5 text-emerald-400" />
                      Principal Variation
                    </div>
                    <div className="flex flex-wrap gap-1.5 min-h-[26px]">
                      {telemetry && telemetry.principalVariation.length > 0 ? (
                        telemetry.principalVariation.map((act, idx) => (
                          <span
                            key={`${idx}-${act}`}
                            className={`px-2 py-0.5 rounded text-xs font-mono ${
                              idx === 0
                                ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/35 font-semibold"
                                : "bg-zinc-900 text-zinc-300 border border-zinc-800"
                            }`}
                          >
                            {idx + 1}. {actionToAlgebraic(act)}
                          </span>
                        ))
                      ) : (
                        <span className="text-xs font-mono text-zinc-500">
                          {isThinking ? "Searching tree..." : "Ready"}
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Candidate Moves Table */}
                  <div className="overflow-hidden rounded-xl border border-zinc-800/80">
                    <table className="w-full text-xs font-mono">
                      <thead className="bg-zinc-950/90 text-zinc-500">
                        <tr>
                          <th className="py-1.5 px-2.5 text-left">Move</th>
                          <th className="py-1.5 px-2.5 text-left">Visits</th>
                          <th className="py-1.5 px-2.5 text-right">Prior</th>
                          <th className="py-1.5 px-2.5 text-right">Q</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-zinc-800/60">
                        {candidates.length > 0 ? (
                          candidates.map((c, i) => {
                            const clickable =
                              !isThinking &&
                              !isAiTurn &&
                              !isTerminal &&
                              telemetryPly === ply;
                            return (
                              <tr
                                key={c.action}
                                onClick={() =>
                                  clickable && handleHumanMove(c.action)
                                }
                                className={`${
                                  clickable
                                    ? "cursor-pointer hover:bg-emerald-500/10"
                                    : ""
                                } ${i === 0 ? "bg-emerald-500/8" : ""}`}
                              >
                                <td className="py-1.5 px-2.5 font-semibold text-zinc-100 uppercase">
                                  {actionToAlgebraic(c.action)}
                                </td>
                                <td className="py-1.5 px-2.5">
                                  <div className="flex items-center gap-2">
                                    <div className="w-16 h-1.5 rounded-full bg-zinc-800 overflow-hidden">
                                      <div
                                        className={`h-full rounded-full ${
                                          i === 0
                                            ? "bg-emerald-400"
                                            : "bg-zinc-400"
                                        }`}
                                        style={{
                                          width: `${Math.round(c.share * 100)}%`,
                                        }}
                                      />
                                    </div>
                                    <span className="text-zinc-300">
                                      {Math.round(c.share * 100)}%
                                    </span>
                                  </div>
                                </td>
                                <td className="py-1.5 px-2.5 text-right text-zinc-400">
                                  {(c.prior * 100).toFixed(1)}%
                                </td>
                                <td
                                  className={`py-1.5 px-2.5 text-right font-semibold ${
                                    c.q >= 0
                                      ? "text-emerald-400"
                                      : "text-rose-400"
                                  }`}
                                >
                                  {c.q >= 0 ? "+" : ""}
                                  {c.q.toFixed(2)}
                                </td>
                              </tr>
                            );
                          })
                        ) : (
                          <tr>
                            <td
                              colSpan={4}
                              className="py-4 text-center text-zinc-500"
                            >
                              {isThinking
                                ? "Running MCTS simulations..."
                                : "No candidates"}
                            </td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : (
                /* 2-Column Tournament Scoresheet */
                <div className="max-h-[296px] overflow-y-auto">
                  {moveRows.length === 0 ? (
                    <div className="p-6 text-center text-xs font-mono text-zinc-500">
                      No moves played yet.
                    </div>
                  ) : (
                    <table className="w-full text-xs font-mono">
                      <thead className="bg-zinc-950/90 text-zinc-500 sticky top-0">
                        <tr>
                          <th className="py-2 px-4 text-left w-14">#</th>
                          <th className="py-2 px-4 text-left">Black</th>
                          <th className="py-2 px-4 text-left">White</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-zinc-800/50">
                        {moveRows.map((row) => (
                          <tr key={row.num} className="hover:bg-zinc-900/60">
                            <td className="py-1.5 px-4 text-zinc-500">
                              {row.num}.
                            </td>
                            <td className="py-1.5 px-4 text-zinc-200 uppercase">
                              {row.black}
                            </td>
                            <td className="py-1.5 px-4 text-zinc-300 uppercase">
                              {row.white || "—"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;