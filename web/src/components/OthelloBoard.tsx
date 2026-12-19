import { useState } from "react";
import {
  BLACK,
  BOARD_SIZE,
  actionToAlgebraic,
  type OthelloState,
} from "../engine/othello";
import type { SearchTelemetry } from "../mcts/search";

interface OthelloBoardProps {
  state: OthelloState;
  telemetry: SearchTelemetry | null;
  showHeatmap: boolean;
  canInteract: boolean;
  lastMove: number | null;
  flippedIndices: Set<number>;
  onSquareClick: (action: number) => void;
}

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const RANKS = ["1", "2", "3", "4", "5", "6", "7", "8"];

export function OthelloBoard({
  state,
  telemetry,
  showHeatmap,
  canInteract,
  lastMove,
  flippedIndices,
  onSquareClick,
}: OthelloBoardProps) {
  const [hoveredSquare, setHoveredSquare] = useState<number | null>(null);

  const flatBoard = state.toFlatBoard();
  const legalMask = state.legalMovesMask();

  let maxVisits = 0;
  let totalVisits = 0;
  if (telemetry) {
    for (let i = 0; i < 64; i++) {
      const v = telemetry.visitCounts[i];
      totalVisits += v;
      if (v > maxVisits) maxVisits = v;
    }
  }

  const inspectedHasStats =
    hoveredSquare !== null &&
    telemetry !== null &&
    ((legalMask >> BigInt(hoveredSquare)) & 1n) !== 0n &&
    telemetry.visitCounts[hoveredSquare] > 0;

  return (
    <div className="flex flex-col">
      <div className="p-2.5 sm:p-3 rounded-2xl bg-[#111114] border border-zinc-800/90 shadow-2xl shadow-black/70">
        {/* Top File Coordinates */}
        <div className="grid grid-cols-8 pl-5 pr-0.5 mb-1">
          {FILES.map((f) => (
            <div
              key={f}
              className="text-center text-[10px] font-mono uppercase tracking-widest text-zinc-500 select-none"
            >
              {f}
            </div>
          ))}
        </div>

        <div className="flex">
          {/* Left Rank Coordinates */}
          <div className="grid grid-rows-8 pr-1.5 py-0.5">
            {RANKS.map((r) => (
              <div
                key={r}
                className="flex items-center justify-center text-[10px] font-mono text-zinc-500 select-none"
              >
                {r}
              </div>
            ))}
          </div>

          {/* 8x8 Grid */}
          <div className="relative">
            <div className="board-surface grid grid-cols-8 grid-rows-8 gap-px p-[2px] rounded-xl border border-emerald-950 w-[308px] h-[308px] sm:w-[440px] sm:h-[440px] lg:w-[492px] lg:h-[492px]">
              {Array.from({ length: BOARD_SIZE * BOARD_SIZE }, (_, idx) => {
                const cell = flatBoard[idx];
                const isLegal = ((legalMask >> BigInt(idx)) & 1n) !== 0n;
                const isLast = lastMove === idx;
                const isFlipped = flippedIndices.has(idx);

                const visits = telemetry ? telemetry.visitCounts[idx] : 0;
                const visitShare = totalVisits > 0 ? visits / totalVisits : 0;
                const heat =
                  showHeatmap && isLegal && maxVisits > 0
                    ? visits / maxVisits
                    : 0;
                const isBest =
                  showHeatmap &&
                  isLegal &&
                  telemetry !== null &&
                  telemetry.bestAction === idx &&
                  visits > 0;

                return (
                  <button
                    key={idx}
                    type="button"
                    disabled={!canInteract || !isLegal}
                    onClick={() => isLegal && canInteract && onSquareClick(idx)}
                    onMouseEnter={() => setHoveredSquare(idx)}
                    onMouseLeave={() => setHoveredSquare(null)}
                    className={`relative flex items-center justify-center rounded-[3px] transition-all duration-150 focus:outline-none ${
                      isLegal && canInteract
                        ? "cursor-pointer hover:bg-emerald-400/15"
                        : "cursor-default"
                    } ${
                      isLast
                        ? "ring-2 ring-amber-400/90 ring-inset bg-amber-400/10"
                        : "bg-black/15"
                    }`}
                    aria-label={`Square ${actionToAlgebraic(idx)}`}
                  >
                    {/* Heatmap Overlay */}
                    {heat > 0 && (
                      <div
                        className="absolute inset-[1px] rounded-[3px] pointer-events-none transition-opacity duration-200"
                        style={{
                          background: isBest
                            ? `rgba(16, 185, 129, ${0.28 + heat * 0.34})`
                            : `rgba(52, 211, 153, ${0.08 + heat * 0.28})`,
                          boxShadow: isBest
                            ? "inset 0 0 0 1.5px rgba(110, 231, 183, 0.9)"
                            : `inset 0 0 0 1px rgba(16, 185, 129, ${0.2 + heat * 0.35})`,
                        }}
                      />
                    )}

                    {/* Disc */}
                    {cell !== 0 && (
                      <div
                        className={`w-[80%] h-[80%] rounded-full relative z-10 ${
                          cell === BLACK ? "disc-black" : "disc-white"
                        } ${
                          isFlipped
                            ? "animate-disc-flip"
                            : isLast
                              ? "animate-disc-drop"
                              : ""
                        }`}
                      >
                        {isLast && (
                          <span className="absolute inset-0 m-auto w-2 h-2 rounded-full bg-amber-400 shadow-[0_0_6px_rgba(251,191,36,0.9)]" />
                        )}
                      </div>
                    )}

                    {/* Legal Move Indicator / Visit % */}
                    {cell === 0 && isLegal && (
                      <div className="relative z-10 flex flex-col items-center pointer-events-none">
                        {showHeatmap && visits > 0 ? (
                          <span
                            className={`text-[10px] sm:text-[11px] font-mono font-bold px-1.5 py-0.5 rounded ${
                              isBest
                                ? "bg-emerald-950/90 text-emerald-200 ring-1 ring-emerald-400/70"
                                : "bg-zinc-950/75 text-zinc-200"
                            }`}
                          >
                            {Math.round(visitShare * 100)}%
                          </span>
                        ) : (
                          <span
                            className={`w-3 h-3 rounded-full ${
                              state.currentPlayer === BLACK
                                ? "bg-zinc-950/60 ring-1.5 ring-emerald-300/60"
                                : "bg-white/75 ring-1.5 ring-emerald-200/70"
                            }`}
                          />
                        )}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>

            {/* Subtle Star Points */}
            {[
              "left-[25%] top-[25%]",
              "left-[75%] top-[25%]",
              "left-[25%] top-[75%]",
              "left-[75%] top-[75%]",
            ].map((pos) => (
              <span
                key={pos}
                className={`pointer-events-none absolute ${pos} -translate-x-1/2 -translate-y-1/2 w-1.5 h-1.5 rounded-full bg-emerald-950/90`}
              />
            ))}
          </div>
        </div>

        {/* Inline Hover Telemetry Footer */}
        <div className="mt-2.5 pt-2 border-t border-zinc-800/80 flex items-center justify-between gap-2 text-[11px] font-mono h-6">
          {inspectedHasStats && hoveredSquare !== null && telemetry ? (
            <div className="flex items-center gap-3 text-zinc-200">
              <span className="font-bold text-emerald-400 uppercase">
                {actionToAlgebraic(hoveredSquare)}
              </span>
              <span>
                N={telemetry.visitCounts[hoveredSquare]} (
                {totalVisits > 0
                  ? Math.round(
                      (telemetry.visitCounts[hoveredSquare] / totalVisits) * 100
                    )
                  : 0}
                %)
              </span>
              <span>
                P={(telemetry.priors[hoveredSquare] * 100).toFixed(1)}%
              </span>
              <span
                className={
                  telemetry.qValues[hoveredSquare] >= 0
                    ? "text-emerald-400"
                    : "text-rose-400"
                }
              >
                Q={telemetry.qValues[hoveredSquare] >= 0 ? "+" : ""}
                {telemetry.qValues[hoveredSquare].toFixed(2)}
              </span>
            </div>
          ) : (
            <span className="text-zinc-500">
              Hover highlighted squares for MCTS visits, neural prior & Q-value
            </span>
          )}

          {showHeatmap && (
            <div className="hidden sm:flex items-center gap-1.5 text-[10px] text-zinc-500">
              <span>Low</span>
              <span className="w-12 h-1.5 rounded-full bg-gradient-to-r from-emerald-500/20 to-emerald-400" />
              <span className="text-emerald-400">Best</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}