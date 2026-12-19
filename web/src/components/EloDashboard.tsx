import { useState } from "react";
import { CheckCircle2, XCircle } from "lucide-react";
import type { TrainingMetricRow } from "../types/ai";

interface EloDashboardProps {
  metrics: TrainingMetricRow[];
}

export function EloDashboard({ metrics }: EloDashboardProps) {
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);

  if (metrics.length === 0) {
    return (
      <div className="rounded-2xl bg-[#111114] border border-zinc-800 p-8 text-center text-zinc-500 text-sm">
        No training metrics loaded.
      </div>
    );
  }

  const latest = metrics[metrics.length - 1];
  const peakElo = Math.max(...metrics.map((m) => m.elo));
  const minElo = Math.min(960, ...metrics.map((m) => m.elo));
  const maxElo = Math.max(1360, peakElo + 30);
  const promotedCount = metrics.filter(
    (m) => m.promoted && m.generation > 0
  ).length;
  const activeRow = selectedIdx !== null ? metrics[selectedIdx] : latest;

  // Compact chart dimensions for side-by-side bento cards
  const W = 480;
  const H = 200;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xPos = (i: number) =>
    metrics.length <= 1
      ? padL + plotW / 2
      : padL + (i / (metrics.length - 1)) * plotW;

  const yElo = (elo: number) =>
    padT + plotH - ((elo - minElo) / (maxElo - minElo)) * plotH;

  const yPct = (score: number) => padT + plotH - score * plotH;

  const eloLine = metrics
    .map((m, i) => `${i === 0 ? "M" : "L"} ${xPos(i)} ${yElo(m.elo)}`)
    .join(" ");
  const eloArea = `${eloLine} L ${xPos(metrics.length - 1)} ${padT + plotH} L ${xPos(0)} ${padT + plotH} Z`;

  const randLine = metrics
    .map((m, i) => `${i === 0 ? "M" : "L"} ${xPos(i)} ${yPct(m.vs_random_score)}`)
    .join(" ");
  const greedyLine = metrics
    .map((m, i) => `${i === 0 ? "M" : "L"} ${xPos(i)} ${yPct(m.vs_greedy_score)}`)
    .join(" ");

  return (
    <div className="space-y-5">
      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        {[
          {
            label: "Champion Elo",
            value: peakElo.toFixed(1),
            sub: `+${(peakElo - 1000).toFixed(1)} vs Gen 0`,
            accent: "text-emerald-400",
          },
          {
            label: "vs. Random Bot",
            value: `${Math.round(latest.vs_random_score * 100)}%`,
            sub: `Up from ${Math.round(metrics[0].vs_random_score * 100)}% baseline`,
            accent: "text-zinc-100",
          },
          {
            label: "Arena Gating",
            value: `${promotedCount} / ${metrics.length - 1}`,
            sub: "Promoted at ≥55% score",
            accent: "text-zinc-100",
          },
          {
            label: "Training Corpus",
            value: latest.buffer_size.toLocaleString(),
            sub: `${latest.total_self_play_games} games (8× D4 sym)`,
            accent: "text-zinc-100",
          },
        ].map((kpi) => (
          <div
            key={kpi.label}
            className="rounded-xl bg-[#111114] border border-zinc-800/90 p-4"
          >
            <div className="text-[11px] font-medium text-zinc-400">
              {kpi.label}
            </div>
            <div
              className={`text-2xl font-display font-bold mt-1 ${kpi.accent}`}
            >
              {kpi.value}
            </div>
            <div className="text-[11px] font-mono text-zinc-500 mt-0.5">
              {kpi.sub}
            </div>
          </div>
        ))}
      </div>

      {/* Side-by-Side Bento Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Elo Curve */}
        <div className="rounded-2xl bg-[#111114] border border-zinc-800/90 p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-zinc-200">
              Self-Play Elo Progression
            </h3>
            <div className="flex items-center gap-3 text-[11px] font-mono text-zinc-400">
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-full bg-emerald-400" />
                Promoted
              </span>
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-full bg-zinc-500" />
                Rejected
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
            <defs>
              <linearGradient id="eloFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#10b981" stopOpacity="0.28" />
                <stop offset="100%" stopColor="#10b981" stopOpacity="0" />
              </linearGradient>
            </defs>

            {[1000, 1100, 1200, 1300].map((v) => {
              if (v < minElo || v > maxElo) return null;
              const y = yElo(v);
              return (
                <g key={v}>
                  <line
                    x1={padL}
                    x2={W - padR}
                    y1={y}
                    y2={y}
                    stroke="#27272a"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={padL - 8}
                    y={y + 3}
                    textAnchor="end"
                    className="fill-zinc-500 text-[10px] font-mono"
                  >
                    {v}
                  </text>
                </g>
              );
            })}

            <path d={eloArea} fill="url(#eloFill)" />
            <path
              d={eloLine}
              fill="none"
              stroke="#10b981"
              strokeWidth="2.4"
              strokeLinejoin="round"
            />

            {metrics.map((m, i) => (
              <g
                key={m.generation}
                className="cursor-pointer"
                onMouseEnter={() => setSelectedIdx(i)}
              >
                <circle
                  cx={xPos(i)}
                  cy={yElo(m.elo)}
                  r={activeRow.generation === m.generation ? 6 : 4}
                  className={
                    m.promoted
                      ? "fill-emerald-400 stroke-[#111114]"
                      : "fill-zinc-500 stroke-[#111114]"
                  }
                  strokeWidth="2"
                />
                <text
                  x={xPos(i)}
                  y={H - 8}
                  textAnchor="middle"
                  className="fill-zinc-500 text-[10px] font-mono"
                >
                  G{m.generation}
                </text>
              </g>
            ))}
          </svg>
        </div>

        {/* Benchmark Score Rates */}
        <div className="rounded-2xl bg-[#111114] border border-zinc-800/90 p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-zinc-200">
              Benchmark Score Rate (%)
            </h3>
            <div className="flex items-center gap-3 text-[11px] font-mono text-zinc-400">
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-full bg-emerald-400" />
                vs Random
              </span>
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-full bg-amber-400" />
                vs Greedy
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
            {[0, 0.25, 0.5, 0.75, 1.0].map((pct) => {
              const y = yPct(pct);
              return (
                <g key={pct}>
                  <line
                    x1={padL}
                    x2={W - padR}
                    y1={y}
                    y2={y}
                    stroke="#27272a"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={padL - 8}
                    y={y + 3}
                    textAnchor="end"
                    className="fill-zinc-500 text-[10px] font-mono"
                  >
                    {Math.round(pct * 100)}%
                  </text>
                </g>
              );
            })}

            <path
              d={randLine}
              fill="none"
              stroke="#10b981"
              strokeWidth="2.2"
              strokeLinejoin="round"
            />
            <path
              d={greedyLine}
              fill="none"
              stroke="#f59e0b"
              strokeWidth="2.2"
              strokeLinejoin="round"
            />

            {metrics.map((m, i) => (
              <g
                key={m.generation}
                className="cursor-pointer"
                onMouseEnter={() => setSelectedIdx(i)}
              >
                <circle
                  cx={xPos(i)}
                  cy={yPct(m.vs_random_score)}
                  r="4"
                  className="fill-emerald-400 stroke-[#111114]"
                  strokeWidth="1.5"
                />
                <circle
                  cx={xPos(i)}
                  cy={yPct(m.vs_greedy_score)}
                  r="4"
                  className="fill-amber-400 stroke-[#111114]"
                  strokeWidth="1.5"
                />
                <text
                  x={xPos(i)}
                  y={H - 8}
                  textAnchor="middle"
                  className="fill-zinc-500 text-[10px] font-mono"
                >
                  G{m.generation}
                </text>
              </g>
            ))}
          </svg>
        </div>
      </div>

      {/* Audit Log */}
      <div className="rounded-2xl bg-[#111114] border border-zinc-800/90 overflow-hidden">
        <div className="px-4 py-3 border-b border-zinc-800/80 flex items-center justify-between">
          <h3 className="text-xs font-semibold text-zinc-200">
            Generation Audit Log
          </h3>
          <span className="text-[11px] font-mono text-zinc-500">
            Gen {activeRow.generation} • Elo {activeRow.elo.toFixed(1)}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs font-mono">
            <thead className="bg-zinc-950/70 text-zinc-500">
              <tr>
                <th className="py-2 px-4 text-left">Gen</th>
                <th className="py-2 px-4 text-left">Status</th>
                <th className="py-2 px-4 text-right">Arena</th>
                <th className="py-2 px-4 text-right">Elo</th>
                <th className="py-2 px-4 text-right">vs Random</th>
                <th className="py-2 px-4 text-right">vs Greedy</th>
                <th className="py-2 px-4 text-right">Loss (P / V)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/60">
              {metrics.map((row, idx) => (
                <tr
                  key={row.generation}
                  onMouseEnter={() => setSelectedIdx(idx)}
                  className={
                    activeRow.generation === row.generation
                      ? "bg-emerald-500/8"
                      : "hover:bg-zinc-900/50"
                  }
                >
                  <td className="py-2 px-4 font-semibold text-zinc-200">
                    Gen {String(row.generation).padStart(2, "0")}
                  </td>
                  <td className="py-2 px-4">
                    {row.generation === 0 ? (
                      <span className="text-zinc-500">Baseline</span>
                    ) : row.promoted ? (
                      <span className="inline-flex items-center gap-1 text-emerald-400">
                        <CheckCircle2 className="w-3.5 h-3.5" /> Promoted
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-zinc-500">
                        <XCircle className="w-3.5 h-3.5" /> Rejected
                      </span>
                    )}
                  </td>
                  <td className="py-2 px-4 text-right text-zinc-300">
                    {row.arena_record ?? "—"}
                  </td>
                  <td className="py-2 px-4 text-right font-semibold text-zinc-100">
                    {row.elo.toFixed(1)}
                  </td>
                  <td className="py-2 px-4 text-right text-emerald-400">
                    {Math.round(row.vs_random_score * 100)}%
                  </td>
                  <td className="py-2 px-4 text-right text-amber-400">
                    {Math.round(row.vs_greedy_score * 100)}%
                  </td>
                  <td className="py-2 px-4 text-right text-zinc-500">
                    {row.total_loss !== null
                      ? `${row.total_loss.toFixed(3)} (${row.policy_loss?.toFixed(2)}/${row.value_loss?.toFixed(2)})`
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}