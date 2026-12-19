interface EvalSparklineProps {
  evalHistory: number[];
}

export function EvalSparkline({ evalHistory }: EvalSparklineProps) {
  const W = 360;
  const H = 68;
  const midY = H / 2;

  const points =
    evalHistory.length <= 1
      ? [
          { x: 0, y: midY },
          { x: W, y: midY },
        ]
      : evalHistory.map((v, i) => ({
          x: (i / (evalHistory.length - 1)) * W,
          y: midY - Math.max(-1, Math.min(1, v)) * (H / 2 - 6),
        }));

  const linePath = points
    .map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
    .join(" ");

  const areaPath = `${linePath} L ${W} ${midY} L 0 ${midY} Z`;
  const latest = evalHistory[evalHistory.length - 1] ?? 0;

  return (
    <div className="px-4 py-3 border-b border-zinc-800/80">
      <div className="flex items-center justify-between mb-1.5">
        <span className="text-[11px] font-medium text-zinc-400">
          Advantage Trajectory
        </span>
        <span className="text-[11px] font-mono text-zinc-300">
          {latest >= 0 ? "Black" : "White"}{" "}
          <strong className={latest >= 0 ? "text-emerald-400" : "text-zinc-100"}>
            {latest >= 0 ? "+" : ""}
            {latest.toFixed(2)}
          </strong>
        </span>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-[58px] rounded-lg bg-zinc-950/80 border border-zinc-800/70"
        preserveAspectRatio="none"
      >
        <defs>
          <linearGradient id="evalAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#10b981" stopOpacity="0.35" />
            <stop offset="50%" stopColor="#10b981" stopOpacity="0.04" />
            <stop offset="100%" stopColor="#e4e4e7" stopOpacity="0.22" />
          </linearGradient>
        </defs>
        <line
          x1={0}
          x2={W}
          y1={midY}
          y2={midY}
          stroke="#27272a"
          strokeDasharray="3 3"
          strokeWidth="1"
        />
        <path d={areaPath} fill="url(#evalAreaGrad)" />
        <path
          d={linePath}
          fill="none"
          stroke="#10b981"
          strokeWidth="1.8"
          strokeLinejoin="round"
        />
      </svg>
    </div>
  );
}