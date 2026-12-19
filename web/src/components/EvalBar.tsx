interface EvalBarProps {
  blackEval: number;
  isThinking: boolean;
}

export function EvalBar({ blackEval, isThinking }: EvalBarProps) {
  const clamped = Math.max(-1, Math.min(1, blackEval));
  const blackPct = 4 + ((clamped + 1) / 2) * 92;
  const formatted = `${clamped >= 0 ? "+" : ""}${clamped.toFixed(2)}`;
  const blackLeading = clamped >= 0;

  return (
    <div
      className="relative w-7 sm:w-8 self-stretch rounded-xl overflow-hidden border border-zinc-800 bg-zinc-200 select-none shrink-0"
      title={`Position evaluation (Black perspective): ${formatted}`}
    >
      {/* Black fill from bottom */}
      <div
        className="absolute bottom-0 left-0 right-0 bg-[#141417] transition-all duration-500 ease-out"
        style={{ height: `${blackPct}%` }}
      />

      {/* Midpoint tick */}
      <div className="absolute left-0 right-0 top-1/2 h-px bg-emerald-500/60 z-10" />

      {/* Evaluation value */}
      <span
        className={`absolute left-0 right-0 text-center text-[10px] font-mono font-semibold z-20 ${
          blackLeading ? "bottom-2 text-zinc-200" : "top-2 text-zinc-900"
        }`}
      >
        {formatted}
      </span>

      {isThinking && (
        <div className="absolute inset-0 bg-emerald-400/10 animate-pulse pointer-events-none" />
      )}
    </div>
  );
}