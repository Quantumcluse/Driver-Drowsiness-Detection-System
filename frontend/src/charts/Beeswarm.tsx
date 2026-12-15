import { scaleLinear } from "d3-scale";
import { useMemo } from "react";
import type { FeatureRow } from "../api";
import { tipProps, TipRow } from "../components/ui";
import { useWidth } from "../hooks";
import { C, featureLabel, sequential, signed } from "../theme";

/** Vertical offsets that spread overlapping dots, densest bins widest. */
function offsets(xs: number[], binWidth: number, limit: number) {
  const seen = new Map<number, number>();
  return xs.map((x) => {
    const bin = Math.round(x / binWidth);
    const n = seen.get(bin) ?? 0;
    seen.set(bin, n + 1);
    const step = Math.ceil(n / 2) * (n % 2 ? 1 : -1) * 2.1;
    return Math.max(-limit, Math.min(limit, step));
  });
}

export function Beeswarm({ rows }: { rows: FeatureRow[] }) {
  const [ref, width] = useWidth<HTMLDivElement>(640);
  const narrow = width < 480;
  const left = narrow ? 128 : 170;
  const rowHeight = 34;
  const height = rows.length * rowHeight + 38;
  const extent = Math.max(...rows.flatMap((r) => r.points!.map((p) => Math.abs(p[0]))));
  const x = useMemo(
    () => scaleLinear([-extent, extent], [left + 8, width - 12]),
    [extent, left, width],
  );
  const placed = useMemo(
    () =>
      rows.map((r) => {
        const xs = r.points!.map((p) => x(p[0]));
        const dy = offsets(xs, 3, rowHeight / 2 - 3);
        return xs.map((cx, i) => ({ cx, dy: dy[i], rank: r.points![i][1] }));
      }),
    [rows, x],
  );
  return (
    <div ref={ref} className="chart">
      <svg width={width} height={height} role="group" aria-label="Distribution of feature contributions">
        {x.ticks(narrow ? 3 : 5).map((t) => (
          <g key={t}>
            <line
              x1={x(t)}
              x2={x(t)}
              y1={0}
              y2={height - 34}
              stroke={t === 0 ? C.axis : C.line}
              strokeWidth={t === 0 ? 1.5 : 1}
            />
            <text className="tick" x={x(t)} y={height - 18} textAnchor="middle">
              {t === 0 ? "0" : signed(t, 1)}
            </text>
          </g>
        ))}
        <text className="axis-label" x={x(0)} y={height - 3} textAnchor="middle">
          {narrow ? "← alert · drowsy →" : "← towards alert · log-odds · towards drowsy →"}
        </text>
        {rows.map((r, i) => (
          <g
            key={r.feature}
            className="mark"
            tabIndex={0}
            aria-label={`${featureLabel(r.feature)}: mean absolute contribution ${r.importance.toFixed(3)}`}
            {...tipProps(
              <>
                <div className="tip-head">{featureLabel(r.feature)}</div>
                <TipRow value={r.importance.toFixed(3)} label="mean absolute contribution" />
                <TipRow
                  value={r.direction! > 0 ? "Higher → drowsy" : "Higher → alert"}
                  label={`rank correlation ${signed(r.direction!)}`}
                />
              </>,
            )}
          >
            <rect x={0} y={i * rowHeight} width={width} height={rowHeight} fill="transparent" />
            <text className="row-label" x={left - 8} y={(i + 0.5) * rowHeight} dy="0.34em" textAnchor="end">
              {featureLabel(r.feature)}
            </text>
            {placed[i].map((p, k) => (
              <circle
                key={k}
                cx={p.cx}
                cy={(i + 0.5) * rowHeight + p.dy}
                r={1.9}
                fill={sequential(0.3 + p.rank * 0.7)}
              />
            ))}
          </g>
        ))}
      </svg>
    </div>
  );
}
