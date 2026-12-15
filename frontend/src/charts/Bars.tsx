import { scaleLinear } from "d3-scale";
import { tipProps, TipRow } from "../components/ui";
import { useWidth } from "../hooks";
import { C } from "../theme";

/** Rounded at the data end, square at the baseline. */
function bar(x0: number, x1: number, y: number, h: number) {
  const r = Math.min(4, Math.abs(x1 - x0), h / 2);
  const s = x1 >= x0 ? 1 : -1;
  return `M${x0},${y} H${x1 - s * r} Q${x1},${y} ${x1},${y + r} V${y + h - r} Q${x1},${y + h} ${x1 - s * r},${y + h} H${x0} Z`;
}

export interface BarRow {
  id: string;
  label: string;
  value: number;
  /** Half-width of the whisker. */
  spread?: number;
  color?: string;
  detail?: string;
}

export function Bars(props: {
  label: string;
  rows: BarRow[];
  format: (v: number) => string;
  labelWidth?: number;
  spreadName?: string;
  rowHeight?: number;
}) {
  const [ref, width] = useWidth<HTMLDivElement>(420);
  const { rows, rowHeight = 30, labelWidth = 110 } = props;
  const right = 62;
  const low = Math.min(0, ...rows.map((r) => r.value - (r.spread ?? 0)));
  const high = Math.max(1e-9, ...rows.map((r) => r.value + (r.spread ?? 0)));
  const x = scaleLinear([low, high], [labelWidth + (low < 0 ? 4 : 0), width - right]);
  const height = rows.length * rowHeight + 4;
  return (
    <div ref={ref} className="chart">
      <svg width={width} height={height} role="group" aria-label={props.label}>
        {rows.map((r, i) => {
          const mid = i * rowHeight + rowHeight / 2;
          const h = Math.min(16, rowHeight - 8);
          const end = Math.max(x(r.value), x(r.value + (r.spread ?? 0)), x(0));
          return (
            <g
              key={r.id}
              className="mark"
              tabIndex={0}
              aria-label={`${r.label}: ${props.format(r.value)}`}
              {...tipProps(
                <>
                  <TipRow value={props.format(r.value)} label={r.detail ?? r.label} />
                  {r.spread !== undefined && (
                    <TipRow value={`± ${props.format(r.spread).replace(/^[+−]/, "")}`} label={props.spreadName ?? "SD"} />
                  )}
                </>,
              )}
            >
              <rect x={0} y={i * rowHeight} width={width} height={rowHeight} fill="transparent" />
              <text className="row-label" x={labelWidth - 10} y={mid} dy="0.34em" textAnchor="end">
                {r.label}
              </text>
              <path d={bar(x(0), x(r.value), mid - h / 2, h)} fill={r.color ?? C.accent} />
              {r.spread !== undefined && (
                <line
                  x1={x(r.value - r.spread)}
                  x2={x(r.value + r.spread)}
                  y1={mid}
                  y2={mid}
                  stroke={C.ink}
                  strokeWidth={1.5}
                  opacity={0.65}
                />
              )}
              <text className="value" x={end + 8} y={mid} dy="0.34em">
                {props.format(r.value)}
              </text>
            </g>
          );
        })}
        <line x1={x(0)} x2={x(0)} y1={0} y2={height} stroke={C.axis} />
      </svg>
    </div>
  );
}
