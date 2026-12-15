import { bisectCenter } from "d3-array";
import { scaleLinear } from "d3-scale";
import { line } from "d3-shape";
import { useState, type MouseEvent } from "react";
import { hideTip, showTip, TipRow } from "../components/ui";
import { useWidth } from "../hooks";
import { C } from "../theme";

export interface Series {
  id: string;
  label: string;
  color: string;
  x: number[];
  y: number[];
  markers?: boolean;
}

interface Props {
  label: string;
  series: Series[];
  xDomain: [number, number];
  yDomain: [number, number];
  xLabel: string;
  yLabel: string;
  height?: number;
  square?: boolean;
  diagonal?: string;
  xTicks?: number[];
  /** Shaded x-ranges, such as EEG bands. */
  regions?: { label: string; range: [number, number]; active?: boolean }[];
  formatX: (v: number) => string;
  formatY: (v: number) => string;
  tickX?: (v: number) => string;
  tickY?: (v: number) => string;
}

const M = { top: 12, right: 22, bottom: 40, left: 58 };

export function LineChart(props: Props) {
  const [ref, width] = useWidth<HTMLDivElement>(420);
  const [at, setAt] = useState<number | null>(null);
  const height = props.square ? Math.min(width, 380) : (props.height ?? 240);
  const x = scaleLinear(props.xDomain, [M.left, width - M.right]);
  const y = scaleLinear(props.yDomain, [height - M.bottom, M.top]);
  const xTicks = props.xTicks ?? x.ticks(Math.max(3, Math.floor(width / 90)));
  const yTicks = y.ticks(5);
  const tickX = props.tickX ?? props.formatX;
  const tickY = props.tickY ?? props.formatY;

  const onMove = (e: MouseEvent<SVGRectElement>) => {
    const box = e.currentTarget.ownerSVGElement!.getBoundingClientRect();
    const value = Math.min(
      props.xDomain[1],
      Math.max(props.xDomain[0], x.invert(e.clientX - box.left)),
    );
    const first = props.series[0];
    const snapped = first ? first.x[bisectCenter(first.x, value)] : value;
    setAt(snapped);
    showTip(
      e,
      <>
        <div className="tip-head">
          {props.xLabel} {props.formatX(snapped)}
        </div>
        {props.series.map((s) => (
          <TipRow
            key={s.id}
            color={s.color}
            value={props.formatY(s.y[bisectCenter(s.x, snapped)])}
            label={s.label}
          />
        ))}
      </>,
    );
  };

  return (
    <div ref={ref} className="chart">
      <svg width={width} height={height} role="img" aria-label={props.label}>
        {props.regions?.map((r) => (
          <g key={r.label}>
            <rect
              x={x(r.range[0])}
              width={Math.max(0, x(r.range[1]) - x(r.range[0]) - 1)}
              y={M.top}
              height={height - M.top - M.bottom}
              fill={r.active ? C.accent : C.ink}
              opacity={r.active ? 0.12 : 0.025}
            />
            {x(r.range[1]) - x(r.range[0]) > 13 && (
              <text className="tick" x={(x(r.range[0]) + x(r.range[1])) / 2} y={M.top + 12} textAnchor="middle">
                {r.label}
              </text>
            )}
          </g>
        ))}
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={M.left} x2={width - M.right} y1={y(t)} y2={y(t)} stroke={C.line} />
            <text className="tick" x={M.left - 8} y={y(t)} dy="0.32em" textAnchor="end">
              {tickY(t)}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} className="tick" x={x(t)} y={height - M.bottom + 16} textAnchor="middle">
            {tickX(t)}
          </text>
        ))}
        <text className="axis-label" x={(M.left + width - M.right) / 2} y={height - 5} textAnchor="middle">
          {props.xLabel}
        </text>
        <text
          className="axis-label"
          transform={`translate(11,${(M.top + height - M.bottom) / 2}) rotate(-90)`}
          textAnchor="middle"
        >
          {props.yLabel}
        </text>
        {props.diagonal && (
          <>
            <line
              x1={x(0)}
              y1={y(0)}
              x2={x(1)}
              y2={y(1)}
              stroke={C.ink3}
              strokeWidth={1.5}
              strokeDasharray="6 4"
            />
            <text className="tick" x={x(0.97)} y={y(0.06)} textAnchor="end">
              {props.diagonal}
            </text>
          </>
        )}
        {at !== null && (
          <line x1={x(at)} x2={x(at)} y1={M.top} y2={height - M.bottom} stroke={C.ink3} />
        )}
        {props.series.map((s) => (
          <g key={s.id}>
            <path
              d={line<number>((_, i) => x(s.x[i]), (d) => y(d))(s.y) ?? ""}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
            {s.markers &&
              s.x.map((v, i) => (
                <circle key={i} cx={x(v)} cy={y(s.y[i])} r={4} fill={s.color} stroke={C.surface} strokeWidth={2} />
              ))}
          </g>
        ))}
        <rect
          x={M.left}
          y={M.top}
          width={Math.max(0, width - M.left - M.right)}
          height={height - M.top - M.bottom}
          fill="transparent"
          onMouseMove={onMove}
          onMouseLeave={() => {
            setAt(null);
            hideTip();
          }}
        />
      </svg>
    </div>
  );
}
