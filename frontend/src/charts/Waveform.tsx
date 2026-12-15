import { line } from "d3-shape";
import { useState, type MouseEvent, type PointerEvent } from "react";
import { hideTip, showTip, TipRow } from "../components/ui";
import { useWidth } from "../hooks";
import { C } from "../theme";

interface Props {
  channels: string[];
  /** One trace per channel, microvolts. */
  traces: number[][];
  overlay?: number[][];
  sfreq: number;
  color: string;
  /** Visible range in seconds. */
  range: [number, number];
  onRange: (range: [number, number]) => void;
  /** Microvolts represented by one row. */
  gain: number;
  rowHeight: number;
}

const LEFT = 42;
const BOTTOM = 24;
const TOP = 12; // room for peaks above the first row and below the last

/** Stacked EEG traces. Drag across the plot to zoom in time. */
export function Waveform(props: Props) {
  const [ref, width] = useWidth<HTMLDivElement>(800);
  const [cursor, setCursor] = useState<number | null>(null);
  const [drag, setDrag] = useState<number | null>(null);
  const { channels, range, rowHeight, sfreq } = props;
  const plot = width - LEFT - 8;
  const height = 2 * TOP + channels.length * rowHeight + BOTTOM;
  const x = (t: number) => LEFT + ((t - range[0]) / (range[1] - range[0])) * plot;
  const time = (clientX: number, box: DOMRect) =>
    range[0] + Math.min(1, Math.max(0, (clientX - box.left - LEFT) / plot)) * (range[1] - range[0]);
  const first = Math.max(0, Math.floor(range[0] * sfreq));
  const last = Math.min(props.traces[0].length - 1, Math.ceil(range[1] * sfreq));

  const path = (trace: number[], row: number) =>
    line<number>(
      (_, i) => x((first + i) / sfreq),
      (v) => TOP + (row + 0.5) * rowHeight - (v / props.gain) * rowHeight,
    )(trace.slice(first, last + 1)) ?? "";

  const move = (e: MouseEvent<SVGRectElement>) => {
    const box = e.currentTarget.ownerSVGElement!.getBoundingClientRect();
    const t = time(e.clientX, box);
    setCursor(t);
    const i = Math.min(last, Math.max(first, Math.round(t * sfreq)));
    const row = Math.min(
      channels.length - 1,
      Math.max(0, Math.floor((e.clientY - box.top - TOP) / rowHeight)),
    );
    showTip(
      e,
      <>
        <div className="tip-head">
          {channels[row]} at {(i / sfreq).toFixed(2)} s
        </div>
        <TipRow color={props.color} value={`${props.traces[row][i].toFixed(1)} µV`} label="filtered" />
        {props.overlay && (
          <TipRow color={C.muted} value={`${props.overlay[row][i].toFixed(1)} µV`} label="original" />
        )}
      </>,
    );
  };
  const down = (e: PointerEvent<SVGRectElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setDrag(time(e.clientX, e.currentTarget.ownerSVGElement!.getBoundingClientRect()));
  };
  const up = (e: PointerEvent<SVGRectElement>) => {
    const end = time(e.clientX, e.currentTarget.ownerSVGElement!.getBoundingClientRect());
    if (drag !== null && Math.abs(end - drag) > 0.15)
      props.onRange([Math.min(drag, end), Math.max(drag, end)]);
    setDrag(null);
  };

  const span = range[1] - range[0];
  const step = span > 1.6 ? 0.5 : span > 0.7 ? 0.2 : 0.1;
  const ticks: number[] = [];
  for (let t = Math.ceil(range[0] / step - 1e-6) * step; t <= range[1] + 1e-6; t += step) ticks.push(t);

  return (
    <div ref={ref} className="chart waveform">
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={`EEG traces of ${channels.length} channels from ${range[0].toFixed(2)} to ${range[1].toFixed(2)} seconds`}
      >
        <defs>
          <clipPath id="wave-clip">
            <rect x={LEFT} y={0} width={plot} height={height - BOTTOM} />
          </clipPath>
        </defs>
        {ticks.map((t) => (
          <g key={t.toFixed(2)}>
            <line x1={x(t)} x2={x(t)} y1={0} y2={height - BOTTOM} stroke={C.line} />
            <text className="tick" x={x(t)} y={height - 7} textAnchor="middle">
              {t.toFixed(1)}
              {t === ticks[0] ? " s" : ""}
            </text>
          </g>
        ))}
        {channels.map((c, row) => (
          <text key={c} className="tick" x={LEFT - 10} y={TOP + (row + 0.5) * rowHeight} dy="0.32em" textAnchor="end">
            {c}
          </text>
        ))}
        <g clipPath="url(#wave-clip)" fill="none" strokeLinejoin="round">
          {props.overlay?.map((trace, row) => (
            <path key={channels[row]} d={path(trace, row)} stroke={C.muted} strokeWidth={1} />
          ))}
          {props.traces.map((trace, row) => (
            <path key={channels[row]} d={path(trace, row)} stroke={props.color} strokeWidth={1.25} />
          ))}
        </g>
        {drag !== null && cursor !== null && (
          <rect
            x={Math.min(x(drag), x(cursor))}
            width={Math.abs(x(cursor) - x(drag))}
            y={0}
            height={height - BOTTOM}
            fill={C.ink}
            opacity={0.1}
          />
        )}
        {cursor !== null && (
          <line x1={x(cursor)} x2={x(cursor)} y1={0} y2={height - BOTTOM} stroke={C.ink3} />
        )}
        <rect
          x={LEFT}
          y={0}
          width={Math.max(0, plot)}
          height={height - BOTTOM}
          fill="transparent"
          style={{ cursor: "crosshair", touchAction: "pan-y" }}
          onMouseMove={move}
          onMouseLeave={() => {
            setCursor(null);
            hideTip();
          }}
          onPointerDown={down}
          onPointerUp={up}
          onPointerCancel={() => setDrag(null)}
        />
      </svg>
    </div>
  );
}
