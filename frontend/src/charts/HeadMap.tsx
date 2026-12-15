import { useEffect, useRef } from "react";
import { TipRow, tipProps } from "../components/ui";
import { C, diverging, ELECTRODES, sequential } from "../theme";

interface Props {
  channels: string[];
  values: number[];
  /** Colour scale limits. Diverging scales should be symmetric around zero. */
  domain: [number, number];
  scale?: "sequential" | "diverging";
  size?: number;
  labels?: boolean;
  marked?: Set<string>;
  selected?: Set<string>;
  onToggle?: (channel: string) => void;
  format: (v: number) => string;
  label: string;
}

const GRID = 72;

/** Scalp view from above, nose up. Colour between electrodes is interpolated. */
export function HeadMap(props: Props) {
  const { channels, values, domain, size = 200, scale = "sequential" } = props;
  const canvas = useRef<HTMLCanvasElement>(null);
  const R = size * 0.43;
  const cx = size / 2;
  const cy = size * 0.53;
  const unit = (v: number) => (v - domain[0]) / (domain[1] - domain[0] || 1);
  const color = (v: number) => (scale === "diverging" ? diverging(unit(v) * 2 - 1) : sequential(unit(v)));

  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, GRID, GRID);
    for (let py = 0; py < GRID; py++) {
      for (let px = 0; px < GRID; px++) {
        const x = ((px + 0.5) / GRID) * 2 - 1;
        const y = 1 - ((py + 0.5) / GRID) * 2;
        if (x * x + y * y > 1.08) continue;
        let sum = 0;
        let weight = 0;
        channels.forEach((c, i) => {
          const [ex, ey] = ELECTRODES[c];
          const w = Math.exp(-((x - ex) ** 2 + (y - ey) ** 2) / 0.045) + 1e-9;
          sum += w * values[i];
          weight += w;
        });
        ctx.fillStyle = color(sum / weight);
        ctx.fillRect(px, py, 1, 1);
      }
    }
  });

  return (
    <div className="headmap" style={{ width: size, height: size }}>
      <canvas
        ref={canvas}
        width={GRID}
        height={GRID}
        aria-hidden
        style={{ left: cx - R, top: cy - R, width: 2 * R, height: 2 * R }}
      />
      <svg width={size} height={size} role="group" aria-label={props.label}>
        <path
          d={`M${cx - R * 0.14},${cy - R * 0.985} L${cx},${cy - R * 1.14} L${cx + R * 0.14},${cy - R * 0.985}`}
          fill="none"
          stroke={C.axis}
          strokeWidth={1.5}
          strokeLinejoin="round"
        />
        <circle cx={cx} cy={cy} r={R} fill="none" stroke={C.axis} strokeWidth={1.5} />
        {channels.map((c, i) => {
          const [x, y] = ELECTRODES[c];
          const on = props.selected?.has(c);
          const interactive = !!props.onToggle;
          return (
            <g
              key={c}
              transform={`translate(${cx + x * R},${cy - y * R})`}
              className={interactive ? "electrode interactive" : "electrode"}
              tabIndex={interactive ? 0 : undefined}
              role={interactive ? "checkbox" : undefined}
              aria-checked={interactive ? on : undefined}
              aria-label={`${c}: ${props.format(values[i])}`}
              onClick={() => props.onToggle?.(c)}
              onKeyDown={(e) => {
                if (interactive && (e.key === " " || e.key === "Enter")) {
                  e.preventDefault();
                  props.onToggle?.(c);
                }
              }}
              {...tipProps(<TipRow value={props.format(values[i])} label={c} />)}
            >
              <circle r={size * 0.045} fill="transparent" />
              {props.labels ? (
                <>
                  <circle
                    r={size * 0.04}
                    fill={on === false ? "rgba(17,20,22,.55)" : "rgba(17,20,22,.82)"}
                    stroke={on ? C.ink : "none"}
                    strokeWidth={1.25}
                  />
                  <text
                    textAnchor="middle"
                    dy="0.34em"
                    fontSize={size * 0.032}
                    fill={C.ink}
                    opacity={on === false ? 0.85 : 1}
                  >
                    {c}
                  </text>
                </>
              ) : props.marked?.has(c) ? (
                <circle r={2.6} fill={C.ink} />
              ) : (
                <circle r={1.3} fill={C.ink} opacity={0.45} />
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function ScaleBar(props: {
  low: string;
  high: string;
  mid?: string;
  scale: "sequential" | "diverging";
}) {
  const stops = Array.from({ length: 9 }, (_, i) =>
    props.scale === "diverging" ? diverging(i / 4 - 1) : sequential(i / 8),
  );
  return (
    <div className="scalebar">
      <span>{props.low}</span>
      <i style={{ background: `linear-gradient(90deg, ${stops.join(",")})` }} />
      {props.mid && <span className="sr">{props.mid}</span>}
      <span>{props.high}</span>
    </div>
  );
}
